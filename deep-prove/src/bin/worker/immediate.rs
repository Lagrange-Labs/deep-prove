//! This module implements a prover instance that generates proofs completely
//! locally, in a one-shot manner. After a successful proof generation, they are
//! written to a local file.
//!
//! Proving parameters can either be generated as part of a run, in which case the proof file
//! carries the verifying key it must be checked against, or generated once by [`setup`] and
//! reused with `--params`, in which case the key is distributed separately and the proof file
//! only names the setup it belongs to.
use std::{
    ffi::OsString,
    fmt::Display,
    fs::File,
    io::{BufReader, BufWriter},
    path::{Path, PathBuf},
};

use anyhow::Context;
use deep_prove::store::MemStore;
use memmap2::Mmap;
use sha2::{Digest, Sha256};
use tempfile::Builder;
use tenstore::GenStore;
use tracing::info;
use zkml::{
    Element, Number, ProverContext,
    curve::{CurveKind, ProvingCurve},
    inputs::Input,
    model::llm::{Driver, LLMProof, LLMVerifierContext, WithMaxContext},
    params::ModelId,
    parser::{
        ModelLoader, ModelNameProvider,
        gguf::RawGGUF,
        llm::{
            LLMTokenizer, Token,
            metadata::LLMMetadata,
            models::{
                gemma3::Gemma3,
                gpt2::{GPT2, is_gpt2_model},
            },
            tokenizer::{HFTokenizer, TokenizerLoader},
        },
        safe::RawSafeTensors,
    },
    quantization::ScalingStrategyKind,
    srs::SrsSource,
};

use crate::{LlmModelFormat, ModelFormat, RunMode};
use deep_prove::middleware::llm::LlmOneShotOutput;

/// Run the prover once, directly feeding it the required inputs. The proofs are
/// written to a file.
pub async fn run(
    args: RunMode,
    tenstore: GenStore,
    curve: Option<CurveKind>,
) -> anyhow::Result<()> {
    let RunMode::OneShot {
        model,
        model_format,
        inputs,
        prompt,
        tokenizer,
        config,
        max_new_tokens,
        ignore_eos,
        params,
        quantization_seed,
        srs,
    } = args
    else {
        unreachable!()
    };

    let _telemetry_guard = telemetry::setup_logging("deep-prove-worker", false);
    // Reused parameters fix the curve; otherwise it is the one asked for, or the default.
    let curve = match &params {
        Some(base) => {
            let pk_path = suffixed(base, "pk");
            CurveKind::resolve(
                curve,
                zkml::params::read_curve(&pk_path)?,
                &pk_path.display().to_string(),
            )?
        }
        None => curve.unwrap_or_default(),
    };
    info!("Proving over {curve}");
    let fresh = FreshSetup {
        quantization_seed,
        srs: srs.source(curve)?,
    };

    zkml::with_curve!(curve, C => match model_format {
        ModelFormat::Onnx => run_one_shot_onnx::<C>(model, inputs, tenstore).await,
        ModelFormat::Gguf => {
            run_one_shot_llm::<C>(
                LlmModel::Gguf { model_path: model },
                prompt,
                max_new_tokens,
                ignore_eos,
                params,
                fresh,
                tenstore,
            )
            .await
        }
        ModelFormat::Safetensors => {
            run_one_shot_llm::<C>(
                LlmModel::Safetensors {
                    model_path: model,
                    tokenizer_path: tokenizer,
                    config_path: config,
                },
                prompt,
                max_new_tokens,
                ignore_eos,
                params,
                fresh,
                tenstore,
            )
            .await
        }
    })
}

/// Generate proving parameters for a model and write both halves to disk, proving nothing.
pub async fn setup(args: RunMode, curve: Option<CurveKind>) -> anyhow::Result<()> {
    let RunMode::Setup {
        model,
        model_format,
        tokenizer,
        config,
        max_context,
        out,
        quantization_seed,
        srs,
    } = args
    else {
        unreachable!()
    };

    let _telemetry_guard = telemetry::setup_logging("deep-prove-worker", false);
    let span = tracing::info_span!("dp_worker_setup", capacity = max_context);
    let _entered = span.enter();

    // Recorded in the parameters whether given or drawn, so a run reusing them can adopt it.
    let quantization_seed = zkml::params::quantization_seed_or_random(quantization_seed);
    let curve = curve.unwrap_or_default();
    let srs = srs.source(curve)?;

    // `--out` is a basename, so what needs to exist is the directory holding it. Created now
    // rather than at the end: an unusable path should fail before a context is generated, not
    // after. The filter is for a bare basename, whose parent is the empty path.
    let (pk_path, vk_path) = (suffixed(&out, "pk"), suffixed(&out, "vk"));
    if let Some(dir) = out.parent().filter(|dir| !dir.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("creating parameter directory {}", dir.display()))?;
    }

    let model = match model_format {
        LlmModelFormat::Gguf => LlmModel::Gguf { model_path: model },
        LlmModelFormat::Safetensors => LlmModel::Safetensors {
            model_path: model,
            tokenizer_path: tokenizer,
            config_path: config,
        },
    };

    // `ignore_eos` describes a run, not a setup: the proof file carries the value its run used
    // and the verifier applies that, so whatever is recorded here is overridden.
    let artifacts = load_llm_artifacts(
        &model,
        None,
        Capacity::Fixed(max_context),
        false,
        quantization_seed,
    )?;
    info!("Generating proving parameters over {curve} for a context of {max_context} tokens");
    let model_id = model.id()?;
    zkml::with_curve!(curve, C => write_params::<C>(&artifacts.driver, &srs, model_id, &pk_path, &vk_path))?;

    info!(
        "Wrote proving key to {} and verifying key to {}",
        pk_path.display(),
        vk_path.display()
    );
    Ok(())
}

/// Generate the parameters of `driver`'s model over the curve `C`, and write both halves.
fn write_params<C: ProvingCurve>(
    driver: &Driver<Element>,
    srs: &SrsSource,
    model_id: ModelId,
    pk_path: &Path,
    vk_path: &Path,
) -> anyhow::Result<()> {
    let (mut prover_ctx, mut verifier_ctx) = driver
        .context::<C::F, C::Pcs>(srs)
        .context("generating contexts for LLM")?;

    prover_ctx.setup.model = model_id.clone();
    verifier_ctx.setup_mut().model = model_id;

    zkml::params::save_prover_context(pk_path, &prover_ctx)
        .with_context(|| format!("writing {}", pk_path.display()))?;
    zkml::params::save_verifier_context(vk_path, C::KIND, &verifier_ctx)
        .with_context(|| format!("writing {}", vk_path.display()))
}

/// How to generate parameters when a run is not reusing saved ones.
struct FreshSetup {
    /// The quantization seed asked for, if any.
    quantization_seed: Option<u64>,
    srs: SrsSource,
}

/// Verify a proof file, completing the one-shot workflow without reaching for the CLI.
pub fn verify(args: RunMode) -> anyhow::Result<()> {
    let RunMode::Verify { proof, options } = args else {
        unreachable!()
    };

    let _telemetry_guard = telemetry::setup_logging("deep-prove-worker", false);
    let span = tracing::info_span!("dp_worker_verify", proof_path = %proof.display());
    let _entered = span.enter();

    deep_prove::verify::proof_file(&proof, &options)
}

/// Append `.{ext}` to a basename, without the extension-replacing behaviour of
/// [`Path::with_extension`] — `params/gpt2.q8` must become `params/gpt2.q8.pk`, not
/// `params/gpt2.pk`.
fn suffixed(base: &Path, ext: &str) -> PathBuf {
    let mut name = OsString::from(base);
    name.push(".");
    name.push(ext);
    PathBuf::from(name)
}

async fn run_one_shot_onnx<C: ProvingCurve>(
    model: PathBuf,
    inputs: Option<PathBuf>,
    tenstore: GenStore,
) -> anyhow::Result<()> {
    let request_span = tracing::info_span!("dp_worker_prove_inference", proof_id = %"one-shot");
    let _entered = request_span.enter();
    let inputs =
        inputs.context("inputs are required for ONNX one-shot proving (--inputs <file>)")?;

    let input = Input::from_file(&inputs).context("loading input")?;
    let model_file = std::fs::File::open(&model).context("opening model file")?;
    let model = unsafe { Mmap::map(&model_file) }
        .context("mmap-ing model file")?
        .to_vec();

    let scaling_strategy = ScalingStrategyKind::AbsoluteMax;
    let scaling_input_hash = None;

    let request = crate::DeepProveRequestV1 {
        model,
        model_file_hash: None,
        input,
        scaling_strategy,
        scaling_input_hash,
    };
    let store = MemStore::default();
    let proofs =
        crate::run_model_v1::<_, C>(request, store, tenstore, "one-shot-onnx".to_string()).await?;

    // create a file to write the proofs to
    let file = tempfile::Builder::new()
        .prefix("proof-")
        .suffix(".json")
        .rand_bytes(10)
        .disable_cleanup(true)
        .tempfile_in(std::env::current_dir().unwrap_or("./".into()))?;

    serde_json::to_writer(BufWriter::new(&file), &proofs).context("writing proofs to file")?;
    info!(
        "Successfully generated {} proofs at {}",
        proofs.len(),
        file.path().display()
    );
    Ok(())
}

struct LlmArtifacts {
    driver: Driver<Element>,
    tokenizer: HFTokenizer,
    user_tokens: Vec<Token>,
    model_name: String,
}

/// How the context capacity a model is parsed and quantized at gets decided.
enum Capacity {
    /// Exactly this many tokens. Required when reusing saved parameters: they commit to the
    /// quantization produced at one capacity, so the model has to be re-derived at that one.
    Fixed(usize),
    /// Size the context to this run — the prompt plus the tokens it may generate — which is the
    /// cheapest thing to prove when the parameters are generated for this run alone.
    FitRun { max_new_tokens: usize },
}

async fn run_one_shot_llm<C: ProvingCurve>(
    model: LlmModel,
    prompt: Option<String>,
    max_new_tokens: usize,
    ignore_eos: bool,
    params: Option<PathBuf>,
    fresh: FreshSetup,
    mut tenstore: GenStore,
) -> anyhow::Result<()> {
    let request_span = tracing::info_span!("dp_worker_prove_inference", proof_id = %"one-shot-llm");
    let _entered = request_span.enter();
    let prompt = prompt.expect("clap enforces --prompt for LLM formats");

    let (capacity, quantization_seed) = match &params {
        Some(base) => {
            let pk_path = suffixed(base, "pk");
            // Read from the header alone: the evaluations in that file run to gigabytes, and all
            // that is needed here is the capacity to re-derive the model at.
            let setup = zkml::params::read_prover_setup_id(&pk_path)
                .with_context(|| format!("reading {}", pk_path.display()))?;
            let capacity = setup.capacity.with_context(|| {
                format!(
                    "{} was not generated for an LLM: it records no context capacity",
                    pk_path.display()
                )
            })?;
            info!("Reusing parameters generated for a context of {capacity} tokens");
            // The model has to be re-derived exactly as the parameters quantized it, from the
            // seed its calibration was drawn from; if the parameters still disagree with this
            // run, the compatibility check below says so.
            let seed = setup.quantization_seed.with_context(|| {
                format!(
                    "{} records no quantization seed: it was generated by an older version",
                    pk_path.display()
                )
            })?;
            (Capacity::Fixed(capacity), seed)
        }
        None => (
            Capacity::FitRun { max_new_tokens },
            zkml::params::quantization_seed_or_random(fresh.quantization_seed),
        ),
    };

    let LlmArtifacts {
        mut driver,
        tokenizer,
        user_tokens,
        model_name,
    } = load_llm_artifacts(
        &model,
        Some(&prompt),
        capacity,
        ignore_eos,
        quantization_seed,
    )?;

    // The window this run needs, which may be shorter than the capacity the parameters cover.
    let window = user_tokens.len() + max_new_tokens;
    let model_id = model.id()?;

    #[allow(clippy::type_complexity)]
    let (prover_ctx, verifier_ctx): (
        ProverContext<C::F, C::Pcs>,
        Option<LLMVerifierContext<C::F, C::Pcs>>,
    ) = match &params {
        Some(base) => {
            // Taken before the window is narrowed below: the driver reports the capacity it
            // was built at through its own context window, which that call overwrites.
            let run_setup = driver.setup_id::<C::Pcs>().with_model(model_id.clone());
            let pk_path = suffixed(base, "pk");
            let prover_ctx = zkml::params::load_prover_context(&pk_path)
                .with_context(|| format!("loading {}", pk_path.display()))?;
            prover_ctx
                .setup
                .check_compatible(&run_setup)
                .with_context(|| pk_path.display().to_string())?;
            prover_ctx.setup.check_window(window)?;
            (prover_ctx, None)
        }
        None => {
            let (mut prover_ctx, mut verifier_ctx) = driver
                .context::<C::F, C::Pcs>(&fresh.srs)
                .context("generating contexts for LLM")?
                .with_max_context(window);
            prover_ctx.setup.model = model_id.clone();
            verifier_ctx.setup_mut().model = model_id;
            (prover_ctx, Some(verifier_ctx))
        }
    };

    driver.with_max_context(window);
    let input_tensor = driver.tokens_to_tensor(&user_tokens)?;
    let trace = driver.run_elements(input_tensor, &mut tenstore)?;
    let (proof, io) = driver.prove(&prover_ctx, trace.clone())?;
    let llm_proof = LLMProof { proof, io };

    let final_tokens = trace
        .outputs()
        .last()
        .and_then(|h| h.tensor().ok())
        .map(|t| {
            t.data()
                .iter()
                .map(|x| Token::from(x.to_usize()))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let llm_response = tokenizer.detokenize(&final_tokens);

    let carries_key = verifier_ctx.is_some();
    let output = LlmOneShotOutput::<C> {
        model_name,
        prompt,
        tokens: user_tokens,
        llm_response: Some(llm_response),
        proof: llm_proof,
        max_context: window,
        ignore_eos,
        setup: prover_ctx.setup.clone(),
        verifier: verifier_ctx,
    };

    let mut file = Builder::new()
        .prefix("llm-proof-")
        .suffix(".bin")
        .rand_bytes(10)
        .disable_cleanup(true)
        .tempfile_in(std::env::current_dir().unwrap_or("./".into()))?;
    output
        .encode_into(file.as_file_mut())
        .context("writing proof")?;

    info!(
        "Successfully generated LLM proof at {}",
        file.path().display()
    );
    if !carries_key {
        info!(
            "The proof does not carry a verifying key; verify it with \
             `deep-prove-cli verify {} --vk <params>.vk`",
            file.path().display()
        );
    }
    Ok(())
}

#[derive(Clone)]
enum LlmModel {
    Gguf {
        model_path: PathBuf,
    },
    Safetensors {
        model_path: PathBuf,
        tokenizer_path: Option<PathBuf>,
        config_path: Option<PathBuf>,
    },
}

impl LlmModel {
    /// Identify this model by name and content.
    ///
    /// The label is the file name rather than the whole path, so the same weights reached through
    /// a different directory still match; the digest is what actually pins them. For safetensors
    /// the config is folded in too, since it decides the shapes the parameters commit to.
    fn id(&self) -> anyhow::Result<ModelId> {
        let (path, extra) = match self {
            LlmModel::Gguf { model_path } => (model_path, None),
            LlmModel::Safetensors {
                model_path,
                config_path,
                ..
            } => (model_path, config_path.as_ref()),
        };
        let label = path
            .file_name()
            .unwrap_or(path.as_os_str())
            .to_string_lossy()
            .into_owned();
        let files = std::iter::once(path.as_path()).chain(extra.map(|p| p.as_path()));
        Ok(ModelId::hashed(label, digest_of(files)?))
    }
}

/// SHA-256 over the contents of `paths`, in order. Streamed, because model files are large.
fn digest_of<'a>(paths: impl Iterator<Item = &'a Path>) -> anyhow::Result<[u8; 32]> {
    let mut hasher = Sha256::new();
    for path in paths {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        std::io::copy(&mut BufReader::new(file), &mut hasher)
            .with_context(|| format!("hashing {}", path.display()))?;
    }
    Ok(hasher.finalize().into())
}

fn load_llm_artifacts(
    model: &LlmModel,
    prompt: Option<&str>,
    capacity: Capacity,
    ignore_eos: bool,
    quantization_seed: u64,
) -> anyhow::Result<LlmArtifacts> {
    let (names, tokens, tokenizer, driver) = match model {
        LlmModel::Gguf { model_path } => {
            let raw = RawGGUF::new(model_path.clone());
            let model_names = raw.model_metadata()?;
            let (driver, tokenizer, user_tokens) = build_driver_from_names(
                model_names.clone(),
                raw,
                prompt,
                capacity,
                ignore_eos,
                quantization_seed,
            )?;
            (model_names, user_tokens, tokenizer, driver)
        }
        LlmModel::Safetensors {
            model_path,
            tokenizer_path,
            config_path,
        } => {
            let raw = RawSafeTensors::new(
                model_path.clone(),
                tokenizer_path.clone().expect("tokenizer"),
                config_path.clone().expect("config"),
            );
            let model_names = raw.model_metadata()?;
            let (driver, tokenizer, user_tokens) = build_driver_from_names(
                model_names.clone(),
                raw,
                prompt,
                capacity,
                ignore_eos,
                quantization_seed,
            )?;
            (model_names, user_tokens, tokenizer, driver)
        }
    };

    let model_name = names
        .first()
        .cloned()
        .unwrap_or_else(|| "unknown".to_string());

    Ok(LlmArtifacts {
        driver,
        tokenizer,
        user_tokens: tokens,
        model_name,
    })
}

fn build_driver_from_names<DataFormat: Display>(
    model_names: Vec<String>,
    raw: DataFormat,
    prompt: Option<&str>,
    capacity: Capacity,
    ignore_eos: bool,
    quantization_seed: u64,
) -> anyhow::Result<(Driver<Element>, HFTokenizer, Vec<Token>)>
where
    GPT2: TokenizerLoader<DataFormat>,
    Gemma3: TokenizerLoader<DataFormat>,
    GPT2: ModelLoader<DataFormat, Metadata = LLMMetadata>,
    Gemma3: ModelLoader<DataFormat, Metadata = LLMMetadata>,
{
    let loader = detect_llm(&model_names)?;
    // The tokenizer comes first either way: with `Capacity::FitRun` the prompt decides the
    // capacity, and the capacity has to be known before the model is parsed.
    match loader {
        DetectedModel::Gpt2 => {
            let tokenizer = GPT2::new().load_tokenizer(&raw)?;
            let user_tokens = tokenize(&tokenizer, prompt);
            let capacity = capacity.resolve(user_tokens.len());
            let mut driver = Driver::load_from_model(GPT2::new(), &raw, Some(capacity))?;
            driver.with_ignore_eos(ignore_eos);
            // The `--accuracy` quantization of `bench-llm`: a function-preserving rewrite of the
            // float model, then wider residual-stream quantization, calibrated over a random
            // sequence drawn from the seed.
            let driver = driver
                .into_provable_llm_with_transform::<GPT2>(&tokenizer, quantization_seed)?
                .0;
            Ok((driver, tokenizer, user_tokens))
        }
        DetectedModel::Gemma3 => {
            let tokenizer = Gemma3::new().load_tokenizer(&raw)?;
            let user_tokens = tokenize(&tokenizer, prompt);
            let capacity = capacity.resolve(user_tokens.len());
            let mut driver = Driver::load_from_model(Gemma3::new(), &raw, Some(capacity))?;
            driver.with_ignore_eos(ignore_eos);
            // The `--accuracy` quantization of `bench-llm`: a function-preserving rewrite of the
            // float model, then wider residual-stream quantization, calibrated over a random
            // sequence drawn from the seed.
            let driver = driver
                .into_provable_llm_with_transform::<Gemma3>(&tokenizer, quantization_seed)?
                .0;
            Ok((driver, tokenizer, user_tokens))
        }
    }
}

impl Capacity {
    /// The capacity to parse and quantize the model at, given the prompt's length.
    fn resolve(&self, prompt_len: usize) -> usize {
        match self {
            Capacity::Fixed(capacity) => *capacity,
            Capacity::FitRun { max_new_tokens } => prompt_len + max_new_tokens,
        }
    }
}

fn tokenize(tokenizer: &HFTokenizer, prompt: Option<&str>) -> Vec<Token> {
    prompt.map(|p| tokenizer.tokenize(p)).unwrap_or_default()
}

#[derive(Debug, Clone, Copy)]
enum DetectedModel {
    Gpt2,
    Gemma3,
}

fn detect_llm(model_names: &[String]) -> anyhow::Result<DetectedModel> {
    if is_gpt2_model(model_names) {
        return Ok(DetectedModel::Gpt2);
    }

    if model_names
        .iter()
        .any(|name| name.to_lowercase().contains("gemma"))
    {
        return Ok(DetectedModel::Gemma3);
    }

    anyhow::bail!("Unsupported LLM model detected: {model_names:?} (supported: GPT2, Gemma3)")
}
