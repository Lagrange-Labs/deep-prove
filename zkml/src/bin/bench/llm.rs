use anyhow::{Context, bail, ensure};
use clap::{ArgGroup, Parser, ValueEnum, builder::ArgPredicate};
use libc::{RUSAGE_SELF, getrusage, rusage};
use tenstore::GenStore;
use timed_core::Output;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;
use zkml::{
    ProverContext,
    curve::{CurveKind, ProvingCurve},
    measure::{self, Measure},
    model::{
        exec_graph::InferenceEngine,
        llm::{Driver, LLMVerifierContext, WithMaxContext},
    },
    params::ModelId,
    parser::{
        file_cache,
        gguf::RawGGUF,
        llm::{
            HFTokenizer,
            models::{gemma3::Gemma3, gpt2::GPT2, llama2::Llama2},
            tokenizer::TokenizerLoader,
        },
        safe::RawSafeTensors,
    },
    srs::SrsArgs,
};

/// The field of the curve `C`.
type F<C> = <C as ProvingCurve>::F;
// The commitment scheme runs on the GPU when the `cuda` feature is enabled.
#[cfg(not(feature = "cuda"))]
type Pcs<C> = <C as ProvingCurve>::Pcs;
#[cfg(feature = "cuda")]
type Pcs<C> = <C as ProvingCurve>::GpuPcs;

#[derive(Clone, Debug, ValueEnum)]
#[clap(rename_all = "lower")]
enum Model {
    GPT2,
    Gemma3,
    Llama2,
}

impl std::fmt::Display for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Model::GPT2 => write!(f, "gpt2"),
            Model::Gemma3 => write!(f, "gemma3"),
            Model::Llama2 => write!(f, "llama2"),
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    group(ArgGroup::new("weights").args(["gguf", "hf"]).required(true)),
    group(ArgGroup::new("length").args(["sequence", "max_context"]).required(true)),
)]
struct LLMArgs {
    /// gguf file to load. It can be a local path or a URL to download.
    #[arg(short, long)]
    gguf: Option<String>,

    /// Hugging Face model ID. It MUST be a safetensors model for now. If the model isn't present
    /// in the cache, it will be downloaded.
    #[arg(long)]
    hf: Option<String>,

    /// max context length (in tokens)
    #[arg(long)]
    max_context: Option<usize>,

    /// When specifying a sequence, the model will try each difference sequence length, just generating 2 tokens each time
    /// So for seqlen = n, it will start with a prompt of n-2 tokens, and generates two tokens.
    #[arg(long, value_delimiter = ',')]
    sequence: Vec<usize>,

    /// min user input length (in tokens)
    #[arg(
        long,
        requires = "max_context",
        conflicts_with = "sequence",
        default_value_t = 1
    )]
    min_user_len: usize,

    /// model to use
    #[arg(short, long, value_enum)]
    model: Model,

    /// DEPRECATED: output file name that records individual methods
    #[arg(short, long, default_value_t = {"bench-llm-deprecated.csv".to_string()})]
    output: String,

    /// Benchmark csv output file name
    #[arg(
        long,
        default_value_if("distributed", ArgPredicate::IsPresent, Some("bench_distributed.csv")),
        default_value_if("measure_layerwise", ArgPredicate::IsPresent, Some("bench_layerwise.csv")),
        default_value = "bench.csv" // Optional: what to use if NOT distributed
    )]
    bench: String,

    /// How many rayon threads to use
    /// If not provided, will use the number of logical cores
    /// If 0, will use the number of physical cores
    #[arg(long)]
    num_threads: Option<usize>,

    /// Profile distributed execution
    #[arg(long, default_value_t = false)]
    distributed: bool,

    /// Use improved accuracy model quantisation and transforms
    #[arg(long, default_value_t = false)]
    accuracy: bool,

    /// basename of the param files to use for the prover and verifier.
    /// e.g. "--params setup" will search for "setup.pk" and "setup.vk" in the current directory.
    /// The quantization seed is taken from the parameters.
    #[arg(long, conflicts_with_all = ["srs_ceremony", "kzg_trapdoor_file"])]
    load_params: Option<String>,

    /// Seed for the random sequence quantization is calibrated over. Recorded in the generated
    /// parameters; drawn at random if not given. Has no effect with `--accuracy`, whose
    /// calibration draws no randomness.
    #[arg(long, conflicts_with = "load_params")]
    quantization_seed: Option<u64>,

    #[command(flatten)]
    srs: SrsArgs,

    /// The curve to prove over. With `--load-params`, defaults to the parameters' curve.
    #[arg(long, value_enum)]
    curve: Option<CurveKind>,

    /// Basename of the prover and verifier context files to save.
    /// e.g. "--save_params setup" will save the prover and verifier context to "setup.pk" and "setup.vk" in the current directory.
    #[arg(long)]
    save_params: Option<String>,

    #[arg(long)]
    memory: bool,

    #[arg(long, requires = "distributed")]
    num_chunks: Option<usize>,

    /// Measure layer-wise metrics
    #[arg(long, default_value_t = false)]
    measure_layerwise: bool,
}

const HEADER_MODEL: &str = "model_name";
const HEADER_CURVE: &str = "curve";
const HEADER_MODEL_QUANT: &str = "quantization_time";
const HEADER_CONTEXT_GENERATION: &str = "context_generation_time";
const HEADER_MAX_CONTEXT: &str = "max_context";
const HEADER_NUM_THREADS: &str = "num_threads";
const HEADER_MIN_USER_LEN: &str = "min_user_len";
const HEADER_INFERENCE_TIME: &str = "inference_time";
const HEADER_PROOF_SIZE: &str = "proof_size";

fn main() -> anyhow::Result<()> {
    let subscriber = tracing_subscriber::fmt::Subscriber::builder()
        .with_env_filter(EnvFilter::from_default_env())
        .finish();

    tracing::subscriber::set_global_default(subscriber).expect("Failed to set global subscriber");
    timed_core::set_output(Output::CSV("bench-llm.csv".to_string()));

    let args = LLMArgs::parse();

    // either its specified and if 0 it's the physical cores otherwise what is specified but no more than the logical cores
    let num_threads = if let Some(nt) = args.num_threads {
        if nt == 0 {
            num_cpus::get_physical()
        } else {
            nt.min(num_cpus::get())
        }
    } else {
        num_cpus::get()
    };
    info!("Using {} threads", num_threads);
    rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build_global()
        .unwrap();

    let (max_context, sequence) = if let Some(max_context) = args.max_context {
        (max_context, vec![(args.min_user_len, max_context)])
    } else {
        let mut sequence = args.sequence.clone();
        sequence.sort();
        (
            *sequence.last().unwrap(),
            sequence
                .into_iter()
                .map(|s| (s.saturating_sub(2), s))
                .collect(),
        )
    };

    info!(
        "Running with max context {} and user_prompt->max_length: {:?}",
        max_context,
        sequence
            .iter()
            .map(|(s, m)| format!("({}->{})", s, m))
            .collect::<Vec<_>>()
            .join(", ")
    );

    // Reused parameters fix the curve; otherwise it is the one asked for, or the default.
    let curve = match args.load_params {
        Some(ref params) => CurveKind::resolve(
            args.curve,
            zkml::params::read_curve(format!("{params}.pk"))?,
            &format!("{params}.pk"),
        )?,
        None => args.curve.unwrap_or_default(),
    };
    info!("Proving over {curve}");

    zkml::with_curve!(curve, C => run::<C>(&args, num_threads, max_context, sequence))
}

fn run<C: ProvingCurve>(
    args: &LLMArgs,
    num_threads: usize,
    max_context: usize,
    sequence: Vec<(usize, usize)>,
) -> anyhow::Result<()> {
    // Reusing parameters means re-deriving the quantized model they commit to, so the seed comes
    // from them. Read from the header alone: the rest of the file runs to gigabytes.
    let quantization_seed = match args.load_params {
        Some(ref params) => zkml::params::read_prover_setup_id(format!("{params}.pk"))?
            .quantization_seed
            // A seedless setup was calibrated deterministically: any seed will do here, and if the
            // parameters disagree with this run, the compatibility check below says so.
            .unwrap_or_default(),
        None => zkml::params::quantization_seed_or_random(args.quantization_seed),
    };
    let srs = args.srs.source(C::KIND)?;

    let (driver, tokeniser) = parse_model(args, max_context)?;

    let mut premeasure = Measure::new()
        .with(HEADER_MODEL, &args.model.to_string())
        .with(HEADER_CURVE, &C::KIND.to_string())
        .with(HEADER_NUM_THREADS, &num_threads.to_string());
    if args.measure_layerwise {
        premeasure = premeasure.enable_layerwise_measures();
    }
    info!("Converting model into provable model...");
    let (mut driver, _metadata) = if !args.accuracy {
        premeasure.r(HEADER_MODEL_QUANT, || {
            driver.into_provable_llm(quantization_seed, None)
        })?
    } else {
        match args.model {
            Model::GPT2 => premeasure.r(HEADER_MODEL_QUANT, || {
                driver.into_provable_llm_with_transform::<GPT2>(&tokeniser)
            })?,
            Model::Gemma3 => premeasure.r(HEADER_MODEL_QUANT, || {
                driver.into_provable_llm_with_transform::<Gemma3>(&tokeniser)
            })?,
            Model::Llama2 => premeasure.r(HEADER_MODEL_QUANT, || {
                driver.into_provable_llm(quantization_seed, None)
            })?,
        }
    };

    // What this run needs of its parameters, derived before any of them are loaded: which model,
    // at which capacity, under which bit length and seed.
    let model_id = ModelId::labelled(
        args.gguf
            .clone()
            .or_else(|| args.hf.clone())
            .unwrap_or_else(|| args.model.to_string()),
    );
    let run_setup = driver.setup_id::<Pcs<C>>().with_model(model_id.clone());

    let (prover_ctx, mut verifier_ctx) = if let Some(ref params) = args.load_params {
        info!("Loading proving contexts from {params}.pk and {params}.vk...");
        // Mapped rather than decoded: the committed polynomials dominate the file, and reading it
        // into a `Vec<u8>` before decoding would allocate them twice over.
        let prover_ctx: ProverContext<F<C>, Pcs<C>> =
            zkml::params::load_prover_context(format!("{params}.pk"))?;
        let verifier_ctx: LLMVerifierContext<F<C>, Pcs<C>> =
            zkml::params::load_verifier_context(format!("{params}.vk"), C::KIND)?;
        // Before proving, not after: a mismatch here otherwise surfaces minutes later as a
        // missing lookup table or a failed sumcheck, neither of which names the cause.
        prover_ctx
            .setup
            .check_compatible(&run_setup)
            .with_context(|| format!("{params}.pk"))?;
        // The two halves of one setup, so identical rather than merely compatible: a `.vk` from a
        // different generation commits to different polynomials and could not verify anyway.
        ensure!(
            verifier_ctx.setup() == &prover_ctx.setup,
            "{params}.vk was not generated alongside {params}.pk"
        );
        // set to 0 since we're not spending any time generating it
        premeasure.r(HEADER_CONTEXT_GENERATION, || 0);
        (prover_ctx, verifier_ctx)
    } else {
        info!("Generating proving contexts...");
        let (mut prover_ctx, mut verifier_ctx) = premeasure.r(HEADER_CONTEXT_GENERATION, || {
            driver.context::<F<C>, Pcs<C>>(&srs)
        })?;
        // Both halves, so the `.pk` and the `.vk` beside it agree on which model they are for.
        prover_ctx.setup.model = model_id.clone();
        verifier_ctx.setup_mut().model = model_id;
        (prover_ctx, verifier_ctx)
    };

    if let Some(ref save_params) = args.save_params {
        if args.load_params.is_some() {
            bail!("Cannot save parameters if loading parameters is also specified");
        }
        info!("Saving proving contexts to {save_params}.pk and {save_params}.vk...");
        zkml::params::save_prover_context(format!("{save_params}.pk"), &prover_ctx)?;
        zkml::params::save_verifier_context(format!("{save_params}.vk"), C::KIND, &verifier_ctx)?;
    }

    for (user_prompt, max_ctx) in sequence {
        // make a new measure for each trial, but always keep the initial measurements for each sample
        measure::set_global(premeasure.clone());

        measure::set(HEADER_MAX_CONTEXT, max_ctx.to_string());
        measure::set(HEADER_MIN_USER_LEN, user_prompt.to_string());

        verifier_ctx.setup().check_window(max_ctx)?;
        driver.with_max_context(max_ctx);
        // Benchmark prompts, unrelated to quantization: still seeded by `RNG_SEED` when set.
        let user_tokens = driver.random_sequence(user_prompt, &mut zkml::rng_from_env_or_random());
        let input_tensor = driver.tokens_to_tensor(&user_tokens)?;
        let (trace, chunks) = if args.distributed {
            let (chunks, split_node_info) = prover_ctx.split_in_chunks(
                args.num_chunks,
                driver.chunking_strategy(&input_tensor, &prover_ctx)?,
            )?;
            let engine = InferenceEngine::LLM(driver);
            let trace = measure::r(HEADER_INFERENCE_TIME, || {
                info!("Running inference...");
                engine.run(
                    vec![input_tensor],
                    &mut GenStore::default(),
                    &split_node_info,
                )
            })?;
            driver = match engine {
                InferenceEngine::LLM(driver) => driver,
                _ => bail!("Expected LLM engine"),
            };
            (trace, Some(chunks))
        } else {
            (
                measure::r(HEADER_INFERENCE_TIME, || {
                    info!("Running inference...");
                    driver.run_elements(input_tensor, &mut GenStore::default())
                })?,
                None,
            )
        };

        if args.memory {
            info!(
                "Running memory profiler - will save into {:?}",
                std::env::var("FLAMEGRAPH")
            );
            utils::track::flame_graph_enable();
        }
        let (proof, io) = if args.distributed {
            info!("Running distributed proving locally...");
            distributed::run_distributed::<C>(trace, &driver, &prover_ctx, chunks.unwrap())?
        } else {
            let peak_rss = peak_rss_bytes();
            info!("Running proving locally...");
            let (proof, io) = driver.prove(&prover_ctx, trace)?;
            let new_peak_rss = peak_rss_bytes();
            if new_peak_rss == peak_rss {
                warn!(
                    "Cannot reliably measure peak memory consumption during proving, setting upper bound"
                );
            }
            // new_peak_rss is the peak memory consumption during proving
            measure::set(
                "prove_full_memory_peak",
                (new_peak_rss / 1024 / 1024).to_string(),
            );

            (proof, io)
        };
        if args.memory {
            utils::track::flame_graph();
        }

        let proof_size = rmp_serde::to_vec(&proof)?.len();
        measure::set(HEADER_PROOF_SIZE, proof_size);

        verifier_ctx = verifier_ctx.with_max_context(max_ctx);
        info!("Verifying proof...");
        verifier_ctx
            .verify(proof, user_tokens, io)
            .expect("invalid proof");
        if !args.distributed {
            measure::post_process(|metrics| {
                let Ok(proof_time) = metrics.get("prove_full").unwrap().parse::<usize>() else {
                    return;
                };
                let Ok(ctx_length) = metrics.get(HEADER_MAX_CONTEXT).unwrap().parse::<usize>()
                else {
                    return;
                };
                let token_per_second = ctx_length as f64 / (proof_time as f64 / 1000.0);
                metrics.insert("token/sec".to_string(), token_per_second.to_string());
            })?;
        }
        measure::to_csv(&args.bench)?;
    }

    Ok(())
}

fn peak_rss_bytes() -> u64 {
    unsafe {
        let mut r: rusage = std::mem::zeroed();
        getrusage(RUSAGE_SELF, &mut r);

        #[cfg(target_os = "linux")]
        {
            (r.ru_maxrss as u64) * 1024
        }

        #[cfg(any(target_os = "macos", target_os = "freebsd", target_os = "openbsd"))]
        {
            r.ru_maxrss as u64
        }
    }
}

fn parse_model(args: &LLMArgs, max_context: usize) -> anyhow::Result<(Driver<f32>, HFTokenizer)> {
    if let Some(ref gguf) = args.gguf {
        let model_path = file_cache::from_cache(gguf)?;
        match args.model {
            Model::GPT2 => {
                let model_type = GPT2::new();
                let raw_gguf = RawGGUF::new(model_path);
                Ok((
                    Driver::load_from_model(model_type, &raw_gguf, Some(max_context))?,
                    model_type.load_tokenizer(&raw_gguf)?,
                ))
            }
            _ => bail!("Model {:?} not supported for gguf", args.model),
        }
    } else if let Some(ref hf) = args.hf {
        let safe = RawSafeTensors::from_hugging_face_cached(hf)?;
        match args.model {
            Model::GPT2 => {
                let model_type = GPT2::new();
                Ok((
                    Driver::load_from_model(model_type, &safe, Some(max_context))?,
                    model_type.load_tokenizer(&safe)?,
                ))
            }
            Model::Gemma3 => {
                let model_type = Gemma3::new();
                Ok((
                    Driver::load_from_model(model_type, &safe, Some(max_context))?,
                    model_type.load_tokenizer(&safe)?,
                ))
            }
            Model::Llama2 => {
                let model_type = Llama2::new();
                Ok((
                    Driver::load_from_model(model_type, &safe, Some(max_context))?,
                    model_type.load_tokenizer(&safe)?,
                ))
            }
        }
    } else {
        bail!("Either gguf or hf must be provided");
    }
}

mod distributed {
    use std::collections::HashMap;

    use super::*;
    use anyhow::{anyhow, ensure};
    use dp_crypto::arkyper::transcript::blake3::Blake3Transcript;
    use tracing::debug;

    use zkml::{
        Element, IO, Proof, Prover,
        graph::{
            executor::{Executor, ThreadPoolExecutor},
            partition::PartitionScheduler,
            scheduler::ExecGraph,
        },
        iop::{
            chunking::ModelChunk,
            prover_graph::{LocalProverCtx, ProverGraphIO, ProverGraphNode},
        },
        model::Trace,
    };

    pub type T = Blake3Transcript;

    // Type of nodes of the graph to execute
    pub type Node<'a, 'b, C> = ProverGraphNode<'a, 'b, F<C>, T, Pcs<C>>;

    // Type of execution graph to be partitioned and executed in the workers
    pub type Graph<'a, 'b, C> = ExecGraph<Node<'a, 'b, C>, Color>;

    // Color is used to create the partitions, assign different nodes to different workers.
    // It can be usize or any other type such as IP address etc.
    pub type Color = usize;

    /// What a partition scheduler outputs
    pub type PartitionOutput<'a, 'b, C> =
        zkml::graph::partition::PartitionOutput<Node<'a, 'b, C>, Color>;

    const CHUNK_OUTPUT_SIZE: &str = "chunk_output_size";
    const CHUNK_INPUT_SIZE: &str = "chunk_input_size";

    #[allow(clippy::type_complexity)]
    fn run_next_partition<'a, 'b, C: ProvingCurve, E: Executor<Node<'a, 'b, C>, Color>>(
        schedulers: &mut HashMap<Color, PartitionScheduler<Node<'a, 'b, C>, Color, E>>,
    ) -> anyhow::Result<Option<PartitionOutput<'a, 'b, C>>> {
        let mut to_be_sent_outputs = Vec::new();
        let mut final_output = None;
        let mut done_schedulers = Vec::new();
        for (color, scheduler) in schedulers.iter_mut() {
            let outputs = scheduler.try_run_partition()?;
            for out in outputs {
                if let Some(to_node) = out.to {
                    let serialized_output = rmp_serde::to_vec(&out)?;
                    // ToDo: measure serialized_output
                    if to_node == 0 {
                        // this is data sent to the coordinator, so we add it to the set of data sent by workers
                        // to the coordinator
                        measure::accumulate_key(
                            CHUNK_OUTPUT_SIZE,
                            serialized_output.len(),
                            |a, b| a + b,
                        )?
                    } else if *color == 0 {
                        // this is data sent by the coordinator, so we add it to the set of data sent to the workers
                        measure::accumulate_key(
                            CHUNK_INPUT_SIZE,
                            serialized_output.len(),
                            |a, b| a + b,
                        )?
                    } else {
                        unreachable!(
                            "Data is either sent to coordinator or received by coordinator"
                        )
                    };
                    debug!("Node {} sending output to node {}", color, to_node);
                    to_be_sent_outputs.push((to_node, out));
                } else {
                    // we found the final output
                    final_output = Some(out);
                }
                if scheduler.is_done() {
                    done_schedulers.push(*color);
                }
            }
        }

        for (dest_color, out) in to_be_sent_outputs {
            schedulers
                .get_mut(&dest_color)
                .ok_or(anyhow!("Scheduler not found for color {dest_color}"))?
                .set_child_partition_output(out)?
        }

        for color in done_schedulers {
            schedulers.remove(&color);
        }

        Ok(final_output)
    }

    #[allow(clippy::type_complexity)]
    pub(super) fn run_distributed<C: ProvingCurve>(
        full_trace: Trace<Element>,
        driver: &Driver<Element>,
        prover_ctx: &ProverContext<F<C>, Pcs<C>>,
        chunks: Vec<ModelChunk>,
    ) -> anyhow::Result<(Proof<F<C>, Pcs<C>>, IO<F<C>>)> {
        let io = full_trace.to_verifier_io()?;

        let graph: Graph<C> = Prover::build_execution_graph(chunks)?;

        let inputs = Prover::graph_inputs(full_trace, &graph)?;

        ensure!(
            inputs.len() == 1,
            "Expected exactly one input node (coordinator split)"
        );

        let flat_inputs =
            inputs
                .into_iter()
                .fold(Vec::new(), |mut ios, (node_input, chunk_prover_io)| {
                    ios.push((node_input.node_id(), chunk_prover_io));
                    ios
                });
        let partitions = graph.partition_by_color(flat_inputs)?;

        let mut schedulers = partitions
            .into_iter()
            .map(|(color, partitions)| {
                let ctx = LocalProverCtx::new(prover_ctx, &driver.model);
                Ok((
                    color,
                    PartitionScheduler::<_, _, ThreadPoolExecutor>::new(partitions, ctx, ())?,
                ))
            })
            .collect::<anyhow::Result<HashMap<_, _>>>()?;

        let mut final_outputs = Vec::new();
        let peak_rss = peak_rss_bytes();
        while !schedulers.is_empty() {
            if let Some(final_output) = run_next_partition::<C, _>(&mut schedulers)? {
                final_outputs.push(final_output.output)
            };
        }
        let new_peak_rss = peak_rss_bytes();
        if new_peak_rss == peak_rss {
            warn!(
                "Cannot reliably measure peak memory consumption during proving, setting upper bound"
            );
        }
        measure::set(
            "prove_full_memory_peak",
            (new_peak_rss / 1024 / 1024).to_string(),
        );

        // Creates channels pairs to communicate with all other nodes
        ensure!(
            final_outputs.len() == 1,
            "Expected 1 outputs for the graph, {} outputs received",
            final_outputs.len()
        );
        let proof = match final_outputs.pop().unwrap() {
            ProverGraphIO::FinalProof(proof) => proof,
            _ => bail!("Invalid output type found after execution of ProverGraph"),
        };
        Ok((proof, io))
    }
}
