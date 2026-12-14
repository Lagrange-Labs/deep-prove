//! Compare a quantized LLM with its native float implementation (e.g. Hugging Face / PyTorch).
//!
//! The reference is produced outside deep-prove, e.g. by `llm_vs_reference.py` beside this file
//! (Hugging Face transformers): `<prefix>.json` holds the prompt, its token ids and the ids the
//! native model generated greedily after it; `<prefix>.logprobs.f32` holds the native model's
//! next-token log-probabilities at each generated position, row-major `[generated, vocab]`
//! float32.
//!
//! The model is quantized through the accuracy path (`--path accuracy`, the default, as in
//! production) or the default path (`--path default`), calibrated from `--seed`, at a context
//! window of prompt + generated tokens, then:
//! - generation: the quantized model generates as many tokens greedily, through the regular
//!   inference loop (EOS ignored, as the reference); reports where it first departs from the
//!   reference and how many positions match;
//! - teacher-forced: the quantized model, deep-prove's float model and, on the accuracy path, the
//!   float model rewritten for quantization, run over the reference sequence; reports, over the
//!   generated positions, top-1 agreement with the reference and the KL divergence from the
//!   reference's next-token distribution.
//!
//! Example:
//! ```sh
//! python zkml/examples/llm_vs_reference.py model_cache/google/gemma-3-270m-it \
//!     "Once upon a time, in a small village by the sea, there lived" 100 ref/gemma3
//! cargo run --release -p zkml --example llm-vs-reference -- \
//!     --model gemma3 --model-dir model_cache/google/gemma-3-270m-it --reference ref/gemma3
//! ```
#![allow(clippy::print_stdout)]

use anyhow::{Context, ensure};
use clap::Parser;
use serde::Deserialize;
use std::path::PathBuf;
use tenstore::GenStore;
use zkml::{
    Element, Shape, Tensor,
    model::llm::Driver,
    number::Number,
    parser::{
        llm::{
            LLMTokenizer, Token,
            models::{LLMModelLoader, gemma3::Gemma3, gpt2::GPT2, llama2::Llama2},
            tokenizer::TokenizerLoader,
        },
        safe::RawSafeTensors,
    },
    quantization::{BIT_LEN, llm_quant::FPTransformModel},
};

#[derive(Clone, Copy, clap::ValueEnum)]
enum ModelKind {
    Gpt2,
    Gemma3,
    Llama2,
}

#[derive(Clone, Copy, PartialEq, clap::ValueEnum)]
enum QuantizationPath {
    /// The float rewrite, then the LLM-aware quantization (`into_provable_llm_with_transform`).
    Accuracy,
    /// The model as parsed, generic quantization (`into_provable_llm`).
    Default,
}

#[derive(Parser)]
struct Args {
    /// Which architecture the model directory holds.
    #[arg(long, value_enum)]
    model: ModelKind,
    /// Directory holding `model.safetensors`, `tokenizer.json` and `config.json`.
    #[arg(long)]
    model_dir: PathBuf,
    /// Path prefix of the reference: `<prefix>.json` and `<prefix>.logprobs.f32`.
    #[arg(long)]
    reference: PathBuf,
    /// Quantization calibration seed; drawn at random if not given.
    #[arg(long)]
    seed: Option<u64>,
    /// Quantization path.
    #[arg(long, value_enum, default_value = "accuracy")]
    path: QuantizationPath,
}

#[derive(Deserialize)]
struct Reference {
    prompt: String,
    prompt_ids: Vec<usize>,
    generated_ids: Vec<usize>,
    vocab: usize,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let dir = &args.model_dir;
    let raw = RawSafeTensors::new(
        dir.join("model.safetensors"),
        dir.join("tokenizer.json"),
        dir.join("config.json"),
    );
    match args.model {
        ModelKind::Gpt2 => run::<GPT2>(&args, raw),
        ModelKind::Gemma3 => run::<Gemma3>(&args, raw),
        ModelKind::Llama2 => run::<Llama2>(&args, raw),
    }
}

fn run<M>(args: &Args, raw: RawSafeTensors) -> anyhow::Result<()>
where
    M: LLMModelLoader<RawSafeTensors>
        + TokenizerLoader<RawSafeTensors>
        + FPTransformModel
        + Default,
{
    let reference: Reference = serde_json::from_str(&std::fs::read_to_string(
        args.reference.with_extension("json"),
    )?)?;
    let logprobs_path = PathBuf::from(format!("{}.logprobs.f32", args.reference.display()));
    let logprobs: Vec<f32> = std::fs::read(&logprobs_path)
        .with_context(|| format!("reading {}", logprobs_path.display()))?
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let (prompt_len, n, vocab) = (
        reference.prompt_ids.len(),
        reference.generated_ids.len(),
        reference.vocab,
    );
    ensure!(
        logprobs.len() == n * vocab,
        "expected {n} x {vocab} log-probabilities, found {}",
        logprobs.len()
    );

    let tokenizer = M::default().load_tokenizer(&raw)?;
    let ours = tokenizer
        .tokenize(&reference.prompt)
        .iter()
        .map(|t| t.as_number::<f32>() as usize)
        .collect::<Vec<_>>();
    ensure!(
        ours == reference.prompt_ids,
        "deep-prove tokenizes the prompt as {ours:?}, the reference as {:?}",
        reference.prompt_ids
    );

    let window = prompt_len + n;
    let seed = zkml::params::quantization_seed_or_random(args.seed);
    let load = || Driver::load_from_model(M::default(), &raw, Some(window));
    let float_driver = load()?;
    ensure!(
        float_driver.vocab_size() == vocab,
        "model vocabulary {} differs from the reference's {vocab}",
        float_driver.vocab_size()
    );
    let (mut quant_driver, md, path) = match args.path {
        QuantizationPath::Accuracy => {
            let (driver, md) = load()?.into_provable_llm_with_transform::<M>(&tokenizer, seed)?;
            (driver, md, "accuracy")
        }
        QuantizationPath::Default => {
            let (driver, md) = load()?.into_provable_llm(&tokenizer, seed, None)?;
            (driver, md, "default")
        }
    };
    println!(
        "BIT_LEN={} path={path} seed={seed}: prompt {prompt_len} tokens, {n} generated",
        *BIT_LEN
    );

    // Generation, through the regular inference loop.
    quant_driver.with_ignore_eos(true);
    let prompt_tokens = reference
        .prompt_ids
        .iter()
        .map(|&t| Token::from(t))
        .collect::<Vec<_>>();
    let started = std::time::Instant::now();
    let trace = quant_driver.run_elements(
        quant_driver.tokens_to_tensor(&prompt_tokens)?,
        &mut GenStore::default(),
    )?;
    let sentence = trace.inputs()[0]
        .tensor()?
        .data()
        .iter()
        .map(|t| t.to_usize())
        .collect::<Vec<_>>();
    let generated = &sentence[prompt_len..];
    let first_divergence = generated
        .iter()
        .zip(&reference.generated_ids)
        .position(|(a, b)| a != b);
    let matching = generated
        .iter()
        .zip(&reference.generated_ids)
        .filter(|(a, b)| a == b)
        .count();
    println!(
        "generation ({:.0}s): {} tokens; identical to the reference for the first {} tokens, \
         {matching}/{n} positions equal",
        started.elapsed().as_secs_f32(),
        generated.len(),
        first_divergence.unwrap_or(n.min(generated.len())),
    );
    let decode = |ids: &[usize]| {
        tokenizer.detokenize(&ids.iter().map(|&t| Token::from(t)).collect::<Vec<_>>())
    };
    println!("  reference : {:?}", decode(&reference.generated_ids));
    println!("  quantized : {:?}", decode(generated));

    // Teacher-forced, over the reference sequence.
    quant_driver.model.reset();
    let sequence = reference
        .prompt_ids
        .iter()
        .chain(&reference.generated_ids)
        .copied()
        .collect::<Vec<_>>();
    let quant_trace = quant_driver.model.run(
        vec![Tensor::new(
            Shape::new(vec![window]),
            sequence.iter().map(|&t| t as Element).collect(),
        )?],
        &mut GenStore::default(),
    )?;
    let argmax = quant_driver.md.argmax;
    let quant_logits_handle = &quant_trace
        .get_step(&argmax)
        .context("no logits step in the quantized trace")?
        .inputs()[0];
    let quant_logits = quant_logits_handle.tensor()?;
    let scaling = *md
        .layer_input_scaling_factor(argmax)
        .first()
        .context("no scaling for the logits")?;
    let quant_rows = logits_rows(
        quant_logits.data(),
        &quant_logits.shape().clone().into_vec(),
        window,
        vocab,
    )?
    .into_iter()
    .map(|row| row.iter().map(|x| scaling.dequantize(x)).collect())
    .collect::<Vec<Vec<f32>>>();

    let float_rows = |driver: &Driver<f32>| -> anyhow::Result<Vec<Vec<f32>>> {
        let trace = driver.model.run(
            vec![Tensor::new(
                Shape::new(vec![window]),
                sequence.iter().map(|&t| t as f32).collect(),
            )?],
            &mut GenStore::default(),
        )?;
        let logits = trace
            .get_step(&driver.md.argmax)
            .context("no logits step in the float trace")?
            .inputs()[0]
            .tensor()?;
        logits_rows(
            logits.data(),
            &logits.shape().clone().into_vec(),
            window,
            vocab,
        )
    };
    let mut scored = vec![
        ("quantized", quant_rows),
        ("deep-prove float", float_rows(&float_driver)?),
    ];
    if args.path == QuantizationPath::Accuracy {
        scored.push(("rewritten float", float_rows(&M::adapt_model(load()?)?)?));
    }

    for (name, rows) in &scored {
        let (mut top1, mut kl_sum, mut kl_max) = (0usize, 0f64, 0f64);
        for i in 0..n {
            let reference_row = &logprobs[i * vocab..(i + 1) * vocab];
            let row = &rows[prompt_len - 1 + i];
            if argmax_of(row) == argmax_of(reference_row) {
                top1 += 1;
            }
            let kl = kl_divergence(reference_row, row);
            kl_sum += kl;
            kl_max = kl_max.max(kl);
        }
        println!(
            "teacher-forced {name:16}: top-1 agreement {top1}/{n}, KL mean {:.4} max {:.4}",
            kl_sum / n as f64,
            kl_max
        );
    }
    Ok(())
}

/// The first `rows` rows of the first `cols` columns of a row-major logits tensor, possibly
/// padded in both dimensions.
fn logits_rows<T: Copy>(
    data: &[T],
    shape: &[usize],
    rows: usize,
    cols: usize,
) -> anyhow::Result<Vec<Vec<T>>> {
    let width = *shape.last().context("scalar logits")?;
    ensure!(
        width >= cols && data.len() / width >= rows,
        "logits of shape {shape:?} hold fewer than {rows} x {cols} values"
    );
    Ok((0..rows)
        .map(|r| data[r * width..r * width + cols].to_vec())
        .collect())
}

fn argmax_of(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv { (i, v) } else { (bi, bv) }
        })
        .0
}

/// KL(reference || model), from the reference's log-probabilities and the model's logits.
fn kl_divergence(reference_logprobs: &[f32], logits: &[f32]) -> f64 {
    let max = logits.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v)) as f64;
    let log_norm = max
        + logits
            .iter()
            .map(|&v| (v as f64 - max).exp())
            .sum::<f64>()
            .ln();
    reference_logprobs
        .iter()
        .zip(logits)
        .map(|(&lp, &l)| {
            let lp = lp as f64;
            lp.exp() * (lp - (l as f64 - log_norm))
        })
        .sum()
}
