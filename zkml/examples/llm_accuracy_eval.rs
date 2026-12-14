//! Accuracy of a quantized LLM against its float model, over real token sequences.
//!
//! For each context length and each calibration seed (drawn at random if none is given),
//! quantizes the model through the accuracy path exactly as `deep-prove-worker` does,
//! then runs the float and the quantized models over windows of the given token sequences in one
//! teacher-forced pass and reports, over all positions:
//! - `top1`: share of positions where both models predict the same next token;
//! - `kl`: mean KL divergence from the float to the quantized next-token distribution (nats);
//! - `ppl_float` / `ppl_quant`: perplexity of each model on the actual next tokens.
//!
//! The token file holds one sequence per line: a name, a tab, then comma-separated token IDs.
//!
//! Example:
//! ```sh
//! ZKML_BIT_LEN=12 cargo run --release -p zkml --example llm-accuracy-eval -- \
//!     --model-dir model_cache/openai-community/gpt2 --tokens passages.tsv \
//!     --contexts 64,256,1024 --seeds 1,2,3 --csv eval-12.csv
//! ```
#![allow(clippy::print_stdout)]

use anyhow::{Context, ensure};
use clap::Parser;
use std::{io::Write, path::PathBuf, time::Instant};
use tenstore::GenStore;
use zkml::{
    Element, Shape, Tensor,
    model::llm::Driver,
    parser::{
        llm::{
            models::{LLMModelLoader, gemma3::Gemma3, gpt2::GPT2},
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
}

#[derive(Parser)]
struct Args {
    /// Which architecture the model directory holds.
    #[arg(long, value_enum, default_value = "gpt2")]
    model: ModelKind,
    /// Directory holding `model.safetensors`, `tokenizer.json` and `config.json`.
    #[arg(long)]
    model_dir: PathBuf,
    /// Token sequences: `name<TAB>id,id,...` per line.
    #[arg(long)]
    tokens: PathBuf,
    /// Context lengths to evaluate; each is both the quantization capacity and the window size.
    #[arg(long, value_delimiter = ',', required = true)]
    contexts: Vec<usize>,
    /// Calibration seeds to evaluate; one is drawn at random if none is given.
    #[arg(long, value_delimiter = ',')]
    seeds: Vec<u64>,
    /// Quantize at this context capacity, so calibration runs over this many
    /// tokens rather than over one window. Defaults to the context length.
    #[arg(long)]
    calibration_len: Option<usize>,
    /// Non-overlapping windows taken from each sequence, at most.
    #[arg(long, default_value_t = 2)]
    max_windows: usize,
    /// Optional CSV file for the per-window rows.
    #[arg(long)]
    csv: Option<PathBuf>,
}

/// Next-token log-probabilities, one row of `vocab` per position.
struct LogProbs {
    vocab: usize,
    data: Vec<f64>,
}

impl LogProbs {
    fn from_logits(logits: &[f64], positions: usize, vocab: usize) -> Self {
        let mut data = Vec::with_capacity(positions * vocab);
        for row in logits.chunks(vocab).take(positions) {
            let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let log_sum = row.iter().map(|x| (x - max).exp()).sum::<f64>().ln() + max;
            data.extend(row.iter().map(|x| x - log_sum));
        }
        Self { vocab, data }
    }
    fn row(&self, pos: usize) -> &[f64] {
        &self.data[pos * self.vocab..(pos + 1) * self.vocab]
    }
    fn argmax(&self, pos: usize) -> usize {
        let row = self.row(pos);
        (0..row.len())
            .max_by(|a, b| row[*a].total_cmp(&row[*b]))
            .unwrap_or(0)
    }
}

struct Window {
    name: String,
    tokens: Vec<usize>,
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
        ModelKind::Gpt2 => run::<GPT2>(args, raw),
        ModelKind::Gemma3 => run::<Gemma3>(args, raw),
    }
}

fn run<M>(args: Args, raw: RawSafeTensors) -> anyhow::Result<()>
where
    M: LLMModelLoader<RawSafeTensors>
        + TokenizerLoader<RawSafeTensors>
        + FPTransformModel
        + Default,
{
    let tokenizer = M::default().load_tokenizer(&raw)?;
    let sequences = std::fs::read_to_string(&args.tokens)?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| -> anyhow::Result<(String, Vec<usize>)> {
            let (name, ids) = line.split_once('\t').context("expected `name<TAB>ids`")?;
            let ids = ids
                .split(',')
                .map(|t| t.trim().parse::<usize>())
                .collect::<Result<Vec<_>, _>>()?;
            Ok((name.to_string(), ids))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let calibrations: Vec<u64> = if args.seeds.is_empty() {
        vec![zkml::params::quantization_seed_or_random(None)]
    } else {
        args.seeds.clone()
    };
    let label = |seed: &u64| format!("seed {seed}");

    let mut csv = args
        .csv
        .as_ref()
        .map(|p| -> anyhow::Result<_> {
            let mut w = std::io::BufWriter::new(std::fs::File::create(p)?);
            writeln!(
                w,
                "bits,context,calibration,window,positions,top1,kl,nll_float,nll_quant"
            )?;
            Ok(w)
        })
        .transpose()?;

    println!(
        "{:>4} {:>7} {:<10} {:>7} {:>8} {:>9} {:>10} {:>10}",
        "bits", "context", "calib", "windows", "top1", "kl", "ppl_float", "ppl_quant"
    );
    for &context in &args.contexts {
        let windows: Vec<Window> = sequences
            .iter()
            .flat_map(|(name, ids)| {
                ids.chunks_exact(context)
                    .take(args.max_windows)
                    .enumerate()
                    .map(move |(i, w)| Window {
                        name: format!("{name}#{i}"),
                        tokens: w.to_vec(),
                    })
            })
            .collect();
        if windows.is_empty() {
            println!("context {context}: no sequence is that long, skipped");
            continue;
        }

        // Float reference, shared by every calibration at this context.
        let float_driver = Driver::load_from_model(M::default(), &raw, Some(context))?;
        let vocab = float_driver.vocab_size();
        let float_lp = windows
            .iter()
            .map(|w| -> anyhow::Result<LogProbs> {
                let input = Tensor::new(
                    Shape::new(vec![context]),
                    w.tokens.iter().map(|&t| t as f32).collect(),
                )?;
                let logits = logits_of(&float_driver, input, context, vocab, |x: &f32| *x as f64)?;
                Ok(LogProbs::from_logits(&logits, context, vocab))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;

        for calibration in &calibrations {
            let started = Instant::now();
            let capacity = args.calibration_len.unwrap_or(context).max(context);
            let loaded = Driver::load_from_model(M::default(), &raw, Some(capacity))?;
            let (quant_driver, md) =
                loaded.into_provable_llm_with_transform::<M>(&tokenizer, *calibration)?;
            let argmax_id = quant_driver.md.argmax;
            let sf = *md
                .layer_input_scaling_factor(argmax_id)
                .first()
                .context("no scaling for the logits")?;

            let (mut agree, mut kl, mut nll_f, mut nll_q, mut positions) =
                (0usize, 0f64, 0f64, 0f64, 0usize);
            for (w, flp) in windows.iter().zip(&float_lp) {
                let input = Tensor::new(
                    Shape::new(vec![context]),
                    w.tokens.iter().map(|&t| t as Element).collect(),
                )?;
                let logits = logits_of(&quant_driver, input, context, vocab, |x: &Element| {
                    sf.dequantize(x) as f64
                })?;
                let qlp = LogProbs::from_logits(&logits, context, vocab);
                let (mut w_agree, mut w_kl, mut w_nf, mut w_nq) = (0usize, 0f64, 0f64, 0f64);
                for pos in 0..context {
                    w_agree += usize::from(flp.argmax(pos) == qlp.argmax(pos));
                    w_kl += flp
                        .row(pos)
                        .iter()
                        .zip(qlp.row(pos))
                        .map(|(p, q)| p.exp() * (p - q))
                        .sum::<f64>();
                    if pos + 1 < context {
                        let next = w.tokens[pos + 1];
                        w_nf -= flp.row(pos)[next];
                        w_nq -= qlp.row(pos)[next];
                    }
                }
                if let Some(csv) = csv.as_mut() {
                    writeln!(
                        csv,
                        "{},{context},{},{},{context},{},{},{},{}",
                        *BIT_LEN,
                        label(calibration),
                        w.name.replace(',', ";"),
                        w_agree as f64 / context as f64,
                        w_kl / context as f64,
                        w_nf / (context - 1) as f64,
                        w_nq / (context - 1) as f64,
                    )?;
                }
                agree += w_agree;
                kl += w_kl;
                nll_f += w_nf;
                nll_q += w_nq;
                positions += context;
            }
            let scored = (positions - windows.len()) as f64;
            println!(
                "{:>4} {:>7} {:<10} {:>7} {:>7.2}% {:>9.5} {:>10.3} {:>10.3}   ({:.0}s)",
                *BIT_LEN,
                context,
                label(calibration),
                windows.len(),
                100.0 * agree as f64 / positions as f64,
                kl / positions as f64,
                (nll_f / scored).exp(),
                (nll_q / scored).exp(),
                started.elapsed().as_secs_f64(),
            );
        }
    }
    Ok(())
}

/// Run one full-sequence pass and return the logits as `[positions, vocab]`, converted with
/// `to_f64` (a dequantization for a quantized model).
fn logits_of<N>(
    driver: &Driver<N>,
    input: Tensor<N>,
    positions: usize,
    vocab: usize,
    to_f64: impl Fn(&N) -> f64,
) -> anyhow::Result<Vec<f64>>
where
    N: zkml::tensor::TensorTypeParam,
    zkml::layers::Layer<N>: zkml::layers::provable::Evaluate<N>,
{
    let mut store = GenStore::default();
    let trace = driver.run(vec![input], &mut store)?;
    let step = trace
        .get_step(&driver.md.argmax)
        .context("no logits step")?;
    let logits = step.inputs()[0].tensor()?;
    let shape = logits.shape().clone().into_vec();
    ensure!(
        shape.len() == 2 && shape[0] >= positions && shape[1] >= vocab,
        "unexpected logits shape {shape:?}"
    );
    let cols = shape[1];
    let data = logits.data();
    Ok((0..positions)
        .flat_map(|r| data[r * cols..r * cols + vocab].iter().map(&to_f64))
        .collect())
}
