//! Per-layer quantization drift for an LLM (GPT-2, Gemma 3 or Llama 2) in safetensors format.
//!
//! Parses the model once, quantizes a copy exactly as `deep-prove-worker one-shot` does (same
//! calibration seed, same `ZKML_BIT_LEN`), then runs the float graph and the quantized graph over
//! the same token sequence in a single full-sequence pass. Quantization keeps node IDs, so every
//! float node lines up with its quantized counterpart; when a `Requant` follows a node, its output
//! is what the rest of the graph sees, so that is what gets compared.
//!
//! For each node output it reports, in topological order:
//! - `rel_l2`: ||deq(q) - f|| / ||f||, the relative error of the dequantized output;
//! - `cos`: cosine similarity between the two;
//! - `clip%`: share of quantized values sitting on the edge of their domain (saturation);
//! - `bits`: width of that domain, and `scale`, the value of one quantized step.
//!
//! Example:
//! ```sh
//! ZKML_BIT_LEN=16 cargo run --release -p zkml --example llm-layer-drift -- \
//!     --model-dir model_cache/openai-community/gpt2 --prompt "The snow is" \
//!     --continuation 523,6546,326,340,338,1327,284,766 --seed 3686959246995759686 \
//!     --csv drift-16.csv
//! ```
#![allow(clippy::print_stdout)]

use anyhow::{Context, ensure};
use clap::Parser;
use std::{collections::HashMap, io::Write, path::PathBuf};
use tenstore::GenStore;
use zkml::{
    Element, Shape, Tensor,
    graph::graph::{Node, NodeId},
    layers::{Layer, provable::Evaluate},
    model::llm::Driver,
    number::Number,
    parser::{
        llm::{
            HFTokenizer, LLMTokenizer,
            models::{LLMModelLoader, gemma3::Gemma3, gpt2::GPT2, llama2::Llama2},
            tokenizer::TokenizerLoader,
        },
        safe::RawSafeTensors,
    },
    quantization::{BIT_LEN, ModelMetadata, llm_quant::FPTransformModel},
    tensor::WrappedTensor,
};

#[derive(Clone, Copy, clap::ValueEnum)]
enum ModelKind {
    Gpt2,
    Gemma3,
    /// Llama 2 architecture (e.g. TinyLlama).
    Llama2,
}

type Quantized = (Driver<Element>, ModelMetadata);

/// A model's accuracy path: its function-preserving float rewrite and its quantization.
struct AccuracyPath {
    adapt: fn(Driver<f32>) -> anyhow::Result<Driver<f32>>,
    quantize: fn(Driver<f32>, &HFTokenizer, u64) -> anyhow::Result<Quantized>,
}

impl AccuracyPath {
    fn of<M: FPTransformModel>() -> Self {
        Self {
            adapt: M::adapt_model,
            quantize: |driver, tokenizer, seed| {
                driver.into_provable_llm_with_transform::<M>(tokenizer, seed)
            },
        }
    }
}

#[derive(Parser)]
struct Args {
    /// Which architecture the model directory holds.
    #[arg(long, value_enum, default_value = "gpt2")]
    model: ModelKind,
    /// Directory holding `model.safetensors`, `tokenizer.json` and `config.json`.
    #[arg(long)]
    model_dir: PathBuf,
    /// Prompt to tokenize.
    #[arg(long)]
    prompt: String,
    /// Token IDs appended after the prompt, comma separated (e.g. a reference continuation), so
    /// both graphs see the exact same sequence.
    #[arg(long, value_delimiter = ',')]
    continuation: Vec<usize>,
    /// Quantization calibration seed, as passed to `--quantization-seed`; drawn at random if not
    /// given.
    #[arg(long)]
    seed: Option<u64>,
    /// Optional CSV file to write the per-node rows to.
    #[arg(long)]
    csv: Option<PathBuf>,
    /// Instead of the drift report, compare the float model with the float model rewritten by the
    /// `--accuracy` transform (LayerNorm folded into RMSNorm, Hadamard rotations), and exit.
    #[arg(long)]
    check_transform: bool,
    /// Quantize as the `--accuracy` path does (float rewrite, LLM strategy). The float reference
    /// is then the rewritten float model, which matches GPT-2's outputs (see --check-transform).
    #[arg(long)]
    accuracy: bool,
    /// With --accuracy, quantize at this context capacity, so calibration runs over this many
    /// tokens rather than over as many as are evaluated. Defaults to the evaluated length.
    #[arg(long, requires = "accuracy")]
    calibration_len: Option<usize>,
}

struct Row {
    node: NodeId,
    port: usize,
    kind: String,
    requant: bool,
    shape: Vec<usize>,
    rel_l2: f64,
    /// Error of this layer alone: float layer run on the dequantized quantized inputs.
    local: Option<f64>,
    /// rel_l2 restricted to the channels (last dim) outside the top 1% by mean |float value|:
    /// how well the ordinary channels survive next to outliers.
    bulk: f64,
    cos: f64,
    max_abs_err: f64,
    float_rms: f64,
    /// Largest absolute value of the float output.
    float_max: f64,
    clip_frac: f64,
    bits: usize,
    scale: f32,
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
        ModelKind::Gpt2 => run::<GPT2>(args, raw, Some(AccuracyPath::of::<GPT2>())),
        ModelKind::Gemma3 => run::<Gemma3>(args, raw, Some(AccuracyPath::of::<Gemma3>())),
        ModelKind::Llama2 => run::<Llama2>(args, raw, Some(AccuracyPath::of::<Llama2>())),
    }
}

fn run<M>(args: Args, raw: RawSafeTensors, accuracy: Option<AccuracyPath>) -> anyhow::Result<()>
where
    M: LLMModelLoader<RawSafeTensors> + TokenizerLoader<RawSafeTensors> + Default,
{
    ensure!(
        accuracy.is_some() || !(args.accuracy || args.check_transform),
        "this model has no accuracy path: drop --accuracy and --check-transform"
    );
    let tokenizer = M::default().load_tokenizer(&raw)?;
    let mut tokens: Vec<usize> = tokenizer
        .tokenize(&args.prompt)
        .into_iter()
        .map(|t| t.as_number::<f32>() as usize)
        .collect();
    tokens.extend(&args.continuation);
    let seq_len = tokens.len();
    println!(
        "BIT_LEN={} sequence ({seq_len} tokens): {tokens:?}",
        *BIT_LEN
    );

    if args.check_transform {
        let original = Driver::load_from_model(M::default(), &raw, Some(seq_len))?;
        let to_transform = Driver::load_from_model(M::default(), &raw, Some(seq_len))?;
        let adapt = accuracy
            .as_ref()
            .map(|a| a.adapt)
            .context("no accuracy path")?;
        return check_transform(adapt, original, to_transform, &tokens, &tokenizer);
    }
    let seed = zkml::params::quantization_seed_or_random(args.seed);
    let (float_driver, (quant_driver, md)) = if let Some(path) = accuracy.filter(|_| args.accuracy)
    {
        let load = |cap: usize| Driver::load_from_model(M::default(), &raw, Some(cap));
        let reference = (path.adapt)(load(seq_len)?)?;
        let capacity = args.calibration_len.unwrap_or(seq_len).max(seq_len);
        let quantized = (path.quantize)(load(capacity)?, &tokenizer, seed)?;
        (reference, quantized)
    } else {
        let float_driver = Driver::load_from_model(M::default(), &raw, Some(seq_len))?;
        let quantized = float_driver
            .clone()
            .into_provable_llm(&tokenizer, seed, None)?;
        (float_driver, quantized)
    };
    println!(
        "quantization: {}, calibration seed {seed}",
        if args.accuracy { "accuracy" } else { "default" }
    );

    let mut float_store = GenStore::default();
    let float_trace = float_driver.model.run(
        vec![Tensor::new(
            Shape::new(vec![seq_len]),
            tokens.iter().map(|&t| t as f32).collect(),
        )?],
        &mut float_store,
    )?;
    let mut quant_store = GenStore::default();
    let quant_trace = quant_driver.model.run(
        vec![Tensor::new(
            Shape::new(vec![seq_len]),
            tokens.iter().map(|&t| t as Element).collect(),
        )?],
        &mut quant_store,
    )?;

    // (node, output port) -> the requant node consuming it, if any.
    let qgraph = quant_driver.model.graph();
    let qnodes: HashMap<NodeId, &Node<Layer<Element>>> =
        qgraph.nodes().map(|(id, n)| (*id, n)).collect();
    let mut requant_of: HashMap<(NodeId, usize), NodeId> = HashMap::new();
    for (&id, node) in &qnodes {
        if let Node::Inner(Layer::Requant(_)) = node {
            for (_, edge) in qgraph.incomings(id) {
                for feed in edge.feeds() {
                    let src = feed.source();
                    requant_of.insert((src.node_id(), src.port().into()), id);
                }
            }
        }
    }

    let mut rows = vec![];
    for (id, layer) in float_driver.model.graph().forward_inners() {
        let Some(fstep) = float_trace.get_step(&id) else {
            continue;
        };
        if !matches!(qnodes.get(&id), Some(Node::Inner(_))) {
            println!(
                "{id} ({}) has no quantized counterpart, skipped",
                layer.short_name()
            );
            continue;
        }
        let scalings = md.layer_output_scaling_factor(id);
        // Re-run the float layer on what the quantized layer actually received, dequantized.
        // Embeddings take raw token IDs, which have no meaningful dequantization.
        let local_ref: Option<Vec<Tensor<f32>>> = if matches!(layer, Layer::Embeddings(_)) {
            None
        } else {
            (|| -> anyhow::Result<Vec<Tensor<f32>>> {
                let qstep = quant_trace.get_step(&id).context("no quantized step")?;
                let in_scalings = md.layer_input_scaling_factor(id);
                ensure!(
                    in_scalings.len() == qstep.inputs().len(),
                    "input scalings mismatch"
                );
                let inputs = qstep
                    .inputs()
                    .iter()
                    .zip(fstep.inputs())
                    .zip(in_scalings)
                    .map(|((qh, fh), sf)| {
                        let qt = qh.tensor()?;
                        let fshape = fh.tensor()?.shape().clone();
                        let q = crop(
                            qt.data(),
                            &qt.shape().clone().into_vec(),
                            &fshape.clone().into_vec(),
                        )?;
                        let deq = q.iter().map(|x| sf.dequantize(x)).collect();
                        WrappedTensor::try_from(Tensor::new(fshape, deq)?)
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?;
                let refs: Vec<&WrappedTensor<f32>> = inputs.iter().collect();
                let out = layer.evaluate(&refs)?;
                out.outputs()
                    .into_iter()
                    .map(|w| Tensor::try_from(w.clone()))
                    .collect()
            })()
            .ok()
        };
        for (port, fhandle) in fstep.outputs().iter().enumerate() {
            let (src, requant) = match requant_of.get(&(id, port)) {
                Some(rid) => ((*rid, 0), true),
                None => ((id, port), false),
            };
            let Some(qstep) = quant_trace.get_step(&src.0) else {
                continue;
            };
            let Some(sf) = scalings.get(port) else {
                continue;
            };
            let ftensor = fhandle.tensor()?;
            let qtensor = qstep.outputs()[src.1].tensor()?;
            let fshape = ftensor.shape().clone().into_vec();
            let q = crop(qtensor.data(), &qtensor.shape().clone().into_vec(), &fshape)
                .with_context(|| format!("{id} ({}) port {port}", layer.short_name()))?;
            let f = ftensor.data();

            let (lo, hi) = sf.domain();
            let (mut err2, mut f2, mut q2, mut dot, mut max_err, mut clipped, mut f_max) =
                (0f64, 0f64, 0f64, 0f64, 0f64, 0usize, 0f64);
            for (&qi, &fi) in q.iter().zip(f.iter()) {
                let d = sf.dequantize(&qi) as f64;
                let fi = fi as f64;
                err2 += (d - fi).powi(2);
                f2 += fi * fi;
                q2 += d * d;
                dot += d * fi;
                max_err = max_err.max((d - fi).abs());
                f_max = f_max.max(fi.abs());
                clipped += usize::from(qi <= lo || qi >= hi);
            }
            let n = f.len().max(1) as f64;
            let bulk = bulk_rel_l2(f, &q, *fshape.last().unwrap_or(&1), sf);
            let local = local_ref
                .as_ref()
                .and_then(|outs| outs.get(port))
                .and_then(|g| {
                    (g.data().len() == q.len()).then(|| {
                        let (mut e2, mut g2) = (0f64, 0f64);
                        for (qi, gi) in q.iter().zip(g.data()) {
                            let gi = *gi as f64;
                            e2 += (sf.dequantize(qi) as f64 - gi).powi(2);
                            g2 += gi * gi;
                        }
                        (e2 / g2.max(f64::MIN_POSITIVE)).sqrt()
                    })
                });
            rows.push(Row {
                node: id,
                port,
                kind: layer.short_name().to_string(),
                requant,
                shape: fshape,
                rel_l2: (err2 / f2.max(f64::MIN_POSITIVE)).sqrt(),
                local,
                bulk,
                cos: dot / (f2.sqrt() * q2.sqrt()).max(f64::MIN_POSITIVE),
                max_abs_err: max_err,
                float_rms: (f2 / n).sqrt(),
                float_max: f_max,
                clip_frac: clipped as f64 / n,
                bits: sf.bit_size() + 1,
                scale: sf.scale(),
            });
        }
    }

    println!(
        "\n{:>6} {:>2} {:<22} {:>3} {:<16} {:>9} {:>9} {:>9} {:>8} {:>10} {:>10} {:>7} {:>4} {:>10}",
        "node",
        "p",
        "layer",
        "rq",
        "shape",
        "rel_l2",
        "local",
        "bulk",
        "cos",
        "max_err",
        "f_rms",
        "clip%",
        "bits",
        "scale"
    );
    for r in &rows {
        println!(
            "{:>6} {:>2} {:<22} {:>3} {:<16} {:>9.4} {:>9} {:>9.4} {:>8.4} {:>10.4} {:>10.4} {:>7.3} {:>4} {:>10.3e}",
            r.node.to_string(),
            r.port,
            truncate(&r.kind, 22),
            if r.requant { "y" } else { "" },
            format!("{:?}", r.shape),
            r.rel_l2,
            r.local.map_or("-".to_string(), |l| format!("{l:.4}")),
            r.bulk,
            r.cos,
            r.max_abs_err,
            r.float_rms,
            100.0 * r.clip_frac,
            r.bits,
            r.scale,
        );
    }

    // How each residual Add rescales its two inputs onto the output scale: the multipliers are
    // fixed point with FIXED_POINT_SCALE = 15 fractional bits unless the i64 budget forced them
    // to be shifted down, which shows up as a multiplier with fewer significant bits.
    println!(
        "\n{:>6} {:>10} {:>10} {:>10} {:>5} {:>5} {:>8} {:>8} {:>6} {:>4}",
        "add",
        "l_scale",
        "r_scale",
        "out_scale",
        "l_bit",
        "r_bit",
        "l_mult",
        "r_mult",
        "shift",
        "ibit"
    );
    for (id, layer) in quant_driver.model.graph().forward_inners() {
        if !matches!(layer, Layer::Add(_)) {
            continue;
        }
        let ins = md.layer_input_scaling_factor(id);
        let outs = md.layer_output_scaling_factor(id);
        if ins.len() != 2 || outs.is_empty() {
            continue;
        }
        let info = zkml::layers::add::AddQuantInfo::new(ins[0], ins[1], outs[0]);
        println!(
            "{:>6} {:>10.3e} {:>10.3e} {:>10.3e} {:>5} {:>5} {:>8} {:>8} {:>6} {:>4}",
            id.to_string(),
            ins[0].scale(),
            ins[1].scale(),
            outs[0].scale(),
            ins[0].bit_size() + 1,
            ins[1].bit_size() + 1,
            info.left_scale(),
            info.right_scale(),
            info.right_shift(),
            info.intermediate_bit_size(),
        );
    }

    // Final next-token predictions of both graphs, position by position.
    let fout = float_trace.outputs()[0].tensor()?;
    let qout = quant_trace.outputs()[0].tensor()?;
    let fpred: Vec<usize> = fout.data().iter().map(|x| x.to_usize()).collect();
    let qpred: Vec<usize> = qout.data().iter().map(|x| x.to_usize()).collect();
    println!("\nnext-token predictions per position:");
    println!(
        "  float: {:?}",
        tokenizer_decode_each(&tokenizer, &fpred[..seq_len])
    );
    println!(
        "  quant: {:?}",
        tokenizer_decode_each(&tokenizer, &qpred[..seq_len])
    );

    if let Some(path) = &args.csv {
        let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
        writeln!(
            w,
            "node,port,layer,requant,shape,rel_l2,local,bulk,cos,max_abs_err,float_rms,clip_frac,bits,scale,float_max"
        )?;
        for r in &rows {
            writeln!(
                w,
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                r.node,
                r.port,
                r.kind,
                r.requant,
                r.shape
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join("x"),
                r.rel_l2,
                r.local.map_or(String::new(), |l| l.to_string()),
                r.bulk,
                r.cos,
                r.max_abs_err,
                r.float_rms,
                r.clip_frac,
                r.bits,
                r.scale,
                r.float_max
            )?;
        }
        println!("\nwrote {}", path.display());
    }
    Ok(())
}

/// Keep the leading `want` corner of a row-major tensor of shape `have`, dropping padding.
fn crop(data: &[Element], have: &[usize], want: &[usize]) -> anyhow::Result<Vec<Element>> {
    if have == want {
        return Ok(data.to_vec());
    }
    ensure!(
        have.len() == want.len() && have.iter().zip(want).all(|(h, w)| h >= w),
        "quantized shape {have:?} cannot be cropped to float shape {want:?}"
    );
    let strides: Vec<usize> = (0..have.len())
        .map(|i| have[i + 1..].iter().product())
        .collect();
    let total: usize = want.iter().product();
    let mut out = Vec::with_capacity(total);
    let mut idx = vec![0usize; want.len()];
    for _ in 0..total {
        out.push(data[idx.iter().zip(&strides).map(|(i, s)| i * s).sum::<usize>()]);
        for d in (0..want.len()).rev() {
            idx[d] += 1;
            if idx[d] < want[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Ok(out)
}

fn truncate(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

fn tokenizer_decode_each(tok: &impl LLMTokenizer, ids: &[usize]) -> Vec<String> {
    ids.iter()
        .map(|&i| tok.detokenize(&[zkml::parser::llm::Token::from(i)]))
        .collect()
}

/// Relative L2 error over the channels (last dimension) that are not in the top 1% by mean
/// absolute float value.
fn bulk_rel_l2(
    f: &[f32],
    q: &[Element],
    channels: usize,
    sf: &zkml::quantization::ScalingFactor,
) -> f64 {
    let channels = channels.max(1);
    let mut mean_abs = vec![0f64; channels];
    for (i, x) in f.iter().enumerate() {
        mean_abs[i % channels] += (*x as f64).abs();
    }
    let mut order: Vec<usize> = (0..channels).collect();
    order.sort_by(|a, b| mean_abs[*b].total_cmp(&mean_abs[*a]));
    let mut outlier = vec![false; channels];
    for &c in order.iter().take(channels / 100) {
        outlier[c] = true;
    }
    let (mut e2, mut f2) = (0f64, 0f64);
    for (i, (fi, qi)) in f.iter().zip(q).enumerate() {
        if outlier[i % channels] {
            continue;
        }
        let fi = *fi as f64;
        e2 += (sf.dequantize(qi) as f64 - fi).powi(2);
        f2 += fi * fi;
    }
    (e2 / f2.max(f64::MIN_POSITIVE)).sqrt()
}

/// Run the float model before and after its accuracy rewrite `adapt` and compare the logits.
fn check_transform(
    adapt: fn(Driver<f32>) -> anyhow::Result<Driver<f32>>,
    original: Driver<f32>,
    to_transform: Driver<f32>,
    tokens: &[usize],
    tokenizer: &impl LLMTokenizer,
) -> anyhow::Result<()> {
    let float_driver = &original;
    let transformed = adapt(to_transform)?;
    let seq_len = tokens.len();
    let input = || {
        Tensor::new(
            Shape::new(vec![seq_len]),
            tokens.iter().map(|&t| t as f32).collect(),
        )
    };
    let logits = |driver: &Driver<f32>| -> anyhow::Result<(Vec<f32>, Vec<usize>)> {
        let trace = driver.model.run(vec![input()?], &mut GenStore::default())?;
        driver.model.reset();
        let step = trace
            .get_step(&driver.md.argmax)
            .context("no logits step")?;
        let logits = step.inputs()[0].tensor()?.data().clone();
        let preds = trace.outputs()[0]
            .tensor()?
            .data()
            .iter()
            .map(|x| x.to_usize())
            .collect();
        Ok((logits, preds))
    };
    // Two independently loaded models: layers such as the attention mask keep caches that
    // clones share.
    println!("running original float model");
    let (a, pa) = logits(float_driver)?;
    println!("running transformed float model");
    let (b, pb) = logits(&transformed)?;
    ensure!(
        a.len() == b.len(),
        "logit shapes differ: {} vs {}",
        a.len(),
        b.len()
    );
    let (mut e2, mut a2, mut max_err, mut max_abs) = (0f64, 0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(&b) {
        let (x, y) = (*x as f64, *y as f64);
        e2 += (x - y).powi(2);
        a2 += x * x;
        max_err = max_err.max((x - y).abs());
        max_abs = max_abs.max(x.abs());
    }
    println!("logits: {} values, max |logit| {max_abs:.3}", a.len());
    println!(
        "original vs transformed: rel_l2 {:.3e}, max abs diff {max_err:.3e}",
        (e2 / a2).sqrt()
    );
    println!(
        "original    : {:?}",
        tokenizer_decode_each(tokenizer, &pa[..seq_len])
    );
    println!(
        "transformed : {:?}",
        tokenizer_decode_each(tokenizer, &pb[..seq_len])
    );
    println!(
        "predictions identical at {}/{seq_len} positions",
        pa.iter()
            .zip(&pb)
            .take(seq_len)
            .filter(|(x, y)| x == y)
            .count()
    );
    Ok(())
}
