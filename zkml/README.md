# ZKML Inference Proving

**WARNING**: This codebase is not audited and not production ready and is provided as is. Use at your own risk.

## Overview

DeepProve is a framework for proving inference of neural networks using cryptographic techniques based on sumchecks and logup GKR. Proving time is sublinear in the size of the model, providing order-of-magnitude speedups compared to other inference proving frameworks.

**First-class LLM support**: DeepProve proves end-to-end inference for transformer-based LLMs including **GPT-2**, **Gemma 3**, and **Llama 2**, covering all transformer layer types from embeddings through to next-token argmax. MLP and CNN inference is also supported.

The framework quantizes weights and activations into a fixed zero-centered range. The default range is `[-2^15, 2^15-1]` (16-bit symmetric quantization); the bit width can be set via the `ZKML_BIT_LEN` environment variable (typical values: 8, 10, 12, 16).

## How DeepProve Works

DeepProve is built on a few simple ideas. If you skim only one section of this document, this is the one.

### 1. Certify, don't re-execute

A naïve ZK system would re-run each token's forward pass inside a circuit. For a sequence of length `t` and a per-token circuit of size `|C|`, that gives `O(t² · |C|)` prover work — unworkable on real-world LLMs.

DeepProve instead concatenates the input tokens and the claimed output tokens into a single sequence, and runs the model on that sequence **once**. Because of the causal attention mask and the deterministic argmax at the output, the model's prediction at position `t` certifies the token at position `t+1`. We prove a single forward pass; the structure of attention does the rest.

### 2. Pre-process the model once

A model file in SafeTensors, GGUF, or ONNX format is parsed into an operator graph, quantized into integer-only arithmetic (post-training static quantization, calibrated on a representative dataset), and committed to with a polynomial commitment scheme. The result is a reusable proving context (`*.pk` / `*.vk`) that amortizes across every subsequent inference proof.

### 3. Prove layer-by-layer, then chain

For every layer in the graph we run a specialised protocol:

- **Linear ops** (MatMul, Conv, RMSNorm, LayerNorm) — efficient sum-check protocols
- **Non-linear ops** (Softmax, GeLU, requantization) — LogUp-GKR lookup arguments

Per-layer claims chain back-to-front in a GKR-style composition, producing a single end-to-end proof.

The polynomial commitment scheme used in the public binaries is **HyperKZG**, built on top of [arkworks](https://arkworks.rs/), on the CPU or with `--features cuda` on the GPU. The whole proof runs over the scalar field of a pairing-friendly curve, chosen at runtime with `--curve`:

- `bn254` (the default): the faster of the two, but the improved number-field-sieve attacks bring it down to about 100 bits of security;
- `bls12-381`: about 120–128 bits of security, for roughly 7% more proving time and a slightly larger verifying key.

Parameter files (`.pk`, `.vk`) and one-shot proof files record their curve: commands that read them take the curve from the file, refuse a different one asked for with `--curve`, and `verify` needs no flag at all. Proofs fetched from a gateway don't record it, but decode under one curve only, which `verify` detects. In gateway mode, a worker's `--curve` must match the curve the gateway's contexts were generated for.

## Documentation

Deeper technical write-ups — proof protocols for each layer (embeddings, QKV, multi-head attention, positional encoding, LayerNorm, RMSNorm, argmax), softmax, EinSum, ReLU, MaxPool, range checks, lookup tables, and commitment schemes — live in [`docs/`](docs/) and are built with [mdBook](https://github.com/rust-lang/mdBook) + [mdbook-katex](https://github.com/lzanini/mdbook-katex):

```bash
cargo install mdbook
cargo install mdbook-katex
mdbook build docs --open
```

## Supported Models & Layers

### Transformer (LLM)

The recommended path is **SafeTensors via Hugging Face**: pass `--hf <model-id>` and `bench-llm` will fetch and cache the weights automatically on first run. GGUF (`--gguf <path|url>`) and ONNX models are also supported.

| Model | Recommended loader | Notes |
|-------|--------------------|-------|
| **GPT-2** | `--hf openai-community/gpt2` | SafeTensors auto-downloaded from HF. GGUF also supported (`--gguf gpt2.Q2_K.gguf`) |
| **Gemma 3** | `--hf google/gemma-3-1b-it` | SafeTensors only |
| **Llama 2** | `--hf meta-llama/Llama-2-7b-hf` | SafeTensors only. `--accuracy` mode currently falls back to default quantization for Llama 2 |

Supported transformer layers:

- **Embeddings** — provable token vocabulary lookup
- **Positional encoding** — Absolute and Rotary (RoPE)
- **Attention mask** — causal masking for auto-regressive generation
- **EinSum / Multi-head attention** — batched matrix multiplication for QK^T and OV projections
- **Softmax** — with provable range checks
- **LayerNorm / RMSNorm** — vector normalization with proofs
- **Argmax / Logits** — next-token prediction output layer

### Traditional (MLP / CNN)

- **Dense** — fully connected layers
- **Conv2D** — convolutions with FFT-based optimization
- **Activations** — ReLU, GELU
- **Pooling** — MaxPool
- **Reshape / Flatten / Add** — tensor manipulation and residual connections

## Installation

### Prerequisites

- **Rust + Cargo** (latest stable)
- **Python 3.10+** — only required if you plan to run the MLP/CNN benchmark harness `bench.py`
- **CUDA 12.x toolkit + NVIDIA driver** — only required for the GPU build

### Build (CPU)

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source $HOME/.cargo/env
cargo build --release -p zkml --bin bench-llm
```

### Build (GPU)

DeepProve ships two GPU feature flags:

| Feature | Platform | Effect |
|---------|----------|--------|
| `cuda` | Linux + NVIDIA | Replaces the CPU PCS with `HyperKZGGpu` and runs inference on burn's CUDA backend — **fastest path** |
| `wgpu` | Linux / macOS / Windows | Cross-platform GPU inference; PCS still runs on CPU |

```bash
# Linux + NVIDIA: full GPU acceleration (inference + PCS)
cargo build --release --features cuda -p zkml --bin bench-llm

# Cross-platform GPU inference only
cargo build --release --features wgpu -p zkml --bin bench-llm
```

The default (no `--features` flag) is a CPU-only build using the `ndarray` backend.

## Quickstart: Prove GPT-2 Inference End-to-End

This walkthrough builds the binary, fetches GPT-2 from Hugging Face, and produces an end-to-end inference proof.

### 1. Build

```bash
cargo build --release -p zkml --bin bench-llm
```

### 2. Get a GPT-2 model

The recommended path is `--hf openai-community/gpt2`: `bench-llm` will fetch the SafeTensors weights and tokenizer from Hugging Face on first run and cache them locally for subsequent runs — no manual download required. SafeTensors is the most widely-used checkpoint format for transformer models, which is why we lead with it.

GGUF (`--gguf <path|url>`) and ONNX checkpoints are also supported; the GGUF path is convenient if you already have a pre-quantized file (e.g. `gpt2.Q2_K.gguf`).

### 3. Prove a single sequence

```bash
cargo run --release --bin bench-llm -- \
  --model gpt2 --hf openai-community/gpt2 --sequence 64
```

This builds the proving context, runs inference on a 64-token random prompt, generates a proof, and verifies it. Two CSV files are produced (see *Reading the output* below).

### 4. Sweep multiple sequence lengths

```bash
cargo run --release --bin bench-llm -- \
  --model gpt2 --hf openai-community/gpt2 --sequence 64,128,256,512
```

Each sequence length appends one row to the bench CSV.

### 5. Run on GPU

Linux + NVIDIA:

```bash
cargo run --release --features cuda --bin bench-llm -- \
  --model gpt2 --hf openai-community/gpt2 --sequence 64
```

The `cuda` feature switches the PCS to `HyperKZGGpu` and runs inference on the GPU backend.

### 6. Cache the proving context

The proving context (`pk` / `vk`) is the most expensive one-off step. Save it to disk once and reuse it across runs:

```bash
# First run: generate and save
cargo run --release --bin bench-llm -- \
  --model gpt2 --hf openai-community/gpt2 --sequence 64 \
  --save-params setup

# Subsequent runs: skip context generation
cargo run --release --bin bench-llm -- \
  --model gpt2 --hf openai-community/gpt2 --sequence 64 \
  --load-params setup
```

This writes/reads `setup.pk` and `setup.vk` in the current directory.

Saved parameters commit to one particular quantization of the model, and quantization calibration
draws randomness. The seed it draws from is recorded in the parameters, and `--load-params` adopts
it, so the reloading run re-derives the same calibrated model. Pass `--quantization-seed <u64>`
when generating to choose the seed; otherwise one is drawn at random and logged.

The KZG trapdoor behind the parameters is drawn separately, from OS entropy, and discarded. It is
never derived from the quantization seed, which is public. For development only,
`--kzg-trapdoor-file <path>` (a file holding 64 hex characters) makes it reproducible, at the cost
of making the parameters insecure: anyone holding that file can forge proofs.

That still means a verifier has to trust whoever generated the parameters, since they could have
kept the trapdoor. To remove that trust, load the SRS from a public powers-of-tau ceremony, whose
trapdoor nobody knows as long as one participant was honest. The ceremony has to be for the curve
in use, and each curve's ceremonies publish their own format:

```bash
# BN254 (the default): a snarkjs `.ptau` file and its BLAKE2b-512 digest
cargo run --release --bin bench-llm -- \
  --model gpt2 --hf openai-community/gpt2 --sequence 64 \
  --srs-ceremony ppot_0080_20.ptau --srs-ceremony-digest <128 hex characters> \
  --save-params setup

# BLS12-381: a Zcash `powersoftau` challenge and its SHA-256 digest
cargo run --release --bin bench-llm -- \
  --model gpt2 --hf openai-community/gpt2 --sequence 64 --curve bls12-381 \
  --srs-ceremony zcash_powersoftau_challenge \
  --srs-ceremony-digest 5e0b8e2d6e421e114f7fb9cf87191c96cffe028d6a2ee23779e9accaa81eb04f \
  --save-params setup
```

The file must hold at least `2^v + 1` G1 powers, where `v` is the largest number of variables of a
committed polynomial chunk: polynomials are committed in chunks of `2^20` coefficients, so `v = 20`
for GPT-2, and the error message names the requirement if the file is too small. Pass the digest
published for the file: without it the file is still checked to be a consistent set of powers, but
not tied to the public ceremony. The transcript name and digest are recorded in the parameters, and
`verify` reports them. The worker's `setup` and `one-shot` take the same flags.

**BN254.** A snarkjs `.ptau` transcript, such as the Perpetual Powers of Tau files
(`ppot_0080_<k>.ptau`, published by PSE; GPT-2 needs `k = 20`), identified by the BLAKE2b-512
digest the ceremony publishes (`b2sum` prints it).

**BLS12-381.** A transcript in the uncompressed "challenge" format of the Zcash `powersoftau` tool,
identified by its SHA-256 digest (`sha256sum` prints it). Two ceremonies publish files in this
format:

- **Zcash's Powers of Tau** (2018, 87 participants and a random beacon, `2^21` powers: enough for
  chunks of up to 21 variables). Its transcript is the concatenation of every round's uncompressed
  accumulator and public key, 107.5 GB, on the
  [Internet Archive](https://archive.org/details/transcript_201804); the
  [attestations](https://github.com/ZcashFoundation/powersoftau-attestations) list each round's
  response hash. The final challenge is the hash of the beacon's response (attestation 0088)
  followed by the last round's accumulator, 1.2 GB:

  ```bash
  curl -fLO https://archive.org/download/transcript_201804/transcript
  sha1sum transcript  # da57abe02c34991b5dac659b53a9d77c61565d6d, as listed by the Internet Archive
  # Optional, to check the ceremony itself: `cargo run --release --bin verify` from
  # https://github.com/ebfull/powersoftau, in the directory holding `transcript`, replays every
  # round and prints each response hash, the last one being the beacon's.
  BEACON=88dc1dc6914e44568e8511eace177e6ecd9da9a9bd8f67e4c0c9f215b517db4d1d54a755d051978dbb85ef947918193c93cd4cf4c99c0dc5a767d4eeb10047a4
  printf "$(echo $BEACON | sed 's/../\\x&/g')" > zcash_powersoftau_challenge
  tail -c +106300550401 transcript | head -c 1207959648 >> zcash_powersoftau_challenge
  sha256sum zcash_powersoftau_challenge  # 5e0b8e2d6e421e114f7fb9cf87191c96cffe028d6a2ee23779e9accaa81eb04f
  ```

  Fetching only the last accumulator, with `curl -r 106300550400-107508510047`, gives the same
  file without the 107 GB download, but then nothing ties those bytes to the published transcript
  but the digest above.
- **Filecoin's Perpetual Powers of Tau** (`2^27` powers), `challenge_19`, 77 GB, from
  `https://trusted-setup.filecoin.io/phase1/challenge_19`, with SHA-256
  `7f311127652a83e3499e7d5e6c9a3dd78f6cb4bd27ea9ce8c1af3818a97adc8f` (as published by
  [Avail](https://github.com/availproject/avail-srs)). Only needed for chunks of more than 21
  variables.

The compressed "response" files of these ceremonies, and the `phase1radix2m*` files (Lagrange
basis), are not supported.

A run may use a shorter context window than the parameters were generated for, but not a longer
one, and not a different capacity: `--max-context` must match what was saved.

### 7. Higher-accuracy mode

```bash
cargo run --release --bin bench-llm -- \
  --model gpt2 --hf openai-community/gpt2 --sequence 64 --accuracy
```

`--accuracy` enables outlier smoothing and per-tensor activation tracking, improving cosine similarity / perplexity at the cost of additional proving time. Available for GPT-2 and Gemma 3.

### 8. Profile distributed proving locally

```bash
cargo run --release --bin bench-llm -- \
  --model gpt2 --hf openai-community/gpt2 --sequence 64 \
  --distributed --num_chunks 4
```

`--distributed` simulates the chunked distributed protocol on a single host (useful for measuring memory split across N workers without provisioning a cluster). Output goes to `bench_distributed.csv`.

### 9. Read the output CSV

`bench-llm` produces two CSV files in the current directory:

| File | Source | Contents |
|------|--------|----------|
| `bench-llm.csv` | `timed_core` | One row per timed function call across the run — useful for per-method profiling |
| `bench.csv` (or `bench_distributed.csv` with `--distributed`) | `measure` | One row per benchmark trial with aggregated metrics |

Columns in the per-run CSV (`bench.csv`):

| Column | Meaning |
|--------|---------|
| `model_name` | `gpt2` / `gemma3` / `llama2` |
| `num_threads` | Rayon thread count for this run |
| `quantization_time` | One-off cost of converting the model to integer arithmetic (ms) |
| `context_generation_time` | One-off cost of generating PK/VK (ms; `0` when `--load_params` is used) |
| `max_context` | Maximum context window for this trial (tokens) |
| `min_user_len` | Prompt length (tokens) |
| `inference_time` | Quantized inference wall-time (ms) |
| `prove_full` | Total proving wall-time (ms) |
| `proof_size` | Serialized proof size (bytes) |
| `prove_full_memory_peak` | Peak RSS during proving (MiB) |
| `token/sec` | Derived as `max_context / prove_full` |

### 10. Try Gemma 3 / Llama 2

```bash
# Gemma 3
cargo run --release --bin bench-llm -- \
  --model gemma3 --hf google/gemma-3-1b-it --sequence 128

# Llama 2
cargo run --release --bin bench-llm -- \
  --model llama2 --hf meta-llama/Llama-2-7b-hf --sequence 128
```

Hugging Face access requires `huggingface-cli login` for gated models (e.g. Llama 2).

### 11. Run the standalone code example

For a self-contained reference run with prompt `"The sky is"`:

```bash
cargo run --release --example chunk_llm
```

Run `bench-llm --help` for the full list of flags and options.

## Expected Performance

Reference numbers on a 24-core / 504 GB CPU machine (AMD EPYC 9254, 2.9 GHz), HyperKZG PCS, default quantization:

| Model   | Sequence | Prove time | Verify | Proof size | Throughput (tokens/s) | Throughput (tokens/min) |
|---------|---------:|-----------:|-------:|-----------:|----------------------:|------------------------:|
| GPT-2   |       64 |    2.35 min |  1.25 s |   7.95 MiB |                  0.45 |                      27 |
| GPT-2   |      128 |    3.02 min |  1.14 s |   8.82 MiB |                  0.71 |                      42 |
| GPT-2   |      256 |    4.60 min |  1.24 s |   9.77 MiB |                  0.93 |                      56 |
| GPT-2   |      512 |    7.64 min |  1.33 s |  10.71 MiB |                  1.12 |                      67 |
| Gemma 3 |       64 |    8.49 min |  3.69 s |  16.34 MiB |                  0.13 |                       8 |
| Gemma 3 |      128 |   10.27 min |  3.88 s |  18.02 MiB |                  0.21 |                      12 |
| Gemma 3 |      256 |   12.65 min |  4.09 s |  19.76 MiB |                  0.34 |                      20 |
| Gemma 3 |      512 |   18.95 min |  4.32 s |  21.73 MiB |                  0.45 |                      27 |

The CSV output column is `token/sec`; the per-minute number is provided here for convenience.

Llama 2 benchmarks land in the same regime as Gemma 3; rerun locally for current numbers. GPU builds (`--features cuda`) accelerate both inference and PCS opening; the relative speedup depends on hardware.

For full benchmark methodology and a comparison against published prior work, see the main [README](../README.md) and the DeepProve paper.

## CNN/MLP Inference

```bash
python bench.py --model-type cnn
python bench.py --configs 5,100:7,50 --repeats 5
```

Results are written to `zkml_*.csv` with columns: setup time, inference time, proving time, verification time, accuracy, proof size (KB).

## Repository Layout

```
zkml/
├── src/
│   ├── lib.rs               # Public API
│   ├── bin/bench/
│   │   ├── llm.rs           # bench-llm binary (LLM benchmarking)
│   │   └── cnn.rs           # bench binary (CNN/MLP benchmarking)
│   ├── layers/              # Layer implementations (CNN + transformer)
│   ├── model/               # Model runners and LLM driver
│   ├── parser/              # ONNX, GGUF, SafeTensors parsers
│   ├── tensor/              # Tensor operations
│   ├── graph/               # Computational graph representation
│   ├── iop/                 # Interactive oracle proofs and chunking
│   ├── lookup/              # Lookup table implementations
│   ├── quantization/        # Quantization strategies
│   └── commit/              # Commitment schemes
├── examples/
│   ├── chunk_llm.rs         # LLM inference + chunked proving (GPT-2)
│   └── chunk_cifar.rs       # CNN inference proving (CIFAR)
├── docs/                    # mdBook technical documentation
├── assets/scripts/          # Python scripts for model generation
└── bench.py                 # Python benchmark harness (MLP/CNN)
```

## Status & Roadmap

**Models & layers:**

- [x] LLM inference proving (GPT-2, Gemma 3, Llama 2)
- [x] Full transformer layer coverage (embeddings, attention, LayerNorm, RMSNorm, softmax, argmax)
- [x] MLP, CNN (Dense, Conv2D, ReLU/GELU, MaxPool)
- [x] Chunked / distributed proving
- [x] Unpadded inference
- [ ] Additional model families
- [ ] More layer types (BatchNorm, Dropout, etc.)

**Accuracy.** DeepProve preserves model behaviour to a high degree even after full integer quantization. Out of the box every layer uses a single scaling factor, which is fast and works well for most architectures. For GPT-2 and Gemma 3 you can opt into a higher-fidelity mode with `--accuracy`: this enables outlier smoothing and per-tensor activation tracking, pushing cosine similarity above 99.6% versus the floating-point baseline at 12-bit quantization (GPT-2) — well worth a try if you care about output quality. We are working on extending outlier smoothing to Llama 2 and adding row-wise per-layer quantization to squeeze out more accuracy on long-context models.

**Performance:**

- [x] HyperKZG PCS (CPU + GPU)
- [x] GPU acceleration via `--features cuda` (Linux + NVIDIA) or `--features wgpu` (cross-platform inference)
- [ ] GPU proving cluster
- [ ] Smaller, more frequent lookup tables
- [ ] Improved parallelism for logup, GKR, sumchecks

## Troubleshooting

- **Out of memory** — large LLMs at long context windows require substantial RAM. Reduce `--sequence` / `--max-context` or use a host with more memory.
- **Hugging Face downloads fail** — gated models (e.g. Llama 2) require `huggingface-cli login` first; otherwise check network access.
- **GGUF format mismatch** — ensure the GGUF file matches the expected model architecture (`--model gpt2` ↔ a GPT-2 GGUF).
- **CUDA build fails** — verify the CUDA toolkit (≥ 12.x) and NVIDIA driver are installed; the `cuda` feature is Linux-only.
- **macOS thread limiting** — CPU affinity is not supported on macOS; the binary proceeds without restrictions and prints a warning.

## License

This project is licensed under the [LICENSE](LICENSE) file.

## Acknowledgements

This project is built on top of the work from [scroll-tech/ceno](https://github.com/scroll-tech/ceno) — it re-uses the sumcheck and GKR implementation from that codebase.
