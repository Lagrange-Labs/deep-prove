//! Verifying a proof file, shared by `deep-prove-cli` and `deep-prove-worker`.
//!
//! Both need the same thing — read a proof off disk, work out what produced it, check it — so the
//! formats, the flags and the checks live here rather than in each binary.

use std::{
    fmt::Debug,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, prelude::BASE64_STANDARD};
use tracing::{info, warn};
use zkml::{
    curve::{CurveKind, ProvingCurve},
    model::llm::{LLMVerifierContext, WithMaxContext},
    srs::SrsKind,
};

use crate::middleware::{
    llm::{LlmOneShotOutput, proof_curve},
    v1::{LlmOutput, Output},
};

/// How to verify: which key to trust, and which run parameters to require of the proof.
///
/// Derives [`clap::Args`] so both binaries expose the same flags, documented once.
#[derive(Debug, Default, clap::Args)]
pub struct VerifyOptions {
    /// The verifying key to check the proof against, as written by
    /// `deep-prove-worker setup`. Required for proofs that do not carry one, and takes
    /// precedence over an embedded key when both are present.
    #[arg(long)]
    pub vk: Option<PathBuf>,

    /// The context window to verify for, rejecting a proof that claims a different one.
    /// Defaults to what the proof says, which the prover chose.
    #[arg(long)]
    pub max_context: Option<usize>,

    /// Whether the run being verified was allowed to generate past EOS, rejecting a proof
    /// that claims otherwise. Defaults to what the proof says, which the prover chose.
    #[arg(long)]
    pub ignore_eos: Option<bool>,
}

/// The on-disk encodings a proof file may use, told apart by extension.
#[derive(Copy, Clone, Debug, clap::ValueEnum)]
pub enum ProofFormat {
    /// A one-shot proof, as written by `deep-prove-worker one-shot`.
    Bincode,
    /// A proof fetched from a gateway.
    Postcard,
}

impl ProofFormat {
    /// Work out a proof file's format from its extension.
    pub fn of(path: &Path) -> Result<Self> {
        match path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("postcard" | "pc") => Ok(ProofFormat::Postcard),
            Some("bin") => Ok(ProofFormat::Bincode),
            Some(other) => bail!(
                "unknown proof file extension '.{other}'. Supported extensions: .postcard, .pc, \
                 .bin"
            ),
            None => {
                bail!("proof file has no extension. Supported extensions: .postcard, .pc, .bin")
            }
        }
    }
}

/// Verify the proof in `path`.
pub fn proof_file(path: &Path, options: &VerifyOptions) -> Result<()> {
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read proof file `{}`", path.display()))?;

    let result = match ProofFormat::of(path)? {
        ProofFormat::Postcard => {
            let bytes = BASE64_STANDARD
                .decode(&bytes)
                .context("decoding base64-encoded proof")?;
            // A gateway proof does not record its curve, but decodes under one curve only: its
            // commitments are curve points, whose encodings differ in size between the curves.
            let mut verified = None;
            for curve in [CurveKind::Bn254, CurveKind::Bls12_381] {
                verified = zkml::with_curve!(curve, C => postcard_proof::<C>(&bytes));
                if verified.is_some() {
                    break;
                }
            }
            verified
                .context("failed to deserialize proof as either ONNX or LLM format, on any curve")?
        }
        ProofFormat::Bincode => {
            let curve =
                proof_curve(&bytes).with_context(|| format!("reading `{}`", path.display()))?;
            info!("the proof is over {curve}");
            zkml::with_curve!(curve, C => {
                let llm = LlmOneShotOutput::<C>::decode(&bytes)
                    .with_context(|| format!("reading `{}`", path.display()))?;

                info!(
                    "verifying LLM proof for model {} with prompt {:?}",
                    llm.model_name, llm.prompt
                );

                llm_proof(llm, options)
            })
        }
    };

    if result.is_ok() {
        info!("Proof verified successfully");
    }
    result
}

/// Verify a gateway proof if it decodes as one over the curve `C`; `None` if it does not.
fn postcard_proof<C: ProvingCurve>(bytes: &[u8]) -> Option<Result<()>> {
    if let Ok(output) = postcard::from_bytes::<Output<C>>(bytes) {
        info!("verifying ONNX proof (postcard) over {}", C::KIND);
        Some(output.proof.verify())
    } else if let Ok(outputs) = postcard::from_bytes::<Vec<LlmOutput<C>>>(bytes) {
        info!(
            "verifying LLM proof (postcard) over {} with {} outputs",
            C::KIND,
            outputs.len()
        );
        Some(outputs.into_iter().try_fold((), |_, o| o.proof.verify()))
    } else {
        None
    }
}

/// Verify an LLM one-shot proof against either the key it carries or one named by the options.
fn llm_proof<C: ProvingCurve>(llm: LlmOneShotOutput<C>, options: &VerifyOptions) -> Result<()> {
    let LlmOneShotOutput {
        proof,
        tokens,
        setup,
        verifier,
        max_context: claimed_context,
        ignore_eos: claimed_eos,
        ..
    } = llm;

    let mut verifier: LLMVerifierContext<C::F, C::Pcs> = match (&options.vk, verifier) {
        (Some(path), embedded) => {
            if embedded.is_some() {
                warn!(
                    "the proof carries its own verifying key; using {} instead",
                    path.display()
                );
            }
            let loaded: LLMVerifierContext<C::F, C::Pcs> =
                zkml::params::load_verifier_context(path, C::KIND)
                    .with_context(|| format!("loading `{}`", path.display()))?;
            // The proof records the setup it was produced under, so a key belonging to another
            // one is named as such here rather than surfacing as a failed sumcheck.
            ensure!(
                loaded.setup() == &setup,
                "`{}` does not belong to the setup this proof was produced under\n  \
                 key:   {:?}\n  proof: {:?}",
                path.display(),
                loaded.setup(),
                setup
            );
            info!("verifying against `{}`", path.display());
            loaded
        }
        (None, Some(embedded)) => {
            info!("verifying against the key carried by the proof, which the prover generated");
            embedded
        }
        (None, None) => bail!(
            "this proof does not carry a verifying key; supply the one it was produced under \
             with --vk"
        ),
    };

    match &verifier.setup().srs {
        Some(SrsKind::Pinned) => warn!(
            "this verifying key was generated from a pinned KZG trapdoor: whoever holds it can \
             forge proofs, so a successful verification proves nothing"
        ),
        Some(srs) => info!("SRS: {srs}"),
        None => {}
    }

    // What the run did, which the key cannot know. Prover-supplied unless stated in the options.
    let window = agreed("a context window of", claimed_context, options.max_context)?;
    let ignore_eos = agreed("EOS handling", claimed_eos, options.ignore_eos)?;
    verifier.setup().check_window(window)?;
    verifier.ignore_eos = ignore_eos;

    verifier
        .with_max_context(window)
        .verify(proof.proof, tokens, proof.io)
}

/// Take the value the verifier stated, rejecting a proof that claims a different one; or take the
/// proof's claim when nothing was stated.
fn agreed<T: PartialEq + Debug>(what: &str, claimed: T, required: Option<T>) -> Result<T> {
    match required {
        Some(required) => {
            ensure!(
                claimed == required,
                "proof claims {what} {claimed:?}, but {required:?} was required"
            );
            Ok(required)
        }
        None => Ok(claimed),
    }
}
