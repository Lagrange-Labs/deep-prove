use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::io::Write;
use zkml::{
    IO, Proof as ZkmlProof,
    curve::{CurveKind, ProvingCurve},
    model::llm::{LLMProof, LLMVerifierContext},
    params::SetupId,
    parser::llm::Token,
};

/// Magic leading a one-shot proof file, last byte being a format version.
///
/// The payload is bincode, which is not self-describing, so a file written by another version
/// would otherwise be decoded into nonsense rather than refused. The curve the proof is over
/// follows the magic, as one [`CurveKind`] byte, so a reader knows which types to decode into.
const MAGIC: &[u8; 8] = b"DPLLMPF3";

/// Informational payload persisted with the proof; `llm_response` is for logging only.
#[derive(Serialize, Deserialize)]
#[serde(bound = "")]
pub struct LlmOneShotOutput<C: ProvingCurve> {
    pub model_name: String,
    pub prompt: String,
    pub tokens: Vec<Token>,
    pub llm_response: Option<String>,
    pub proof: LLMProof<C::F, C::Pcs>,
    /// What this particular run did, which a verifying key generated before the run cannot know:
    /// the context window it used, and whether generation ran past EOS. The verifier needs both
    /// to know how much of the output to check.
    ///
    /// These come from the prover. A verifier that cares states its own with
    /// `deep-prove-cli verify --max-context / --ignore-eos`, which rejects a proof claiming
    /// otherwise.
    pub max_context: usize,
    pub ignore_eos: bool,
    /// The setup the proof was produced under, so a separately distributed verifying key that
    /// does not belong to it is rejected by name rather than by a failed sumcheck.
    pub setup: SetupId,
    /// The verifying key, for a proof that carries its own. `None` when the key is distributed
    /// separately, which is what proving with `--params` produces.
    pub verifier: Option<LLMVerifierContext<C::F, C::Pcs>>,
}

/// Check the magic of a one-shot proof file and return the curve it is over, and its payload.
fn split_header(bytes: &[u8]) -> Result<(CurveKind, &[u8])> {
    ensure!(
        bytes.len() > MAGIC.len(),
        "too short to be a one-shot proof file"
    );
    if &bytes[..MAGIC.len()] != MAGIC {
        bail!(
            "not a one-shot proof file written by this version (expected magic {}); \
             regenerate it with the current deep-prove-worker",
            std::str::from_utf8(MAGIC).unwrap_or("<binary>")
        );
    }
    CurveKind::split_tag(&bytes[MAGIC.len()..])
}

/// The curve a one-shot proof file is over, read without decoding the proof.
pub fn proof_curve(bytes: &[u8]) -> Result<CurveKind> {
    Ok(split_header(bytes)?.0)
}

impl<C: ProvingCurve> LlmOneShotOutput<C> {
    /// Write this proof file: magic, curve, then the proof.
    pub fn encode_into(&self, out: &mut impl Write) -> Result<()> {
        out.write_all(MAGIC).context("writing proof magic")?;
        out.write_all(&[C::KIND.to_byte()])
            .context("writing proof curve")?;
        bincode::serde::encode_into_std_write(self, out, bincode::config::standard())
            .context("encoding proof")?;
        Ok(())
    }

    /// Read a proof file written by [`Self::encode_into`], refusing one over another curve.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let (curve, payload) = split_header(bytes)?;
        curve.ensure_is(C::KIND, "this proof")?;
        let (output, _) = bincode::serde::decode_from_slice(payload, bincode::config::standard())
            .context("decoding proof")?;
        Ok(output)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(bound = "")]
pub struct LlmProvable<C: ProvingCurve> {
    pub proof: ZkmlProof<C::F, C::Pcs>,
    pub io: IO<C::F>,
    pub ctx: LLMVerifierContext<C::F, C::Pcs>,
    pub user_tokens: Vec<Token>,
}

impl<C: ProvingCurve> LlmProvable<C> {
    pub fn verify(self) -> anyhow::Result<()> {
        self.ctx.verify(self.proof, self.user_tokens, self.io)
    }
}
