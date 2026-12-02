use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::io::Write;
use zkml::{
    IO, Proof as ZkmlProof,
    model::llm::{LLMProof, LLMVerifierContext},
    params::SetupId,
    parser::llm::Token,
};

pub type F = super::v1::F;
pub type Pcs = super::v1::Pcs;

/// Magic leading a one-shot proof file, last byte being a format version.
///
/// The payload is bincode, which is not self-describing, so a file written by another version
/// would otherwise be decoded into nonsense rather than refused.
const MAGIC: &[u8; 8] = b"DPLLMPF1";

/// Informational payload persisted with the proof; `llm_response` is for logging only.
#[derive(Serialize, Deserialize)]
pub struct LlmOneShotOutput {
    pub model_name: String,
    pub prompt: String,
    pub tokens: Vec<Token>,
    pub llm_response: Option<String>,
    pub proof: LLMProof<F, Pcs>,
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
    pub verifier: Option<LLMVerifierContext<F, Pcs>>,
}

impl LlmOneShotOutput {
    /// Write this proof file, magic first.
    pub fn encode_into(&self, out: &mut impl Write) -> Result<()> {
        out.write_all(MAGIC).context("writing proof magic")?;
        bincode::serde::encode_into_std_write(self, out, bincode::config::standard())
            .context("encoding proof")?;
        Ok(())
    }

    /// Read a proof file written by [`Self::encode_into`].
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() >= MAGIC.len(),
            "too short to be a one-shot proof file"
        );
        if &bytes[..MAGIC.len()] != MAGIC {
            bail!(
                "not a one-shot proof file written by this version (expected magic {}); \
                 regenerate it with the current deep-prove-worker",
                std::str::from_utf8(MAGIC).unwrap_or("<binary>")
            );
        }
        let (output, _) =
            bincode::serde::decode_from_slice(&bytes[MAGIC.len()..], bincode::config::standard())
                .context("decoding proof")?;
        Ok(output)
    }
}

#[derive(Serialize, Deserialize)]
pub struct LlmProvable {
    pub proof: ZkmlProof<F, Pcs>,
    pub io: IO<F>,
    pub ctx: LLMVerifierContext<F, Pcs>,
    pub user_tokens: Vec<Token>,
}

impl LlmProvable {
    pub fn verify(self) -> anyhow::Result<()> {
        self.ctx.verify(self.proof, self.user_tokens, self.io)
    }
}
