//! Calibration of the quantization of LLMs.
//!
//! Quantization fixes every layer's scaling from the ranges its values take while the float model
//! runs over calibration inputs. Those inputs have to look like the inputs the quantized model
//! will see: real text, started the way the model's tokenizer starts any prompt. Calibrating on
//! uniformly random tokens, or without the start-of-sequence token some models (e.g. Gemma 3)
//! prepend to every prompt, leaves the ranges of their largest activations under-estimated: on
//! Gemma 3, 12% of some layers' outputs then saturated on real prompts.
//!
//! Calibration therefore samples passages from a small corpus embedded in the binary (public-domain
//! literature in English, French, German, Spanish and Russian, and public-domain code; see
//! `calibration/corpus/SOURCES.md`) and tokenizes each with the model's own tokenizer, which adds
//! whatever start tokens the model expects (BOS for Gemma 3 and Llama, nothing for GPT-2). Which
//! passages are used is drawn from a seed, so a calibration — and the quantized model — is a
//! deterministic function of the model, the context window and the seed.

use crate::parser::llm::{LLMTokenizer, Token};
use anyhow::{Result, ensure};
use ark_std::rand::{Rng, SeedableRng, rngs::StdRng};
use tracing::info;

/// The fewest tokens calibration observes. A short context window alone leaves the ranges of later
/// layers under-covered (on GPT-2 with an 11-token window, one sequence let 2.3% of the last blocks'
/// attention outputs saturate; 24 sequences, i.e. 256 tokens, cut that under 0.1%), so short
/// windows calibrate over several sequences; windows of this size or more use a single one.
pub const MIN_CALIBRATION_TOKENS: usize = 256;

/// A document of the calibration corpus.
struct Document {
    name: &'static str,
    text: &'static str,
}

macro_rules! corpus {
    ($($name:literal),* $(,)?) => {
        &[$(Document {
            name: $name,
            text: include_str!(concat!("calibration/corpus/", $name, ".txt")),
        }),*]
    };
}

/// The calibration corpus, see `calibration/corpus/SOURCES.md`. Changing it changes every quantized
/// model; parameters generated before are then rejected by the version check of their setup id.
const CORPUS: &[Document] = corpus![
    "en-austen-pride-and-prejudice",
    "en-carroll-alice",
    "en-doyle-sherlock-holmes",
    "fr-verne-tour-du-monde",
    "fr-hugo-dernier-jour",
    "de-kafka-verwandlung",
    "de-goethe-faust",
    "es-cervantes-quijote",
    "es-galdos-trafalgar",
    "ru-apostol-moskoviya",
    "ru-rachinskii-zadachi",
    "ru-pushkin-krasavitse",
    "code-sqlite-random-c",
    "code-sqlite-util-c",
    "code-sqlite-printf-c",
    "code-sqlite-select1-test",
    "code-sqlite-where-test",
];

/// The calibration of an LLM's quantization, drawn from `seed`.
///
/// The seed is either chosen by the user, to re-derive a given quantized model, or drawn at random
/// by the caller (see [`crate::params::quantization_seed_or_random`]) and recorded in the
/// parameters, so that it can be re-derived all the same.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Calibration {
    seed: u64,
}

impl Calibration {
    pub fn new(seed: u64) -> Self {
        Self { seed }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// The calibration sequences for a context window of `window` tokens: as many sequences of
    /// exactly `window` tokens as it takes to observe [`MIN_CALIBRATION_TOKENS`] tokens.
    ///
    /// Each sequence is a passage of the corpus, starting at the beginning of a line of a document
    /// drawn from the seed (running on into the following documents if needed), tokenized with
    /// `tokenizer` — so it starts with the model's start tokens, as a prompt does — and cut to
    /// `window` tokens.
    pub fn sequences(
        &self,
        tokenizer: &impl LLMTokenizer,
        vocab_size: usize,
        window: usize,
    ) -> Result<Vec<Vec<Token>>> {
        ensure!(window > 0, "Cannot calibrate for an empty context window");
        let count = MIN_CALIBRATION_TOKENS.div_ceil(window).max(1);
        info!(
            "Calibrating over {count} corpus passage(s) of {window} tokens (seed {})",
            self.seed
        );
        let mut rng = StdRng::seed_from_u64(self.seed);
        (0..count)
            .map(|_| {
                let document = rng.gen_range(0..CORPUS.len());
                let starts = line_starts(CORPUS[document].text);
                let start = starts[rng.gen_range(0..starts.len())];
                let tokens = passage(tokenizer, document, start, window)?;
                ensure!(
                    tokens.iter().all(|t| (i64::from(t) as usize) < vocab_size),
                    "The tokenizer produced a token outside the model's vocabulary of {vocab_size} \
                     while calibrating on `{}`",
                    CORPUS[document].name
                );
                Ok(tokens)
            })
            .collect()
    }
}

/// The byte offsets of the non-empty lines of `text`: paragraphs in prose (which is unwrapped),
/// lines in verse and code.
fn line_starts(text: &str) -> Vec<usize> {
    std::iter::once(0)
        .chain(text.match_indices('\n').map(|(i, _)| i + 1))
        .filter(|&i| i < text.len() && !text[i..].starts_with('\n'))
        .collect()
}

/// `window` tokens of the corpus text starting at byte `start` of `document`, tokenized as a prompt.
fn passage(
    tokenizer: &impl LLMTokenizer,
    document: usize,
    start: usize,
    window: usize,
) -> Result<Vec<Token>> {
    // Tokenize a generous amount of text, growing it until it yields enough tokens: how many
    // characters a token covers varies a lot across languages and tokenizers.
    let mut chars = 4 * window;
    loop {
        let text = corpus_text(document, start, chars);
        let tokens = tokenizer.tokenize(&text);
        if tokens.len() >= window {
            return Ok(tokens[..window].to_vec());
        }
        ensure!(
            chars < 64 * window + 4096,
            "Could not draw {window} calibration tokens from the corpus"
        );
        chars *= 2;
    }
}

/// `chars` characters of the corpus, starting at byte `start` of `document` and running on into the
/// following documents (wrapping around), separated by blank lines.
fn corpus_text(document: usize, start: usize, chars: usize) -> String {
    let mut text = String::with_capacity(chars * 2);
    let mut taken = 0;
    let mut source = &CORPUS[document].text[start..];
    let mut next = document;
    while taken < chars {
        for c in source.chars().take(chars - taken) {
            text.push(c);
            taken += 1;
        }
        if taken < chars {
            next = (next + 1) % CORPUS.len();
            source = CORPUS[next].text;
            text.push_str("\n\n");
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::{
        file_cache,
        gguf::RawGGUF,
        llm::{
            models::{
                gemma3::{Gemma3, safe_tests::GEMMA3_SAFE_MODEL},
                gpt2::GPT2,
            },
            tokenizer::TokenizerLoader,
        },
        safe::RawSafeTensors,
    };

    #[test]
    fn corpus_documents_are_not_empty() {
        for document in CORPUS {
            assert!(
                document.text.len() > 1000,
                "{} looks truncated",
                document.name
            );
            assert!(!line_starts(document.text).is_empty());
        }
    }

    #[test]
    fn passages_run_on_into_the_next_documents() {
        let last = CORPUS.len() - 1;
        let start = CORPUS[last].text.len() - 10;
        let text = corpus_text(last, start, 100);
        assert_eq!(text.chars().count(), 100 + 2);
        assert!(text.contains(&CORPUS[0].text[..20]));
    }

    #[test]
    fn calibration_is_deterministic_in_the_seed() -> Result<()> {
        let raw = RawGGUF::new(file_cache::from_cache("gpt2.Q2_K.gguf")?);
        let tokenizer = GPT2::new().load_tokenizer(&raw)?;
        let vocab = 50257;
        let a = Calibration::new(7).sequences(&tokenizer, vocab, 11)?;
        let b = Calibration::new(7).sequences(&tokenizer, vocab, 11)?;
        let c = Calibration::new(8).sequences(&tokenizer, vocab, 11)?;
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(a.len(), MIN_CALIBRATION_TOKENS.div_ceil(11));
        assert!(a.iter().all(|s| s.len() == 11));
        // A window of the minimum or more calibrates over a single sequence.
        let long = Calibration::new(7).sequences(&tokenizer, vocab, 300)?;
        assert_eq!(long.len(), 1);
        assert_eq!(long[0].len(), 300);
        Ok(())
    }

    /// Every calibration sequence starts the way the tokenizer starts any prompt, whatever that is.
    fn assert_starts_like_a_prompt(tokenizer: &impl LLMTokenizer, vocab_size: usize) -> Result<()> {
        let prefix = tokenizer.tokenize("");
        for sequence in Calibration::new(3).sequences(tokenizer, vocab_size, 32)? {
            assert_eq!(sequence[..prefix.len()], prefix[..]);
            assert!(
                prefix
                    .first()
                    .is_none_or(|start| !sequence[prefix.len()..].contains(start))
            );
        }
        Ok(())
    }

    #[test]
    fn sequences_start_as_the_model_starts_a_prompt() -> Result<()> {
        // Gemma 3's tokenizer (from the model's `tokenizer.json`) starts every prompt with BOS.
        let gemma = RawSafeTensors::from_hugging_face_cached(GEMMA3_SAFE_MODEL)?;
        let tokenizer = Gemma3::new().load_tokenizer(&gemma)?;
        assert_eq!(tokenizer.tokenize("").len(), 1);
        assert_starts_like_a_prompt(&tokenizer, 262144)?;

        // The tokenizer built from Gemma 3's GGUF adds no start token; calibration follows suit.
        let gemma = RawGGUF::new(file_cache::from_cache("gemma-3-270m-it-Q8_0.gguf")?);
        assert_starts_like_a_prompt(&Gemma3::new().load_tokenizer(&gemma)?, 262144)?;

        // GPT-2's tokenizer adds nothing.
        let gpt2 = RawGGUF::new(file_cache::from_cache("gpt2.Q2_K.gguf")?);
        let tokenizer = GPT2::new().load_tokenizer(&gpt2)?;
        assert!(tokenizer.tokenize("").is_empty());
        assert_starts_like_a_prompt(&tokenizer, 50257)
    }
}
