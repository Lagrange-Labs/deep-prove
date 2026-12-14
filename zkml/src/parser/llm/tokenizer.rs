use ahash::AHashMap;
use serde::{Deserialize, Serialize};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use candle_core::quantized::gguf_file::Value;
use tokenizers::{
    AddedToken, SplitDelimiterBehavior,
    decoders::{
        DecoderWrapper, byte_fallback::ByteFallback, byte_level::ByteLevel as ByteLevelDecoder,
        fuse::Fuse, sequence::Sequence as DecoderSequence,
    },
    models::bpe::BPE,
    normalizers::replace::Replace,
    pre_tokenizers::{byte_level::ByteLevel as ByteLevelPreTokenizer, split::Split},
    processors::template::TemplateProcessing,
    tokenizer::Tokenizer as InnerTokenizer,
};

use crate::parser::{gguf::FileTensorLoader, llm::Token as LLMToken};

/// A trait for tokenizers that can be used to tokenize and detokenize text.
pub trait LLMTokenizer:
    Send + Sync + std::fmt::Debug + Clone + Serialize + for<'a> Deserialize<'a>
{
    /// Tokenize a sentence into a vector of tokens
    fn tokenize(&self, sentence: &str) -> Vec<LLMToken>;
    /// Detokenize a vector of tokens back into a string
    fn detokenize(&self, ids: &[LLMToken]) -> String;
}

/// A trait for loading a tokenizer from a given model data.
pub trait TokenizerLoader<DataFormat> {
    // NOTE: for now, no need for generics for the tokenizer, will revisit down the line
    fn load_tokenizer(&self, raw: &DataFormat) -> anyhow::Result<HFTokenizer>;
}

/// Wrapper around the HuggingFace tokenizers library
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HFTokenizer {
    /// The underlying HuggingFace tokenizer
    tokenizer: InnerTokenizer,
}

impl HFTokenizer {
    /// Create a tokenizer directly from a `tokenizer.json` file.
    /// This leverages the full pipeline stored in the JSON (pre-tokenizers, decoders, etc.).
    pub fn from_tokenizer_json_path(path: &Path) -> Result<Self> {
        let tokenizer = InnerTokenizer::from_file(path)
            .map_err(|e| anyhow::anyhow!("failed to load tokenizer.json: {e}"))?;
        Ok(Self { tokenizer })
    }

    /// The id of `token` in the vocabulary, including added tokens.
    pub fn token_id(&self, token: &str) -> Option<usize> {
        self.tokenizer.token_to_id(token).map(|id| id as usize)
    }

    /// Create the tokenizer a GGUF file describes, so that a model loaded from GGUF tokenizes
    /// prompts exactly as when it is loaded from its `tokenizer.json`: same tokens, same special
    /// tokens, same start-of-sequence token.
    ///
    /// Follows Hugging Face's conversion of GGUF and SentencePiece tokenizers
    /// (`transformers.convert_slow_tokenizer`), driven by the file's metadata:
    /// - `tokenizer.ggml.model = "gpt2"`: byte-level BPE with the file's merges;
    /// - `tokenizer.ggml.model = "llama"`: SentencePiece BPE (e.g. Gemma 3), with byte fallback and
    ///   merges derived from the pieces' scores;
    /// - control tokens (token type 3) and user-defined tokens (type 4) are matched whole, control
    ///   tokens being special;
    /// - `tokenizer.ggml.add_bos_token` / `add_eos_token` frame every tokenized text.
    pub fn from_gguf(loader: &FileTensorLoader) -> Result<Self> {
        let model: String = loader
            .metadata("tokenizer.ggml.model")
            .context("tokenizer.ggml.model metadata not found")?;
        let tokens = loader
            .metadata::<Vec<Value>>("tokenizer.ggml.tokens")
            .context("tokens metadata not found")?
            .into_iter()
            .map(|v| {
                v.to_string()
                    .cloned()
                    .context("failed to convert a token to a string")
            })
            .collect::<Result<Vec<_>>>()?;
        let token_types = match loader.metadata::<Vec<Value>>("tokenizer.ggml.token_type") {
            Some(types) => types.iter().map(gguf_integer).collect::<Result<Vec<_>>>()?,
            None => vec![GGUF_TOKEN_NORMAL; tokens.len()],
        };
        ensure!(
            token_types.len() == tokens.len(),
            "{} token types for {} tokens",
            token_types.len(),
            tokens.len()
        );

        let mut tokenizer = match model.as_str() {
            "gpt2" => Self::byte_level_bpe_from_gguf(loader, &tokens)?,
            "llama" => Self::sentencepiece_bpe_from_gguf(loader, &tokens)?,
            other => bail!("unsupported GGUF tokenizer model `{other}`"),
        };

        // Control tokens are special, user-defined ones are not; both are matched whole and
        // left unnormalized.
        let added = |token_type: i64, special: bool| {
            tokens
                .iter()
                .zip(&token_types)
                .filter(|(_, t)| **t == token_type)
                .map(|(token, _)| AddedToken::from(token.clone(), special).normalized(false))
                .collect::<Vec<_>>()
        };
        tokenizer.add_special_tokens(&added(GGUF_TOKEN_CONTROL, true));
        tokenizer.add_tokens(&added(GGUF_TOKEN_USER_DEFINED, false));

        // Frame every text with the start / end tokens the model expects.
        let flag = |key: &str| matches!(loader.raw_metadata(key), Some(Value::Bool(true)));
        let framing_token = |key: &str| -> Result<(String, u32)> {
            let id: u32 = loader
                .metadata(key)
                .with_context(|| format!("{key} metadata not found"))?;
            let token = tokens
                .get(id as usize)
                .with_context(|| format!("{key} {id} is not a token"))?;
            Ok((token.clone(), id))
        };
        let bos = flag("tokenizer.ggml.add_bos_token")
            .then(|| framing_token("tokenizer.ggml.bos_token_id"))
            .transpose()?;
        let eos = flag("tokenizer.ggml.add_eos_token")
            .then(|| framing_token("tokenizer.ggml.eos_token_id"))
            .transpose()?;
        if bos.is_some() || eos.is_some() {
            let template = bos
                .iter()
                .map(|(token, _)| token.clone())
                .chain(std::iter::once("$A".to_string()))
                .chain(eos.iter().map(|(token, _)| token.clone()))
                .collect::<Vec<_>>()
                .join(" ");
            let processor = TemplateProcessing::builder()
                .try_single(template)
                .map_err(|e| anyhow::anyhow!("invalid template: {e}"))?
                .special_tokens(bos.into_iter().chain(eos).collect::<Vec<_>>())
                .build()
                .map_err(|e| anyhow::anyhow!("failed to build the post-processor: {e}"))?;
            tokenizer.with_post_processor(Some(processor));
        }

        Ok(Self { tokenizer })
    }

    /// The byte-level BPE of a `gpt2` GGUF tokenizer, as GPT-2's `tokenizer.json` defines it.
    fn byte_level_bpe_from_gguf(
        loader: &FileTensorLoader,
        tokens: &[String],
    ) -> Result<InnerTokenizer> {
        let merges = loader
            .metadata::<Vec<Value>>("tokenizer.ggml.merges")
            .context("merges metadata not found")?
            .into_iter()
            .map(|v| {
                v.to_string()
                    .cloned()
                    .context("failed to convert a merge to a string")
            })
            .collect::<Result<Vec<_>>>()?;
        let vocab: AHashMap<String, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as u32))
            .collect();
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, parse_merges(&merges))
            .build()
            .map_err(|e| anyhow::anyhow!("failed to create the BPE model: {e}"))?;
        let mut tokenizer = InnerTokenizer::new(bpe);
        // GPT-2 does not prefix the text with a space, unless the file says so.
        let add_prefix_space = matches!(
            loader.raw_metadata("tokenizer.ggml.add_space_prefix"),
            Some(Value::Bool(true))
        );
        tokenizer.with_pre_tokenizer(Some(ByteLevelPreTokenizer::new(
            add_prefix_space,
            true,
            true,
        )));
        tokenizer.with_decoder(Some(ByteLevelDecoder::default()));
        Ok(tokenizer)
    }

    /// The SentencePiece BPE of a `llama` GGUF tokenizer (e.g. Gemma 3), as Hugging Face converts
    /// a SentencePiece BPE model: byte fallback, spaces normalized to `▁`, and merges derived from
    /// the pieces' scores.
    fn sentencepiece_bpe_from_gguf(
        loader: &FileTensorLoader,
        tokens: &[String],
    ) -> Result<InnerTokenizer> {
        let mut scores = loader
            .metadata::<Vec<Value>>("tokenizer.ggml.scores")
            .context("scores metadata not found")?
            .into_iter()
            .map(|v| Ok(v.to_f32()? as f64))
            .collect::<Result<Vec<_>>>()?;
        ensure!(scores.len() == tokens.len(), "one score per token expected");
        let unk_id = loader
            .metadata::<usize>("tokenizer.ggml.unknown_token_id")
            .context("unknown_token_id not found")?;

        // As the converter does: the first three pieces (padding, end and start of sequence) score
        // 0, and a vocabulary lacking a tab piece gets one in place of its `<0x09>` byte piece.
        let mut pieces = tokens.to_vec();
        scores.iter_mut().take(3).for_each(|s| *s = 0.0);
        let mut known: AHashMap<String, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as u32))
            .collect();
        if !known.contains_key("\t")
            && let Some(&tab_byte) = known.get("<0x09>")
        {
            pieces[tab_byte as usize] = "\t".to_string();
            scores[tab_byte as usize] = 0.0;
            known.insert("\t".to_string(), tab_byte);
        }

        let merges = sentencepiece_merges(&pieces, &scores, &known);
        let vocab: AHashMap<String, u32> = pieces
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as u32))
            .collect();
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .unk_token(tokens[unk_id].clone())
            .fuse_unk(true)
            .byte_fallback(true)
            .build()
            .map_err(|e| anyhow::anyhow!("failed to create the BPE model: {e}"))?;
        let mut tokenizer = InnerTokenizer::new(bpe);
        tokenizer.with_normalizer(Some(
            Replace::new(" ", "▁").map_err(|e| anyhow::anyhow!("normalizer: {e}"))?,
        ));
        tokenizer.with_pre_tokenizer(Some(
            Split::new(" ", SplitDelimiterBehavior::MergedWithPrevious, false)
                .map_err(|e| anyhow::anyhow!("pre-tokenizer: {e}"))?,
        ));
        tokenizer.with_decoder(Some(DecoderSequence::new(vec![
            DecoderWrapper::Replace(
                Replace::new("▁", " ").map_err(|e| anyhow::anyhow!("decoder: {e}"))?,
            ),
            DecoderWrapper::ByteFallback(ByteFallback::new()),
            DecoderWrapper::Fuse(Fuse::new()),
        ])));
        Ok(tokenizer)
    }
}

impl LLMTokenizer for HFTokenizer {
    /// Tokenize a sentence into a vector of tokens
    fn tokenize(&self, sentence: &str) -> Vec<LLMToken> {
        let encoding = self
            .tokenizer
            .encode(sentence.to_string(), true)
            .expect("Failed to tokenize");

        encoding
            .get_ids()
            .iter()
            .map(|&id| LLMToken::from(id as usize))
            .collect()
    }

    /// Detokenize a vector of tokens back into a string
    fn detokenize(&self, ids: &[LLMToken]) -> String {
        let token_ids: Vec<u32> = ids.iter().map(|t| t.0 as u32).collect();
        let decoded = self
            .tokenizer
            .decode(&token_ids, true)
            .expect("Failed to detokenize");

        // GPT2 ByteLevel encoding adds a leading space, remove it if present
        decoded.strip_prefix(' ').unwrap_or(&decoded).to_string()
    }
}

/// GGUF token types (llama.cpp's `llama_token_type`).
const GGUF_TOKEN_NORMAL: i64 = 1;
const GGUF_TOKEN_CONTROL: i64 = 3;
const GGUF_TOKEN_USER_DEFINED: i64 = 4;

/// An integer GGUF metadata value, whatever its width.
fn gguf_integer(value: &Value) -> Result<i64> {
    Ok(match value {
        Value::U8(v) => *v as i64,
        Value::I8(v) => *v as i64,
        Value::U16(v) => *v as i64,
        Value::I16(v) => *v as i64,
        Value::U32(v) => *v as i64,
        Value::I32(v) => *v as i64,
        Value::U64(v) => *v as i64,
        Value::I64(v) => *v,
        other => bail!("expected an integer GGUF value, found {other:?}"),
    })
}

/// The merges of a SentencePiece BPE vocabulary, derived from its pieces' scores as Hugging Face's
/// `generate_merges` does: every way of splitting a piece into two pieces of the vocabulary is a
/// merge, ranked by the score of the merged piece (then by the lengths of its halves), ties
/// keeping the order of the pieces and, within a piece, of the halves' ids.
fn sentencepiece_merges(
    pieces: &[String],
    scores: &[f64],
    known: &AHashMap<String, u32>,
) -> Vec<(String, String)> {
    struct Merge<'a> {
        left: &'a str,
        right: &'a str,
        score: f64,
        left_chars: usize,
        right_chars: usize,
    }
    let mut merges = Vec::new();
    for (piece, &score) in pieces.iter().zip(scores) {
        let mut local = piece
            .char_indices()
            .skip(1)
            .map(|(split, _)| (&piece[..split], &piece[split..]))
            .filter_map(|(left, right)| Some((known.get(left)?, known.get(right)?, left, right)))
            .collect::<Vec<_>>();
        local.sort_by_key(|(left_id, right_id, _, _)| (**left_id, **right_id));
        merges.extend(local.into_iter().map(|(_, _, left, right)| Merge {
            left,
            right,
            score,
            left_chars: left.chars().count(),
            right_chars: right.chars().count(),
        }));
    }
    // Stable, descending.
    merges.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then(b.left_chars.cmp(&a.left_chars))
            .then(b.right_chars.cmp(&a.right_chars))
    });
    merges
        .into_iter()
        .map(|m| (m.left.to_string(), m.right.to_string()))
        .collect()
}

fn parse_merges(merges: &[String]) -> Vec<(String, String)> {
    merges
        .iter()
        .filter_map(|line| {
            let mut parts = line.split_whitespace();
            let first = parts.next()?;
            let second = parts.next()?;
            Some((first.to_string(), second.to_string()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use crate::parser::{
        ModelNameProvider, file_cache,
        gguf::RawGGUF,
        llm::models::{
            gemma3::{Gemma3, is_gemma3_model, tests::GEMMA3_Q8},
            gpt2::{GPT2, GPT2_Q8_0, is_gpt2_model},
        },
    };
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn test_tokenizer_from_gguf_path() -> anyhow::Result<()> {
        let paths = vec![GPT2_Q8_0, GEMMA3_Q8];
        for opath in paths {
            let path = file_cache::from_cache(opath)?;
            let mygguf = RawGGUF::new(path);
            let model_names = mygguf.model_metadata()?;
            let tokenizer = if is_gemma3_model(&model_names) {
                Gemma3::new().load_tokenizer(&mygguf)?
            } else if is_gpt2_model(&model_names) {
                GPT2::new().load_tokenizer(&mygguf)?
            } else {
                bail!("Unknown model: {}", opath);
            };
            let s = "do or don't. there is no try.";
            let tokens = tokenizer.tokenize(s);
            let s2 = tokenizer.detokenize(&tokens);
            assert_eq!(s, s2, "failing token for model {}", opath);
        }
        Ok(())
    }

    /// Texts on which a model's tokenizers must agree, whatever format the model is loaded from:
    /// plain prompts, whitespace and Unicode edge cases, the special tokens prompts may contain,
    /// and passages of the calibration corpus in every language it covers, and code.
    fn tokenizer_agreement_texts() -> Vec<String> {
        let mut texts: Vec<String> = [
            "The snow is",
            "do or don't. there is no try.",
            " leading space",
            "  two leading spaces",
            "trailing space ",
            "line one\nline two\n\nparagraph two",
            "tabs\tand  double  spaces",
            "numbers 12345.678 and 3.14159",
            "café naïve 🙂 日本語",
            "<start_of_turn>user\nWhy is the sky blue?<end_of_turn>\n<start_of_turn>model\n",
            "Hello<|endoftext|>World",
            "",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        for passage in [
            include_str!("../../quantization/calibration/corpus/en-carroll-alice.txt"),
            include_str!("../../quantization/calibration/corpus/fr-verne-tour-du-monde.txt"),
            include_str!("../../quantization/calibration/corpus/de-kafka-verwandlung.txt"),
            include_str!("../../quantization/calibration/corpus/es-galdos-trafalgar.txt"),
            include_str!("../../quantization/calibration/corpus/ru-apostol-moskoviya.txt"),
            include_str!("../../quantization/calibration/corpus/code-sqlite-printf-c.txt"),
        ] {
            let end = passage
                .char_indices()
                .nth(1500)
                .map_or(passage.len(), |(i, _)| i);
            texts.push(passage[..end].to_string());
        }
        texts
    }

    /// A model loaded from GGUF and from safetensors must treat prompts identically: the same
    /// token ids, including any start token, for every text.
    fn assert_tokenizers_agree(name: &str, gguf: &HFTokenizer, json: &HFTokenizer) {
        let mut mismatches = vec![];
        for text in tokenizer_agreement_texts() {
            let (a, b) = (gguf.tokenize(&text), json.tokenize(&text));
            // Generated tokens must read back the same too.
            let (da, db) = (gguf.detokenize(&b), json.detokenize(&b));
            if da != db {
                mismatches.push(format!(
                    "{:?}: decoded differently: {:?} vs {:?}",
                    text.chars().take(40).collect::<String>(),
                    da.chars().take(60).collect::<String>(),
                    db.chars().take(60).collect::<String>(),
                ));
            }
            if a != b {
                let first = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
                mismatches.push(format!(
                    "{:?}: lengths {} vs {}, first difference at token {first}: {:?} vs {:?}",
                    text.chars().take(40).collect::<String>(),
                    a.len(),
                    b.len(),
                    a.get(first..(first + 4).min(a.len())),
                    b.get(first..(first + 4).min(b.len())),
                ));
            }
        }
        assert!(
            mismatches.is_empty(),
            "{name}: GGUF and tokenizer.json tokenizers disagree on {} texts:\n{}",
            mismatches.len(),
            mismatches.join("\n")
        );
    }

    #[test]
    fn gguf_and_tokenizer_json_agree() -> anyhow::Result<()> {
        use crate::parser::{
            llm::models::gemma3::safe_tests::GEMMA3_SAFE_MODEL, safe::RawSafeTensors,
        };
        let gpt2_gguf =
            GPT2::new().load_tokenizer(&RawGGUF::new(file_cache::from_cache(GPT2_Q8_0)?))?;
        let gpt2_json = GPT2::new().load_tokenizer(&RawSafeTensors::from_hugging_face_cached(
            "openai-community/gpt2",
        )?)?;
        let gemma_gguf =
            Gemma3::new().load_tokenizer(&RawGGUF::new(file_cache::from_cache(GEMMA3_Q8)?))?;
        let gemma_json = Gemma3::new().load_tokenizer(
            &RawSafeTensors::from_hugging_face_cached(GEMMA3_SAFE_MODEL)?,
        )?;
        let result =
            std::panic::catch_unwind(|| assert_tokenizers_agree("GPT-2", &gpt2_gguf, &gpt2_json));
        assert_tokenizers_agree("Gemma 3", &gemma_gguf, &gemma_json);
        if let Err(e) = result {
            std::panic::resume_unwind(e);
        }
        Ok(())
    }

    #[test]
    fn test_tokenizer_from_json_path() -> anyhow::Result<()> {
        let path = PathBuf::from("assets/scripts/llms/tokenizer.json");
        if !path.exists() {
            return Ok(());
        }
        let tokenizer = HFTokenizer::from_tokenizer_json_path(&path)?;
        let s = "do or don't. there is no try.";
        let tokens = tokenizer.tokenize(s);
        let s2 = tokenizer.detokenize(&tokens);
        assert_eq!(s, s2);
        Ok(())
    }
}
