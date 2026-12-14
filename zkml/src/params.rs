//! Saving and loading proving parameters in a form that can be mapped rather than decoded.
//!
//! Generating a proving context is the expensive one-off step, so it is cached and reloaded. The
//! obvious way to do that -- bincode the whole [`ProverContext`] -- is very expensive to read
//! back, because the committed polynomials dominate the file: for GPT-2 they are ~8.5 GiB of
//! field elements. Reading the file into a `Vec<u8>` and then decoding it allocates that much
//! twice over, so loading a cached context costs more memory than generating one.
//!
//! This format keeps the evaluations in a raw region whose layout matches their in-memory
//! representation, so loading maps the file and hands out views into it. The bincode part covers
//! only metadata, which is small.
//!
//! ```text
//! magic        8 bytes, MAGIC
//! curve        1 byte, the curve the parameters are for (`CurveKind::to_byte`)
//! header_len   8 bytes, little-endian u64
//! header       header_len bytes of bincode: setup identity, model context, commitment metadata,
//!              lookup context -- the identity first, so it can be read on its own
//! padding      up to RAW_ALIGN
//! raw          the committed polynomials' evaluations, contiguous, in metadata order
//! ```
//!
//! The raw region is only meaningful to a build whose `F` has the same representation as the one
//! that wrote it, which is why [`MAGIC`] carries a version byte and the curve is recorded next to
//! it: a mismatch must be a clean error, never a misinterpretation. Verifier context files carry
//! the same curve byte after their own magic ([`read_curve`] reads either). See [`crate::mapped::MappableElement`] for why reading
//! unexpected bytes is wrong rather than unsound.
//!
//! # A loaded context is only valid for an identically quantized model
//!
//! This is a property of cached proving parameters generally, not of this format, but it is sharp
//! enough to be worth stating where someone will read it.
//!
//! A context is tied to the quantized model it was generated from. Lookup tables are keyed by
//! name, and those names embed data-dependent scaling factors -- a real GPT-2 context contains
//! entries like `GeLUTable_12_bits_32.66099_input_sf_...`. Proving re-derives the model from its
//! weights, so if quantization calibration is not reproducible the re-derived tables get
//! different scaling factors, and the challenges looked up by name are simply absent. That
//! surfaces as `Could not find challenges for ValueTable` during proving, which says nothing
//! about the real cause.
//!
//! Calibration draws on randomness, so reproducibility requires pinning it. The seed it was drawn
//! from is recorded in [`SetupId::quantization_seed`], and a run reusing the parameters adopts it
//! from there before re-deriving the model. Verified end to end on GPT-2 -- the same run fails
//! with a different seed and proves and verifies with the recorded one.
//!
//! That seed is public. The commitment scheme's trapdoor must not be, so it is drawn separately:
//! see [`crate::srs`].

use std::{
    fmt::Debug,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    sync::Arc,
};

use anyhow::{Context, Result, bail, ensure};
use ark_ff::PrimeField;
use dp_crypto::arkyper::CommitmentScheme;
use memmap2::{Mmap, MmapOptions};
use serde::{Serialize, de::DeserializeOwned};
use tracing::{info, warn};

use crate::{
    Shape, curve::CurveKind, iop::context::ProverContext, lookup::context::LookupContext,
    mapped::MappableElement, model::ModelCtx, poly_commit::context::CommitmentProverCtx,
    srs::SrsKind,
};

/// File magic, last byte being a format version.
const MAGIC: &[u8; 8] = b"ZKMLPK05";

/// File magic for verifier contexts, last byte being a format version.
const VK_MAGIC: &[u8; 8] = b"ZKMLVK04";

/// Bytes before a parameter file's header: magic, curve, header length.
const PREAMBLE: usize = MAGIC.len() + 1 + 8;

/// Read which curve a parameter file (`.pk`) or verifier context file (`.vk`) is for, without
/// decoding anything else, so a caller can pick the types to load it with.
pub fn read_curve(path: impl AsRef<Path>) -> Result<CurveKind> {
    use std::io::Read;
    let path = path.as_ref();
    let mut head = [0u8; 9];
    File::open(path)
        .and_then(|mut f| f.read_exact(&mut head))
        .with_context(|| format!("reading the header of {}", path.display()))?;
    ensure!(
        &head[..8] == MAGIC || &head[..8] == VK_MAGIC,
        "{} is not a parameter or verifier context file written by this format version \
         (expected magic {} or {})",
        path.display(),
        std::str::from_utf8(MAGIC).unwrap_or("<binary>"),
        std::str::from_utf8(VK_MAGIC).unwrap_or("<binary>"),
    );
    CurveKind::from_byte(head[8]).with_context(|| format!("reading {}", path.display()))
}

/// Alignment of the raw region.
///
/// Chosen to cover the field types in use (`crate::curve::F` needs 8); `MappedVec::new` checks the
/// actual requirement, so a type needing more produces an error rather than a misaligned view.
const RAW_ALIGN: usize = 32;

fn align_up(offset: usize, align: usize) -> usize {
    offset.div_ceil(align) * align
}

/// Identity of the model a set of proving parameters was generated from.
///
/// `digest` is what actually pins the weights, but a caller facing gigabytes of safetensors
/// spread over a directory may not be able to produce one cheaply. It may then leave it `None`
/// and rely on `label`; [`SetupId::check_compatible`] says so rather than claiming a match it
/// cannot make.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ModelId {
    /// How the model was named to whatever generated the parameters: a file name, or a Hugging
    /// Face repository id.
    pub label: String,
    /// Content hash of the model file, when the caller computed one.
    pub digest: Option<[u8; 32]>,
}

impl ModelId {
    /// A model identified by name only, with no content hash.
    pub fn labelled(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            digest: None,
        }
    }

    /// A model identified by name and content hash.
    pub fn hashed(label: impl Into<String>, digest: [u8; 32]) -> Self {
        Self {
            label: label.into(),
            digest: Some(digest),
        }
    }
}

/// The `(model, capacity, bit-len, quantization seed)` tuple — plus the build that produced it — that a set of
/// proving parameters is valid for.
///
/// Parameters are only usable by a process that re-derives *the same quantized model*: the prover
/// looks lookup challenges up by table name, and those names embed data-dependent scaling factors
/// (see the module docs above). Nothing in a context says which inputs produced it, so until now a
/// mismatch surfaced either as `Could not find challenges for ValueTable` while proving or as a
/// failed sumcheck while verifying — neither of which names the actual cause. Recording the inputs
/// lets [`Self::check_compatible`] reject the mismatch up front, naming the field that differs.
///
/// This is a compatibility check, not a security boundary: the model commitments are absorbed
/// into the transcript by prover and verifier alike, so a proof produced under other parameters
/// fails to verify regardless of what this says.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SetupId {
    /// `git describe` of the build that generated the parameters. Layer contexts, table bit sizes
    /// and the quantization pipeline all move with the code, so parameters do not survive a
    /// version change.
    pub zkml_version: String,
    /// The commitment scheme, including its curve. Advisory: a genuine curve mismatch already
    /// fails when the file is decoded into points of the wrong field.
    pub pcs: String,
    /// The model the parameters were generated from.
    pub model: ModelId,
    /// The input shapes the model declared at setup time. LLM parameters record `[1]` — tokens are
    /// fed one at a time — so there it is `capacity` that carries the window.
    pub input_shapes: Vec<Shape>,
    /// For LLM parameters: the context window the model was parsed, calibrated and committed for.
    /// A run may use any window up to this (see [`Self::check_window`]) but must re-derive the
    /// model at exactly this capacity, because calibration runs over a sequence of this length.
    pub capacity: Option<usize>,
    /// `ZKML_BIT_LEN` at setup time.
    pub bit_len: usize,
    /// The seed quantization calibration drew its passages of the calibration corpus from (see
    /// [`crate::quantization::calibration`]). `None` for models that are not LLMs.
    pub quantization_seed: Option<u64>,
    /// Where the commitment scheme's SRS came from — never the trapdoor itself. `None` for the
    /// identity of a run that has not generated parameters; [`Self::check_compatible`] ignores it,
    /// since any SRS can serve any run. A verifier may refuse [`SrsKind::Pinned`] parameters.
    pub srs: Option<SrsKind>,
}

/// The quantization seed for a run that generates new parameters: `requested` if given, a random
/// one otherwise. A random seed does not stop the parameters being reused: it is recorded in them
/// (see [`SetupId::quantization_seed`]), and a reusing run adopts it from there.
pub fn quantization_seed_or_random(requested: Option<u64>) -> u64 {
    requested.unwrap_or_else(|| {
        let seed = ark_std::rand::random();
        info!("No quantization seed given, drew {seed}");
        seed
    })
}

impl SetupId {
    /// The identity that parameters generated by this process, right now, would carry.
    ///
    /// Cheap and side-effect free: it reads the arguments and the build, and generates nothing. That is what makes it usable as the "what this run needs" side of
    /// [`Self::check_compatible`], where generating a context to compare against would defeat the
    /// point of having saved one.
    pub fn current<PCS: CommitmentScheme>(
        input_shapes: Vec<Shape>,
        quantization_seed: Option<u64>,
    ) -> Self {
        Self {
            zkml_version: crate::GIT_VERSION.to_string(),
            pcs: std::any::type_name::<PCS>().to_string(),
            model: ModelId::default(),
            input_shapes,
            capacity: None,
            bit_len: *crate::quantization::BIT_LEN,
            quantization_seed,
            srs: None,
        }
    }

    /// Record where the SRS of these parameters came from.
    pub fn with_srs(mut self, srs: SrsKind) -> Self {
        self.srs = Some(srs);
        self
    }

    /// Record which model this is for.
    pub fn with_model(mut self, model: ModelId) -> Self {
        self.model = model;
        self
    }

    /// Record the context capacity the model was parsed and calibrated for.
    pub fn with_capacity(mut self, capacity: usize) -> Self {
        self.capacity = Some(capacity);
        self
    }

    /// Check that parameters carrying `self` can serve a run whose own identity is `run`.
    ///
    /// Every mismatching field is reported rather than just the first: a stale parameter file
    /// usually differs in more than one way, and discovering that one error per multi-minute run
    /// is needlessly slow.
    pub fn check_compatible(&self, run: &SetupId) -> Result<()> {
        let mut problems = Vec::new();

        differ(
            &mut problems,
            "zkml version",
            &self.zkml_version,
            &run.zkml_version,
        );
        differ(&mut problems, "commitment scheme", &self.pcs, &run.pcs);
        differ(
            &mut problems,
            "model name",
            &self.model.label,
            &run.model.label,
        );
        differ(
            &mut problems,
            "input shapes",
            &self.input_shapes,
            &run.input_shapes,
        );
        differ(
            &mut problems,
            "context capacity",
            &self.capacity,
            &run.capacity,
        );
        differ(&mut problems, "ZKML_BIT_LEN", &self.bit_len, &run.bit_len);
        differ(
            &mut problems,
            "quantization seed",
            &self.quantization_seed,
            &run.quantization_seed,
        );

        match (&self.model.digest, &run.model.digest) {
            (Some(params), Some(run)) if params != run => problems.push(format!(
                "model file: parameters were generated from {}, this run loaded {}",
                hex::encode(params),
                hex::encode(run)
            )),
            (None, _) | (_, None) => warn!(
                "model identity only checked by name: no content hash recorded on {} side",
                if self.model.digest.is_none() {
                    "the parameter"
                } else {
                    "this run's"
                }
            ),
            _ => {}
        }

        ensure!(
            problems.is_empty(),
            "these proving parameters cannot serve this run:\n  - {}",
            problems.join("\n  - ")
        );
        Ok(())
    }

    /// Check that a run needing a context window of `window` tokens fits these parameters.
    ///
    /// Parameters with no recorded capacity impose no window, so this passes: a model with fixed
    /// input shapes has no window to exceed, and those shapes are compared by
    /// [`Self::check_compatible`] instead.
    pub fn check_window(&self, window: usize) -> Result<()> {
        let Some(capacity) = self.capacity else {
            return Ok(());
        };
        ensure!(
            window <= capacity,
            "this run needs a context window of {window} tokens, but these parameters were \
             generated for at most {capacity}; regenerate them with a larger capacity"
        );
        Ok(())
    }
}

/// Record a field that must match but does not.
fn differ<T: PartialEq + Debug>(problems: &mut Vec<String>, what: &str, params: &T, run: &T) {
    if params != run {
        problems.push(format!(
            "{what}: parameters have {params:?}, this run has {run:?}"
        ));
    }
}

/// Write `ctx` to `path` in the mappable format.
pub fn save_prover_context<F, PCS>(
    path: impl AsRef<Path>,
    ctx: &ProverContext<'_, F, PCS>,
) -> Result<()>
where
    F: PrimeField + MappableElement,
    PCS: CommitmentScheme<Field = F>,
{
    let path = path.as_ref();
    let config = bincode::config::standard();
    let curve = CurveKind::of_field_or_err::<F>()?;

    // Build the header first so its length is known before anything is written. The setup
    // identity leads so that `read_prover_setup_id` can decode it without the rest.
    let mut header = bincode::serde::encode_to_vec(&ctx.setup, config)?;
    header.extend(bincode::serde::encode_to_vec(&ctx.model_ctx, config)?);
    let evals = ctx.commitment_ctx.encode_detached(&mut header)?;
    header.extend(bincode::serde::encode_to_vec(&ctx.lookup, config)?);

    let mut out =
        BufWriter::new(File::create(path).with_context(|| format!("creating {}", path.display()))?);
    out.write_all(MAGIC)?;
    out.write_all(&[curve.to_byte()])?;
    out.write_all(&(header.len() as u64).to_le_bytes())?;
    out.write_all(&header)?;

    let raw_start = PREAMBLE + header.len();
    let padding = align_up(raw_start, RAW_ALIGN) - raw_start;
    out.write_all(&vec![0u8; padding])?;

    // Streamed one polynomial at a time: the whole raw region is many GiB and must never be
    // assembled in memory just to be written.
    for slice in evals {
        out.write_all(crate::mapped::as_bytes(slice))?;
    }
    out.flush()
        .with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

/// Map `path` and locate its header, returning the mapping, the curve it is for, the header's byte
/// range and the offset the raw region starts at.
#[allow(clippy::type_complexity)]
fn map_prover_context(
    path: &Path,
) -> Result<(Arc<Mmap>, CurveKind, std::ops::Range<usize>, usize)> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;

    // SAFETY:
    // Operation: `MmapOptions::map`, which `memmap2` marks unsafe because the mapped bytes change
    // if another process writes the file, and observing that through `&[u8]` would be a data race.
    //
    // Evidence:
    // - This is a caller obligation that cannot be discharged locally: the path is supplied by the
    //   caller and nothing prevents a concurrent writer. It is the same assumption the previous
    //   `std::fs::read` of this file made implicitly, and the same one every tool that reads a
    //   cached artifact makes.
    // - PRECONDITION (`MappableElement` obligation 1): if the bytes do change, every
    //   `size_of::<F>()`-byte window is still a valid `F`, so the consequence is wrong field
    //   elements and a failing proof, not undefined behaviour from an invalid value.
    //
    // Callers that need stronger guarantees must keep the parameter file under their control for
    // the lifetime of the returned context, which is documented on this function's module.
    let map = Arc::new(
        unsafe { MmapOptions::new().map(&file) }
            .with_context(|| format!("mapping {}", path.display()))?,
    );

    ensure!(
        map.len() >= PREAMBLE,
        "{} is too short to be a parameter file",
        path.display()
    );
    if &map[..MAGIC.len()] != MAGIC {
        bail!(
            "{} is not a parameter file written by this format version (expected magic {:?})",
            path.display(),
            std::str::from_utf8(MAGIC).unwrap_or("<binary>")
        );
    }
    let curve = CurveKind::from_byte(map[MAGIC.len()])
        .with_context(|| format!("reading {}", path.display()))?;

    let header_len = u64::from_le_bytes(
        map[MAGIC.len() + 1..PREAMBLE]
            .try_into()
            .expect("the slice is exactly 8 bytes"),
    ) as usize;
    let header_start = PREAMBLE;
    let header_end = header_start
        .checked_add(header_len)
        .context("header length overflows")?;
    ensure!(
        header_end <= map.len(),
        "{} claims a {header_len}-byte header but is only {} bytes",
        path.display(),
        map.len()
    );
    let raw_start = align_up(header_end, RAW_ALIGN);

    Ok((map, curve, header_start..header_end, raw_start))
}

/// Map `path` and rebuild the context, with committed polynomials as views into the mapping.
pub fn load_prover_context<F, PCS>(path: impl AsRef<Path>) -> Result<ProverContext<'static, F, PCS>>
where
    F: PrimeField + MappableElement,
    PCS: CommitmentScheme<Field = F>,
{
    let path = path.as_ref();
    let (map, curve, header, raw_start) = map_prover_context(path)?;
    curve.ensure_is(
        CurveKind::of_field_or_err::<F>()?,
        &format!("{}", path.display()),
    )?;

    let config = bincode::config::standard();
    let header = &map[header];
    let mut at = 0usize;

    let (setup, n): (SetupId, _) = bincode::serde::decode_from_slice(&header[at..], config)?;
    at += n;
    let (model_ctx, n): (ModelCtx<F>, _) =
        bincode::serde::decode_from_slice(&header[at..], config)?;
    at += n;
    let (commitment_ctx, n) =
        CommitmentProverCtx::<F, PCS>::decode_attached(&header[at..], map.clone(), raw_start)?;
    at += n;
    let (lookup, _): (LookupContext, _) = bincode::serde::decode_from_slice(&header[at..], config)?;

    Ok(ProverContext {
        setup,
        model_ctx,
        commitment_ctx,
        lookup,
    })
}

/// Read just the [`SetupId`] of a parameter file, without decoding the context.
///
/// Cheap by construction: the identity leads the header, so this touches one page of a file whose
/// evaluations run to many gigabytes. That lets a caller learn which capacity the parameters were
/// generated for *before* parsing a model at that capacity.
pub fn read_prover_setup_id(path: impl AsRef<Path>) -> Result<SetupId> {
    let path = path.as_ref();
    let (map, _, header, _) = map_prover_context(path)?;
    let (setup, _) =
        bincode::serde::decode_from_slice(&map[header], bincode::config::standard())
            .with_context(|| format!("decoding the setup identity of {}", path.display()))?;
    Ok(setup)
}

/// Write a verifier context for `curve` to `path`.
///
/// Small enough to encode whole — it holds commitments, not the polynomials behind them — so
/// unlike the prover context this is a plain encoding behind a magic number and the curve. The
/// magic earns its place by turning a stale or foreign file into a clear error instead of a decode
/// that succeeds into nonsense.
pub fn save_verifier_context<V: Serialize>(
    path: impl AsRef<Path>,
    curve: CurveKind,
    ctx: &V,
) -> Result<()> {
    let path = path.as_ref();
    let mut out =
        BufWriter::new(File::create(path).with_context(|| format!("creating {}", path.display()))?);
    out.write_all(VK_MAGIC)?;
    out.write_all(&[curve.to_byte()])?;
    bincode::serde::encode_into_std_write(ctx, &mut out, bincode::config::standard())
        .with_context(|| format!("encoding {}", path.display()))?;
    out.flush()
        .with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

/// Read a verifier context written by [`save_verifier_context`], refusing one for a curve other
/// than `curve`.
pub fn load_verifier_context<V: DeserializeOwned>(
    path: impl AsRef<Path>,
    curve: CurveKind,
) -> Result<V> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(
        bytes.len() > VK_MAGIC.len(),
        "{} is too short to be a verifier context file",
        path.display()
    );
    if &bytes[..VK_MAGIC.len()] != VK_MAGIC {
        bail!(
            "{} is not a verifier context file written by this format version (expected magic {})",
            path.display(),
            std::str::from_utf8(VK_MAGIC).unwrap_or("<binary>")
        );
    }
    let (recorded, rest) = CurveKind::split_tag(&bytes[VK_MAGIC.len()..])?;
    recorded.ensure_is(curve, &format!("{}", path.display()))?;
    let (ctx, _) = bincode::serde::decode_from_slice(rest, bincode::config::standard())
        .with_context(|| format!("decoding {}", path.display()))?;
    Ok(ctx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Element, Tensor,
        curve::ProvingCurve,
        iop::context::VerifierContext,
        layers::{Layer, einsum::EinSum},
        model::{Model, test::quantize_model},
        rng_from_env_or_random,
        srs::SrsSource,
        tensor::KeyedTensor,
        testing::Pcs,
        verify,
    };
    use ark_std::rand::Rng;
    use dp_crypto::arkyper::transcript::blake3::Blake3Transcript;
    use tenstore::GenStore;

    type F = crate::curve::F;
    type T = Blake3Transcript;

    fn dense_model() -> (Model<f32>, Tensor<f32>) {
        let (rows, cols) = (8usize, 8usize);
        let mut rng = rng_from_env_or_random();
        let weight = KeyedTensor::new(
            "W".to_string(),
            Tensor::new(
                vec![rows, cols].into(),
                (0..rows * cols).map(|_| rng.gen_range(-1.0..1.0)).collect(),
            )
            .unwrap(),
        );
        let bias = KeyedTensor::new(
            "BIAS".to_string(),
            Tensor::new(
                vec![rows].into(),
                (0..rows).map(|_| rng.gen_range(-1.0..1.0)).collect(),
            )
            .unwrap(),
        );
        let dense = EinSum::<f32>::new(
            "I(j)@W(ij)->O(i)+BIAS(i)".to_string(),
            vec![Some(weight.into())],
            vec![Some(bias.into())],
        )
        .unwrap();
        let input = Tensor::new(
            vec![cols].into(),
            (0..cols).map(|_| rng.gen_range(-1.0..1.0)).collect(),
        )
        .unwrap();
        let mut model = Model::new_from_input_shapes(vec![input.shape().clone()]);
        model
            .add_consecutive_layer(Layer::EinSum(dense), None)
            .unwrap();
        model.automatic_output_labelling().unwrap();
        (model, input)
    }

    fn quantized() -> (Model<Element>, Vec<Tensor<Element>>, GenStore) {
        let (model, input) = dense_model();
        let mut store = GenStore::default();
        let (q, qi) =
            quantize_model(model, vec![input.clone()], Some(vec![input]), &mut store).unwrap();
        (q, qi, store)
    }

    /// The point of the format: a context that has been saved and mapped back must still produce
    /// proofs that verify. Anything wrong with the offsets, the ordering or the raw layout shows
    /// up here as a failed proof rather than as a subtly wrong one.
    fn roundtrips_and_still_proves<C: ProvingCurve>() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ctx.pk");

        let (model, inputs, mut store) = quantized();
        let padded = crate::padding::pad_model(model.clone()).unwrap();
        let (prover_ctx, verifier_ctx) = padded
            .generate_contexts::<C::F, C::Pcs>(&SrsSource::insecure_for_tests())
            .unwrap();

        save_prover_context(&path, &prover_ctx).unwrap();
        assert_eq!(read_curve(&path).unwrap(), C::KIND);
        let loaded = load_prover_context::<C::F, C::Pcs>(&path).unwrap();

        // Prove with the mapped context and verify against the original verifier context: the
        // commitments must still match the evaluations that came back out of the file.
        let input_tensors = padded.prepare_inputs(inputs).unwrap();
        let trace = padded.run(input_tensors, &mut store).unwrap();
        let (proof, io) = crate::Prover::<C::F, T, C::Pcs>::prove(&loaded, trace, &padded)
            .expect("proving failed");
        verify::<_, T, C::Pcs>(&verifier_ctx, proof, io)
            .expect("a mapped context must still prove");
    }

    /// A context built from a ceremony transcript, in the curve's own format, proves and verifies
    /// like a fresh one, and records which transcript it came from.
    fn proves_with_a_ceremony_srs<C: ProvingCurve>() {
        let dir = tempfile::tempdir().unwrap();
        let transcript = dir.path().join("challenge");
        crate::srs::ceremony::write_for_tests(C::KIND, &transcript, 987654321, 16);
        let srs = SrsSource::ceremony(&transcript, C::KIND, None).unwrap();

        let (model, inputs, mut store) = quantized();
        let padded = crate::padding::pad_model(model.clone()).unwrap();
        let (prover_ctx, verifier_ctx) = padded.generate_contexts::<C::F, C::Pcs>(&srs).unwrap();
        assert!(matches!(
            prover_ctx.setup.srs,
            Some(crate::srs::SrsKind::Ceremony { ref name, .. }) if name == "challenge"
        ));

        let input_tensors = padded.prepare_inputs(inputs).unwrap();
        let trace = padded.run(input_tensors, &mut store).unwrap();
        let (proof, io) = crate::Prover::<C::F, T, C::Pcs>::prove(&prover_ctx, trace, &padded)
            .expect("proving failed");
        verify::<_, T, C::Pcs>(&verifier_ctx, proof, io).expect("a ceremony SRS must verify");
    }

    /// The saved file must be dominated by the raw region, not by bincode. If that stops being
    /// true the format has lost its reason to exist.
    fn evaluations_are_stored_raw<C: ProvingCurve>() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ctx.pk");

        let (model, _, _) = quantized();
        let padded = crate::padding::pad_model(model).unwrap();
        let (prover_ctx, _) = padded
            .generate_contexts::<C::F, C::Pcs>(&SrsSource::insecure_for_tests())
            .unwrap();

        let expected_raw: usize = prover_ctx
            .commitment_ctx
            .model_poly_lengths()
            .iter()
            .map(|len| len * std::mem::size_of::<C::F>())
            .sum();

        save_prover_context(&path, &prover_ctx).unwrap();
        let size = std::fs::metadata(&path).unwrap().len() as usize;
        let map = unsafe { MmapOptions::new().map(&File::open(&path).unwrap()) }.unwrap();
        let header_len =
            u64::from_le_bytes(map[MAGIC.len() + 1..PREAMBLE].try_into().unwrap()) as usize;

        assert_eq!(
            size - align_up(PREAMBLE + header_len, RAW_ALIGN),
            expected_raw,
            "the raw region should hold exactly the evaluations"
        );
    }

    fn rejects_a_truncated_file<C: ProvingCurve>() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ctx.pk");
        let (model, _, _) = quantized();
        let padded = crate::padding::pad_model(model).unwrap();
        let (prover_ctx, _) = padded
            .generate_contexts::<C::F, C::Pcs>(&SrsSource::insecure_for_tests())
            .unwrap();
        save_prover_context(&path, &prover_ctx).unwrap();

        // Drop the tail of the raw region; the recorded lengths no longer fit the mapping.
        let full = std::fs::read(&path).unwrap();
        std::fs::write(&path, &full[..full.len() - std::mem::size_of::<C::F>()]).unwrap();
        assert!(
            load_prover_context::<C::F, C::Pcs>(&path).is_err(),
            "a truncated raw region must be refused"
        );
    }

    /// The identity must survive the file, and be readable without decoding the context: that is
    /// what lets a caller learn the capacity before parsing a model at it.
    fn setup_id_survives_the_file_and_can_be_peeked<C: ProvingCurve>() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ctx.pk");

        let (model, _, _) = quantized();
        let padded = crate::padding::pad_model(model).unwrap();
        let (mut prover_ctx, verifier_ctx) = padded
            .generate_contexts::<C::F, C::Pcs>(&SrsSource::insecure_for_tests())
            .unwrap();
        prover_ctx.setup = prover_ctx
            .setup
            .with_model(ModelId::hashed("dense", [7; 32]));

        save_prover_context(&path, &prover_ctx).unwrap();
        assert_eq!(read_prover_setup_id(&path).unwrap(), prover_ctx.setup);
        assert_eq!(
            load_prover_context::<C::F, C::Pcs>(&path).unwrap().setup,
            prover_ctx.setup
        );

        let vk_path = dir.path().join("ctx.vk");
        save_verifier_context(&vk_path, C::KIND, &verifier_ctx).unwrap();
        assert_eq!(read_curve(&vk_path).unwrap(), C::KIND);
        let loaded: VerifierContext<C::F, C::Pcs> =
            load_verifier_context(&vk_path, C::KIND).unwrap();
        assert_eq!(loaded.setup, verifier_ctx.setup);
    }

    crate::curve::test_on_each_curve!(
        roundtrips_and_still_proves,
        proves_with_a_ceremony_srs,
        evaluations_are_stored_raw,
        rejects_a_truncated_file,
        setup_id_survives_the_file_and_can_be_peeked,
    );

    /// Parameters of one curve are refused by name when loaded for the other, before anything is
    /// decoded into the wrong field.
    #[test]
    fn refuses_parameters_of_the_other_curve() {
        let dir = tempfile::tempdir().unwrap();
        let (pk, vk) = (dir.path().join("ctx.pk"), dir.path().join("ctx.vk"));
        let (model, _, _) = quantized();
        let padded = crate::padding::pad_model(model).unwrap();
        type Bls = crate::curve::Bls12_381;
        let (prover_ctx, verifier_ctx) = padded
            .generate_contexts::<<Bls as ProvingCurve>::F, <Bls as ProvingCurve>::Pcs>(
                &SrsSource::insecure_for_tests(),
            )
            .unwrap();
        save_prover_context(&pk, &prover_ctx).unwrap();
        save_verifier_context(&vk, CurveKind::Bls12_381, &verifier_ctx).unwrap();

        let err = format!("{:#}", load_prover_context::<F, Pcs>(&pk).unwrap_err());
        assert!(
            err.contains("is for BLS12-381, but this run uses BN254"),
            "{err}"
        );
        let err = format!(
            "{:#}",
            load_verifier_context::<VerifierContext<F, Pcs>>(&vk, CurveKind::Bn254).unwrap_err()
        );
        assert!(
            err.contains("is for BLS12-381, but this run uses BN254"),
            "{err}"
        );
    }

    #[test]
    fn rejects_a_foreign_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("not-params.pk");
        std::fs::write(&path, b"this is not a parameter file at all").unwrap();
        assert!(
            load_prover_context::<F, Pcs>(&path).is_err(),
            "a file without the magic must be refused, not reinterpreted"
        );
        assert!(read_curve(&path).is_err());
    }

    #[test]
    fn rejects_a_foreign_verifier_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("not-a.vk");
        std::fs::write(&path, b"this is not a verifier context either").unwrap();
        assert!(
            load_verifier_context::<VerifierContext<F, Pcs>>(&path, CurveKind::Bn254).is_err(),
            "a file without the magic must be refused, not reinterpreted"
        );
    }

    fn setup_id() -> SetupId {
        SetupId {
            zkml_version: "v2.0.1-1-gabc123".to_string(),
            pcs: "HyperKZG<Bn254>".to_string(),
            model: ModelId::hashed("gpt2.Q8_0.gguf", [1; 32]),
            input_shapes: vec![vec![1usize].into()],
            capacity: Some(64),
            bit_len: 12,
            quantization_seed: Some(42),
            srs: Some(SrsKind::Fresh),
        }
    }

    #[test]
    fn identical_setups_are_compatible() {
        setup_id().check_compatible(&setup_id()).unwrap();
    }

    /// Each field of the tuple on its own is enough to make parameters unusable, and the error has
    /// to say which one it was — the whole point is to replace a failure that named nothing.
    #[test]
    fn each_mismatch_is_reported_by_name() {
        /// A field name, and a way to make a run differ in exactly that field.
        type Case = (&'static str, fn(&mut SetupId));

        let cases: Vec<Case> = vec![
            ("model file", |s| s.model.digest = Some([2; 32])),
            ("model name", |s| s.model.label = "gemma3.gguf".to_string()),
            ("context capacity", |s| s.capacity = Some(128)),
            ("ZKML_BIT_LEN", |s| s.bit_len = 8),
            ("quantization seed", |s| s.quantization_seed = Some(7)),
            ("zkml version", |s| s.zkml_version = "v2.0.0".to_string()),
            ("input shapes", |s| {
                s.input_shapes = vec![vec![2usize].into()]
            }),
        ];

        for (field, break_it) in cases {
            let mut run = setup_id();
            break_it(&mut run);
            let err = setup_id()
                .check_compatible(&run)
                .expect_err("a mismatched run must be refused")
                .to_string();
            assert!(
                err.contains(field),
                "error for a changed {field} should name it, got: {err}"
            );
        }
    }

    /// Several problems at once are reported together: discovering them one multi-minute run at a
    /// time is the cost this is meant to avoid.
    #[test]
    fn all_mismatches_are_reported_at_once() {
        let mut run = setup_id();
        run.capacity = Some(128);
        run.bit_len = 8;
        let err = setup_id().check_compatible(&run).unwrap_err().to_string();
        assert!(
            err.contains("context capacity") && err.contains("ZKML_BIT_LEN"),
            "{err}"
        );
    }

    /// Parameters without a quantization seed (non-LLM models) match a run without one.
    #[test]
    fn seedless_calibration_matches_seedless_run() {
        let mut params = setup_id();
        params.quantization_seed = None;
        params.check_compatible(&params.clone()).unwrap();

        let err = params
            .check_compatible(&setup_id())
            .unwrap_err()
            .to_string();
        assert!(err.contains("quantization seed"), "{err}");
    }

    /// The SRS is not part of what a run needs: a run identity has none, and any SRS can serve it.
    #[test]
    fn srs_does_not_affect_compatibility() {
        let mut run = setup_id();
        run.srs = None;
        setup_id().check_compatible(&run).unwrap();

        let mut params = setup_id();
        params.srs = Some(SrsKind::Pinned);
        params.check_compatible(&setup_id()).unwrap();
    }

    /// A missing hash on either side weakens the check to a name comparison, but must not turn a
    /// legitimate reuse into an error.
    #[test]
    fn a_missing_model_hash_does_not_block_reuse() {
        let mut run = setup_id();
        run.model.digest = None;
        setup_id().check_compatible(&run).unwrap();

        let mut params = setup_id();
        params.model.digest = None;
        params.check_compatible(&setup_id()).unwrap();
    }

    #[test]
    fn windows_within_capacity_are_accepted() {
        let params = setup_id();
        params.check_window(64).unwrap();
        params.check_window(8).unwrap();
        let err = params.check_window(65).unwrap_err().to_string();
        assert!(err.contains("at most 64"), "{err}");
    }

    /// Parameters for a fixed-shape model have no window to exceed.
    #[test]
    fn capacity_less_setups_impose_no_window() {
        let mut params = setup_id();
        params.capacity = None;
        params.check_window(usize::MAX).unwrap();
    }
}
