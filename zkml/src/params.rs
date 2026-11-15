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
//! header_len   8 bytes, little-endian u64
//! header       header_len bytes of bincode: model context, commitment metadata, lookup context
//! padding      up to RAW_ALIGN
//! raw          the committed polynomials' evaluations, contiguous, in metadata order
//! ```
//!
//! The raw region is only meaningful to a build whose `F` has the same representation as the one
//! that wrote it, which is why [`MAGIC`] carries a version byte: a mismatch must be a clean
//! error, never a misinterpretation. See [`crate::mapped::MappableElement`] for why reading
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
//! Calibration draws on randomness, so reproducibility requires pinning it: set `RNG_SEED` to the
//! same value when saving and when loading. Verified end to end on GPT-2 -- the same run fails
//! without a fixed seed and proves and verifies with one.

use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    sync::Arc,
};

use anyhow::{Context, Result, bail, ensure};
use ark_ff::PrimeField;
use dp_crypto::arkyper::CommitmentScheme;
use memmap2::MmapOptions;

use crate::{
    iop::context::ProverContext, lookup::context::LookupContext, mapped::MappableElement,
    model::ModelCtx, poly_commit::context::CommitmentProverCtx,
};

/// File magic, last byte being a format version.
const MAGIC: &[u8; 8] = b"ZKMLPK01";

/// Alignment of the raw region.
///
/// Chosen to cover the field types in use (`ark_bn254::Fr` needs 8); `MappedVec::new` checks the
/// actual requirement, so a type needing more produces an error rather than a misaligned view.
const RAW_ALIGN: usize = 32;

fn align_up(offset: usize, align: usize) -> usize {
    offset.div_ceil(align) * align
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

    // Build the header first so its length is known before anything is written.
    let mut header = bincode::serde::encode_to_vec(&ctx.model_ctx, config)?;
    let evals = ctx.commitment_ctx.encode_detached(&mut header)?;
    header.extend(bincode::serde::encode_to_vec(&ctx.lookup, config)?);

    let mut out =
        BufWriter::new(File::create(path).with_context(|| format!("creating {}", path.display()))?);
    out.write_all(MAGIC)?;
    out.write_all(&(header.len() as u64).to_le_bytes())?;
    out.write_all(&header)?;

    let raw_start = MAGIC.len() + 8 + header.len();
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

/// Map `path` and rebuild the context, with committed polynomials as views into the mapping.
pub fn load_prover_context<F, PCS>(path: impl AsRef<Path>) -> Result<ProverContext<'static, F, PCS>>
where
    F: PrimeField + MappableElement,
    PCS: CommitmentScheme<Field = F>,
{
    let path = path.as_ref();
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
        map.len() >= MAGIC.len() + 8,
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

    let header_len = u64::from_le_bytes(
        map[MAGIC.len()..MAGIC.len() + 8]
            .try_into()
            .expect("the slice is exactly 8 bytes"),
    ) as usize;
    let header_start = MAGIC.len() + 8;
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

    let config = bincode::config::standard();
    let header = &map[header_start..header_end];
    let mut at = 0usize;

    let (model_ctx, n): (ModelCtx<F>, _) =
        bincode::serde::decode_from_slice(&header[at..], config)?;
    at += n;
    let (commitment_ctx, n) =
        CommitmentProverCtx::<F, PCS>::decode_attached(&header[at..], map.clone(), raw_start)?;
    at += n;
    let (lookup, _): (LookupContext, _) = bincode::serde::decode_from_slice(&header[at..], config)?;

    Ok(ProverContext {
        model_ctx,
        commitment_ctx,
        lookup,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Element, Tensor,
        layers::{Layer, einsum::EinSum},
        model::{Model, test::quantize_model},
        rng_from_env_or_random,
        tensor::KeyedTensor,
        testing::Pcs,
        verify,
    };
    use ark_std::rand::Rng;
    use dp_crypto::arkyper::transcript::blake3::Blake3Transcript;
    use tenstore::GenStore;

    type F = ark_bn254::Fr;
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
    #[test]
    fn roundtrips_and_still_proves() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ctx.pk");

        let (model, inputs, mut store) = quantized();
        let padded = crate::padding::pad_model(model.clone()).unwrap();
        let (prover_ctx, verifier_ctx) = padded.generate_contexts::<F, Pcs>().unwrap();

        save_prover_context(&path, &prover_ctx).unwrap();
        let loaded = load_prover_context::<F, Pcs>(&path).unwrap();

        // Prove with the mapped context and verify against the original verifier context: the
        // commitments must still match the evaluations that came back out of the file.
        let input_tensors = padded.prepare_inputs(inputs).unwrap();
        let trace = padded.run(input_tensors, &mut store).unwrap();
        let (proof, io) =
            crate::Prover::<F, T, Pcs>::prove(&loaded, trace, &padded).expect("proving failed");
        verify::<_, T, Pcs>(&verifier_ctx, proof, io).expect("a mapped context must still prove");
    }

    /// The saved file must be dominated by the raw region, not by bincode. If that stops being
    /// true the format has lost its reason to exist.
    #[test]
    fn evaluations_are_stored_raw() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ctx.pk");

        let (model, _, _) = quantized();
        let padded = crate::padding::pad_model(model).unwrap();
        let (prover_ctx, _) = padded.generate_contexts::<F, Pcs>().unwrap();

        let expected_raw: usize = prover_ctx
            .commitment_ctx
            .model_poly_lengths()
            .iter()
            .map(|len| len * std::mem::size_of::<F>())
            .sum();

        save_prover_context(&path, &prover_ctx).unwrap();
        let size = std::fs::metadata(&path).unwrap().len() as usize;
        let map = unsafe { MmapOptions::new().map(&File::open(&path).unwrap()) }.unwrap();
        let header_len = u64::from_le_bytes(map[8..16].try_into().unwrap()) as usize;

        assert_eq!(
            size - align_up(16 + header_len, RAW_ALIGN),
            expected_raw,
            "the raw region should hold exactly the evaluations"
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
    }

    #[test]
    fn rejects_a_truncated_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ctx.pk");
        let (model, _, _) = quantized();
        let padded = crate::padding::pad_model(model).unwrap();
        let (prover_ctx, _) = padded.generate_contexts::<F, Pcs>().unwrap();
        save_prover_context(&path, &prover_ctx).unwrap();

        // Drop the tail of the raw region; the recorded lengths no longer fit the mapping.
        let full = std::fs::read(&path).unwrap();
        std::fs::write(&path, &full[..full.len() - std::mem::size_of::<F>()]).unwrap();
        assert!(
            load_prover_context::<F, Pcs>(&path).is_err(),
            "a truncated raw region must be refused"
        );
    }
}
