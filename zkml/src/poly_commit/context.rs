use anyhow::{Context, Result};
use itertools::Itertools;
use lazy_static::lazy_static;
use parking_lot::RwLock;
use std::collections::{BTreeMap, HashMap};

use ark_ff::PrimeField;
use dp_crypto::{
    ArcMultilinearExtension,
    arkyper::{
        CommitmentScheme,
        transcript::{AppendToTranscript, Transcript},
    },
    poly::{dense::DensePolynomial, slice::SmartSlice},
};
use serde::{Deserialize, Serialize};
use tracing::debug;
use utils::Metrics;

use crate::{
    graph::NodeId,
    lookup::table::Table,
    poly_commit::{
        ChunkedCommitment, num_vars_for_chunk, table_poly_id, verifier::VerifierCommitment,
    },
    srs::{SrsSetup, SrsSource},
    tensor::CommitmentId,
};

/// Where a committed polynomial's evaluations live.
///
/// Both variants are read-only once constructed, and both hand out `&[F]`, so the proving code
/// is indifferent to which one it has. The distinction exists because the model polynomials are
/// large, written once and then only read, which makes them worth keeping out of anonymous
/// memory; witness polynomials are small and short-lived, so they stay on the heap.
#[derive(Clone, Debug)]
pub(crate) enum PolyBacking<'a, F: PrimeField> {
    /// Evaluations on the heap. The only form a witness polynomial takes, and the default for
    /// model polynomials.
    Heap(ArcMultilinearExtension<'a, F>),
    /// Evaluations owned by something that lends them out in place; today a
    /// [`crate::mapped::MappedVec`].
    ///
    /// Type-erased on purpose. A concrete `MappedVec<F>` would force `F: MappableElement` onto
    /// `CommittedPolynomial` and from there onto every generic `F` in the proving code, even
    /// though only the construction site can know whether the bound holds.
    Mapped(std::sync::Arc<dyn EvalsOwner<F>>),
}

/// Lends out a slice of evaluations it owns.
pub(crate) trait EvalsOwner<F>: Send + Sync + std::fmt::Debug {
    fn evals(&self) -> &[F];
}

impl<F: crate::mapped::MappableElement> EvalsOwner<F> for crate::mapped::MappedVec<F> {
    fn evals(&self) -> &[F] {
        self
    }
}

impl<'a, F: PrimeField> PolyBacking<'a, F> {
    /// The evaluations, borrowed in place.
    pub(crate) fn evals(&self) -> &[F] {
        match self {
            PolyBacking::Heap(poly) => poly.evals_ref(),
            PolyBacking::Mapped(owner) => owner.evals(),
        }
    }

    /// Move a freshly built polynomial to file backing when policy says it is worth it.
    ///
    /// Called as each model polynomial is produced, so the large ones never accumulate on the
    /// heap: only the polynomial currently being spilled is resident in both forms, and the heap
    /// copy is dropped as soon as the mapping exists. Falls back to the heap on any failure --
    /// an unwritable directory is a reason to use more memory, not to abort a proof.
    pub(crate) fn spilled(poly: DensePolynomial<'a, F>) -> Self
    where
        F: crate::mapped::MappableElement,
    {
        let config = crate::mapped::store_config();
        let bytes = std::mem::size_of_val(poly.evals_ref());
        if bytes < config.min_bytes {
            return PolyBacking::Heap(poly.into());
        }
        let Some(dir) = config.backing_dir() else {
            return PolyBacking::Heap(poly.into());
        };

        let spill = || -> anyhow::Result<crate::mapped::MappedVec<F>> {
            let mut builder = crate::mapped::MappedVecBuilder::<F>::new_in(dir)?;
            builder.extend_from_slice(poly.evals_ref())?;
            builder.freeze()
        };
        match spill() {
            Ok(mapped) => {
                tracing::debug!(
                    "spilled a {} MiB polynomial to {}",
                    bytes >> 20,
                    dir.display()
                );
                PolyBacking::Mapped(std::sync::Arc::new(mapped))
            }
            Err(e) => {
                tracing::warn!("could not spill a polynomial to {}: {e}", dir.display());
                PolyBacking::Heap(poly.into())
            }
        }
    }

    /// Number of variables, derived from the evaluation count.
    pub(crate) fn num_vars(&self) -> usize {
        self.evals().len().ilog2() as usize
    }

    /// The heap representation, if this is heap-backed.
    ///
    /// Used by the lookup paths, which need an `Arc` they can share into the logup prover. Those
    /// only ever see witness polynomials, which are always `Heap`.
    pub(crate) fn as_heap(&self) -> Option<&ArcMultilinearExtension<'a, F>> {
        match self {
            PolyBacking::Heap(poly) => Some(poly),
            PolyBacking::Mapped(_) => None,
        }
    }
}

impl<'a, F: PrimeField> From<DensePolynomial<'a, F>> for PolyBacking<'a, F> {
    fn from(poly: DensePolynomial<'a, F>) -> Self {
        PolyBacking::Heap(poly.into())
    }
}

/// Serializes identically to the previous `ArcMultilinearExtension` field, so saved proving
/// parameters stay compatible in both directions. A mapped polynomial is materialized to do it,
/// which is acceptable because saving parameters is a deliberate one-off.
impl<'a, F: PrimeField> Serialize for PolyBacking<'a, F>
where
    F: ark_serialize::CanonicalSerialize,
{
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            PolyBacking::Heap(poly) => poly.serialize(serializer),
            PolyBacking::Mapped(owner) => {
                DensePolynomial::new(owner.evals().to_vec()).serialize(serializer)
            }
        }
    }
}

impl<'de, 'a, F: PrimeField> Deserialize<'de> for PolyBacking<'a, F>
where
    F: ark_serialize::CanonicalDeserialize,
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        // Always heap-backed on load: re-establishing a mapping is the job of the parameter
        // format, not of this deserializer.
        DensePolynomial::deserialize(deserializer).map(|poly| PolyBacking::Heap(poly.into()))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct CommittedPolynomial<'a, F: PrimeField, PCS: CommitmentScheme> {
    pub(super) chunk_commitments: Vec<PCS::Commitment>,
    pub(crate) polynomial: PolyBacking<'a, F>,
}

impl<'a, F: PrimeField, PCS: CommitmentScheme> ChunkedCommitment
    for CommittedPolynomial<'a, F, PCS>
{
    fn num_chunks(&self) -> usize {
        self.chunk_commitments.len()
    }

    fn num_vars(&self) -> usize {
        // Both backings hold exactly `2^num_vars` evaluations.
        self.polynomial.evals().len().ilog2() as usize
    }
}

impl<'a, F: PrimeField, PCS: CommitmentScheme> CommittedPolynomial<'a, F, PCS> {
    /// A borrowed view of the evaluations.
    ///
    /// Returned by value rather than by reference: a mapped polynomial has no `DensePolynomial`
    /// to lend out, so the view is built over the borrowed evaluations instead.
    pub fn polynomial(&self) -> DensePolynomial<'_, F> {
        DensePolynomial::new_from_smart_slice(SmartSlice::Borrowed(self.polynomial.evals()))
    }

    pub(crate) fn chunked_polys(&self) -> Vec<DensePolynomial<'_, F>> {
        let evals = self.polynomial.evals();
        let num_chunks = self.num_chunks();
        let chunk_len = evals.len() / num_chunks;
        (0..num_chunks)
            .map(|i| {
                DensePolynomial::new_from_smart_slice(SmartSlice::Borrowed(
                    &evals[i * chunk_len..(i + 1) * chunk_len],
                ))
            })
            .collect()
    }

    pub(crate) fn batch_commit(
        prover_params: &PCS::ProverSetup,
        polys: Vec<PolyBacking<'a, F>>,
    ) -> anyhow::Result<Vec<Self>>
    where
        PCS: CommitmentScheme<Field = F>,
    {
        let num_chunks_per_poly = polys
            .iter()
            .map(|poly| num_chunks_for_polynomial(poly.num_vars()))
            .collect_vec();
        // Chunk views borrow the evaluations in place, so this works the same whether a backing
        // is on the heap or in a mapping, and never copies.
        let chunked_mles = polys
            .iter()
            .zip(&num_chunks_per_poly)
            .flat_map(|(poly, &num_chunks)| {
                let evals = poly.evals();
                let chunk_len = evals.len() / num_chunks;
                (0..num_chunks)
                    .map(|i| {
                        DensePolynomial::new_from_smart_slice(SmartSlice::Borrowed(
                            &evals[i * chunk_len..(i + 1) * chunk_len],
                        ))
                    })
                    .collect_vec()
            })
            .collect_vec();
        let mut commitments_iter = PCS::batch_commit(prover_params, &chunked_mles)?.into_iter();
        // The borrows above end here, so the backings can be moved into the results.
        drop(chunked_mles);
        Ok(polys
            .into_iter()
            .zip(num_chunks_per_poly)
            .map(|(poly, num_chunks)| {
                let comms = (0..num_chunks)
                    .map_while(|_| commitments_iter.next().map(|(comm, _)| comm))
                    .collect();
                CommittedPolynomial {
                    chunk_commitments: comms,
                    polynomial: poly,
                }
            })
            .collect())
    }
}

impl<'a, F: PrimeField, PCS: CommitmentScheme> AppendToTranscript
    for CommittedPolynomial<'a, F, PCS>
{
    fn append_to_transcript<ProofTranscript: Transcript>(&self, transcript: &mut ProofTranscript) {
        self.chunk_commitments
            .iter()
            .for_each(|comm| comm.append_to_transcript(transcript))
    }
}

// This is the threshold we employ to split committed polynomials into multiple chunks;
// any polynomial with more variables than this is split into chunks
const DEFAULT_CHUNK_SIZE_THRESHOLD: usize = 20;

lazy_static! {
    pub(crate) static ref CHUNK_SIZE_THRESHOLD: RwLock<Option<usize>> = RwLock::new(None);
}
// This is the maximum number of chunks we allow for each polynomial, to ensure that
// the verifier work doesn't get too intensive. Indeed, the verifier work for each committed
// polynomial is proportional to the number of chunks. Must be a power of 2
const MAX_CHUNKS: usize = 128;

/// Compute the number of chunks a polynomial with `poly_num_vars` variables is split into
/// in order to be committed
fn num_chunks_for_polynomial(poly_num_vars: usize) -> usize {
    let chunk_size_threshold = CHUNK_SIZE_THRESHOLD
        .read_recursive()
        .unwrap_or(DEFAULT_CHUNK_SIZE_THRESHOLD);
    let num_chunks = (1usize << poly_num_vars).div_ceil(1usize << chunk_size_threshold);
    // we need to cap the number of chunks to `MAX_CHUNKS`
    num_chunks.min(MAX_CHUNKS)
}

#[derive(Debug, Serialize, Deserialize)]
/// Struct that contains all the data needed for proving/verifying commitments relating to a model.
pub struct GlobalCommitmentContext<'a, F, PCS>
where
    F: PrimeField,
    PCS: CommitmentScheme,
{
    /// Prover parameters for the [`PolynomialCommitmentScheme`]
    prover_params: PCS::ProverSetup,
    /// Verifier parameters for the [`PolynomialCommitmentScheme`]
    verifier_params: PCS::VerifierSetup,
    /// Commitment to the model static polynomials.
    model_commitments: BTreeMap<CommitmentId, CommittedPolynomial<'a, F, PCS>>,
    /// This is the [`NodeId`] used for tables in this model
    table_node_id: NodeId,
    /// This is the largest number of variables of any of the polynomials in `model_commitment`
    max_model_num_vars: usize,
}

impl<'a, F, PCS> GlobalCommitmentContext<'a, F, PCS>
where
    PCS: CommitmentScheme<Field = F>,
    F: PrimeField + crate::mapped::MappableElement,
{
    /// Make a new [`GlobalCommitmentContext`]
    pub fn new(
        witness_poly_num_vars: usize,
        polys: HashMap<CommitmentId, DensePolynomial<'a, F>>,
        lookup_ctx: &[&Table],
        max_node_id: NodeId,
        srs: &SrsSource,
    ) -> Result<GlobalCommitmentContext<'a, F, PCS>> {
        // Find the maximum size so we can generate params
        let max_num_vars = polys.iter().fold(witness_poly_num_vars, |acc, (_, poly)| {
            acc.max(poly.num_vars())
        });

        let pcs_max_num_vars =
            num_vars_for_chunk(max_num_vars, num_chunks_for_polynomial(max_num_vars));

        debug!("Building PCS params for {pcs_max_num_vars} max variables...");
        let m = Metrics::new();
        let (prover_params, verifier_params) = PCS::srs_setup(srs, pcs_max_num_vars)?;
        debug!("{} PPs & VPs built", m.to_span());

        // Find the maximum node id used in this model so we can pick a unique node id for table related commitments.
        let table_node_id = NodeId::from(max_node_id.0 + 1);

        // First we take all the model polys and sort them by the number of variables they have.
        // Then we do the same for any table commitments but here we set all of them to have `table_node_id`.
        let table_commitments_check = lookup_ctx.iter().any(|table| table.commit_output_column());
        let model_commitments = if !polys.is_empty() || table_commitments_check {
            // Each polynomial is spilled to file backing as it is taken, when policy allows, so
            // the large ones are never all resident on the heap at once.
            let (model_poly_ids, model_polys): (Vec<_>, Vec<PolyBacking<'a, F>>) = polys
                .into_iter()
                .chain(lookup_ctx.iter().filter_map(|table| {
                    table
                        .committed_columns::<F>()
                        .map(|mle| (table_poly_id(table.name()), mle))
                }))
                .map(|(id, poly)| (id, PolyBacking::spilled(poly)))
                .unzip();
            // let (model_comms_map, model_polys) = polys
            // .into_iter()
            // .map(|(poly_id, poly)| (poly.num_vars(), (poly_id, poly)))
            // .chain(lookup_ctx.iter().filter_map(|table_type| {
            // table_type
            // .committed_columns()
            // .map(|mle| (mle.num_vars(), (table_poly_id(table_type.name()), mle)))
            // }))
            // .fold(
            // (BTreeMap::new(), Vec::new()),
            // |(mut map_acc, mut model_polys), (num_vars, (poly_id, mle))| {
            // map_acc
            // .entry(num_vars)
            // .or_insert(Vec::new())
            // .push(poly_id.clone());
            // model_polys.push(PolynomialWithId {
            // id: poly_id,
            // polynomial: mle,
            // });
            // (map_acc, model_polys)
            // },
            // );
            // debug!("{} model_comms_map built", m.to_span());

            // Commit to model_polys
            let m = Metrics::new();
            let model_commitments = CommittedPolynomial::batch_commit(&prover_params, model_polys)
                .context("Model commitment for poly {poly_id}")?
                .into_iter()
                .zip(model_poly_ids)
                .map(|(commitment, poly_id)| (poly_id, commitment))
                .collect();
            debug!("{} model commitments built", m.to_span());
            model_commitments
        } else {
            BTreeMap::new()
        };

        let max_model_num_vars = model_commitments
            .values()
            .map(|poly| poly.polynomial.num_vars())
            .max()
            .unwrap_or(0usize);
        Ok(GlobalCommitmentContext {
            verifier_params,
            prover_params,
            model_commitments,
            table_node_id,
            max_model_num_vars,
        })
    }

    /// Generate a prover/verifier context for the `witness_poly_size` specified as input;
    /// `witness_poly_size` represents the size of the biggest witness polynomial to be
    /// committed to. If no `witness_poly_size` is provided as input, this method generates
    /// the prover/verifier context for `self.max_poly_size()`
    #[allow(dead_code)]
    pub(crate) fn generate_contexts(
        self,
    ) -> Result<(CommitmentProverCtx<'a, F, PCS>, CommitmentVerifierCtx<PCS>)> {
        let GlobalCommitmentContext {
            prover_params,
            verifier_params,
            model_commitments,
            table_node_id,
            max_model_num_vars,
            ..
        } = self;

        let verifier_ctx = CommitmentVerifierCtx {
            verifier_params,
            model_commitments: model_commitments
                .iter()
                .map(|(poly_id, committed_poly)| {
                    (poly_id.clone(), VerifierCommitment::from(committed_poly))
                })
                .collect(),
            table_node_id,
            max_model_num_vars,
        };

        let prover_ctx = CommitmentProverCtx {
            prover_params,
            model_commitments,
            table_node_id,
            max_model_num_vars,
        };

        Ok((prover_ctx, verifier_ctx))
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(bound(
    serialize = "F: ark_serialize::CanonicalSerialize",
    deserialize = "F: ark_serialize::CanonicalDeserialize"
))]
/// Context data for the commitment prover
pub struct CommitmentProverCtx<'a, F, PCS>
where
    F: PrimeField,
    PCS: CommitmentScheme,
{
    /// Prover parameters for the [`PolynomialCommitmentScheme`]
    pub(super) prover_params: PCS::ProverSetup,
    /// Commitment to the model static polynomials.
    pub(super) model_commitments: BTreeMap<CommitmentId, CommittedPolynomial<'a, F, PCS>>,
    /// This is the [`NodeId`] used for tables in this model
    table_node_id: NodeId,
    /// This is the largest number of variables of any of the polynomials in `model_commitment`
    pub(super) max_model_num_vars: usize,
}

impl<'a, F: PrimeField, PCS: CommitmentScheme<Field = F>> CommitmentProverCtx<'a, F, PCS> {
    /// Borrow the evaluations of an already committed model polynomial.
    ///
    /// Layers proving against a static tensor should use this rather than rebuilding the
    /// polynomial from the quantized tensor: the committed copy is already resident for the whole
    /// proving session, so rebuilding it both wastes time and doubles its peak footprint. It also
    /// guarantees the prover operates on exactly the evaluations that were committed.
    pub(crate) fn model_poly(&self, poly_id: &CommitmentId) -> Option<DensePolynomial<'_, F>> {
        self.model_commitments
            .get(poly_id)
            .map(|committed| committed.polynomial())
    }

    /// Helper method to commit to polynomial.
    pub fn commit(
        &self,
        poly: DensePolynomial<'a, F>,
    ) -> anyhow::Result<CommittedPolynomial<'a, F, PCS>> {
        let num_chunks = num_chunks_for_polynomial(poly.num_vars());
        if num_chunks == 1 {
            PCS::commit(&self.prover_params, &poly).map(|(commitment, _)| CommittedPolynomial {
                chunk_commitments: vec![commitment],
                polynomial: poly.into(),
            })
        } else {
            let chunked_poly = poly.as_view_chunks(num_chunks);
            PCS::batch_commit(&self.prover_params, &chunked_poly).map(|chunk_commitments| {
                CommittedPolynomial {
                    chunk_commitments: chunk_commitments
                        .into_iter()
                        .map(|(comm, _)| comm)
                        .collect(),
                    polynomial: poly.into(),
                }
            })
        }
    }

    /// Helper method to commit to a set of polynomials.
    /// It returns one commitment for each polynomial provided as input
    pub fn batch_commit<'b>(
        &self,
        polys: Vec<DensePolynomial<'b, F>>,
    ) -> anyhow::Result<Vec<CommittedPolynomial<'b, F, PCS>>> {
        // Witness polynomials stay on the heap: they are small, short-lived, and the lookup
        // paths need an `Arc` they can share.
        let backings = polys.into_iter().map(PolyBacking::from).collect();
        CommittedPolynomial::batch_commit(&self.prover_params, backings)
    }

    /// Write the commitment context to the transcript
    pub fn write_to_transcript<T: Transcript>(&self, transcript: &mut T) {
        self.model_commitments
            .iter()
            .for_each(|(_, committed_poly)| {
                committed_poly
                    .chunk_commitments
                    .iter()
                    .for_each(|comm| comm.append_to_transcript(transcript))
            })
    }

    pub fn table_node_id(&self) -> NodeId {
        self.table_node_id
    }

    /// Element count of each committed model polynomial, in metadata order.
    #[cfg(test)]
    pub(crate) fn model_poly_lengths(&self) -> Vec<usize> {
        self.model_commitments
            .values()
            .map(|committed| committed.polynomial.evals().len())
            .collect()
    }

    /// Append everything except the polynomial evaluations to `out`, returning the evaluations in
    /// the order their lengths were recorded.
    ///
    /// Saved proving parameters keep the evaluations in a raw, mappable region rather than running
    /// them through bincode, so that loading can map the file instead of decoding gigabytes onto
    /// the heap. The caller writes the returned slices contiguously in this order; only each
    /// polynomial's element count is stored here, which is enough to recompute the offsets.
    ///
    /// Components are appended one at a time rather than as a single struct so that this function
    /// and [`Self::decode_attached`] share one explicit ordering, with no parallel serde types
    /// that could drift apart.
    pub(crate) fn encode_detached(&self, out: &mut Vec<u8>) -> anyhow::Result<Vec<&[F]>> {
        let config = bincode::config::standard();
        let lengths = self
            .model_commitments
            .iter()
            .map(|(id, committed)| {
                (
                    id.clone(),
                    committed.chunk_commitments.clone(),
                    committed.polynomial.evals().len() as u64,
                )
            })
            .collect::<Vec<_>>();

        out.extend(bincode::serde::encode_to_vec(&self.prover_params, config)?);
        out.extend(bincode::serde::encode_to_vec(&lengths, config)?);
        out.extend(bincode::serde::encode_to_vec(self.table_node_id, config)?);
        out.extend(bincode::serde::encode_to_vec(
            self.max_model_num_vars,
            config,
        )?);

        Ok(self
            .model_commitments
            .values()
            .map(|committed| committed.polynomial.evals())
            .collect())
    }

    /// Decode metadata written by [`Self::encode_detached`], attaching evaluations as views into
    /// `map` starting at `raw_start`.
    ///
    /// Returns the context and the number of bytes consumed from `buf`.
    pub(crate) fn decode_attached(
        buf: &[u8],
        map: std::sync::Arc<memmap2::Mmap>,
        raw_start: usize,
    ) -> anyhow::Result<(Self, usize)>
    where
        F: crate::mapped::MappableElement,
    {
        let config = bincode::config::standard();
        let mut at = 0usize;

        let (prover_params, n): (PCS::ProverSetup, _) =
            bincode::serde::decode_from_slice(&buf[at..], config)?;
        at += n;
        #[allow(clippy::type_complexity)]
        let (lengths, n): (Vec<(CommitmentId, Vec<PCS::Commitment>, u64)>, _) =
            bincode::serde::decode_from_slice(&buf[at..], config)?;
        at += n;
        let (table_node_id, n): (NodeId, _) =
            bincode::serde::decode_from_slice(&buf[at..], config)?;
        at += n;
        let (max_model_num_vars, n): (usize, _) =
            bincode::serde::decode_from_slice(&buf[at..], config)?;
        at += n;

        // Offsets follow from the recorded lengths: the evaluations were written contiguously in
        // this order. `MappedVec::new` checks each resulting range, so a corrupt or truncated file
        // produces an error here rather than an unsound view.
        let mut offset = raw_start;
        let mut model_commitments = BTreeMap::new();
        for (id, chunk_commitments, len) in lengths {
            let len = len as usize;
            let mapped = crate::mapped::MappedVec::<F>::new(map.clone(), offset, len)?;
            offset += len * std::mem::size_of::<F>();
            model_commitments.insert(
                id,
                CommittedPolynomial {
                    chunk_commitments,
                    polynomial: PolyBacking::Mapped(std::sync::Arc::new(mapped)),
                },
            );
        }

        Ok((
            Self {
                prover_params,
                model_commitments,
                table_node_id,
                max_model_num_vars,
            },
            at,
        ))
    }
}

/// Context data for the commitment verifier
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct CommitmentVerifierCtx<PCS>
where
    PCS: CommitmentScheme,
{
    /// Verifier parameters for the [`PolynomialCommitmentScheme`]
    pub(super) verifier_params: PCS::VerifierSetup,
    /// Commitment to the model static polynomials.
    pub(super) model_commitments: BTreeMap<CommitmentId, VerifierCommitment<PCS>>,
    /// This is the [`NodeId`] used for tables in this model
    table_node_id: NodeId,
    /// This is the largest number of variables of any of the polynomials in `model_commitment`
    max_model_num_vars: usize,
}

impl<PCS> CommitmentVerifierCtx<PCS>
where
    PCS: CommitmentScheme,
{
    pub fn write_to_transcript<T: Transcript>(&self, transcript: &mut T) {
        self.model_commitments
            .iter()
            .for_each(|(_, commitment)| commitment.append_to_transcript(transcript))
    }

    pub fn table_node_id(&self) -> NodeId {
        self.table_node_id
    }
}

/// Test-only mutator used by `iop::soundness` to corrupt the evaluations the prover opens,
/// while leaving the commitment that was computed from the original data in place.
#[cfg(test)]
impl<'a, F: PrimeField, PCS: CommitmentScheme<Field = F>> CommitmentProverCtx<'a, F, PCS> {
    pub(crate) fn model_commitments_mut(
        &mut self,
    ) -> &mut BTreeMap<CommitmentId, CommittedPolynomial<'a, F, PCS>> {
        &mut self.model_commitments
    }
}

/// Test-only mutator used by `iop::soundness` to point a claim at the wrong commitment.
#[cfg(test)]
impl<PCS: CommitmentScheme> CommitmentVerifierCtx<PCS> {
    pub(crate) fn model_commitments_mut(
        &mut self,
    ) -> &mut BTreeMap<CommitmentId, VerifierCommitment<PCS>> {
        &mut self.model_commitments
    }
}
