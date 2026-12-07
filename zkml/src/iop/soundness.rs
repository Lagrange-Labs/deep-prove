//! Soundness ("negative") tests: take an honest proof, perturb exactly one component, and
//! require that verification rejects it.
//!
//! # Why these exist
//!
//! The suite is otherwise entirely positive-path: it establishes that honest proofs verify, which
//! says nothing about whether the verifier would catch a dishonest one. That gap is not
//! hypothetical -- `ConvCtx::verify_convolution` discards every one of the six subclaims returned
//! by `IOPVerifierState::verify`, so its sumcheck results are never tied back to the claims they
//! are supposed to bind, and the whole suite still passes. See
//! [`tampered_convolution_claim_is_rejected`].
//!
//! # Choosing what to perturb
//!
//! A negative test is only meaningful if it fails when one *specific* check is removed. Two traps
//! make that harder than it looks:
//!
//! 1. Perturbing a value that is folded into the Fiat-Shamir transcript changes every later
//!    challenge, so the proof collapses for an unrelated reason and the test passes while proving
//!    nothing about the check it was aimed at.
//! 2. Perturbing a value that the verifier *derives* something else from (rather than checks) can
//!    be caught downstream by claim chaining, which again says nothing about the intended check.
//!
//! Each test below therefore perturbs a value the verifier compares locally, and names the
//! obligation it is pinning. `compute_claim` evaluates the IO tensor without appending it to the
//! transcript, so the IO tests isolate the claim comparison cleanly; the opening-eval test is
//! caught by the `calc_eval == subclaim.expected_evaluation` check inside
//! `claims_batching_sumcheck`.
//!
//! # Which tests are real regression gates
//!
//! Established by mutation testing -- disabling a verifier check and confirming the test turns
//! red. Worth knowing, because a test that merely "passes" here may be catching the tamper via
//! Fiat-Shamir rather than via the obligation it names:
//!
//! - [`tampered_input_is_rejected`] **pins** `verify_input_claim`: stubbing that call out makes
//!   this test fail.
//! - [`corrupted_committed_polynomial_is_rejected`] **pins** the commitment opening: skipping
//!   `commit_verifier.verify` makes it fail. This is the strongest gate here, and the one that
//!   covers "the prover opened something other than what was committed".
//! - [`tampered_opening_eval_is_rejected`] is also caught by the commitment opening, but it does
//!   **not** pin `calc_eval == subclaim.expected_evaluation` inside `claims_batching_sumcheck`:
//!   disabling that comparison alone leaves the test green, because `sumcheck_evals` feeds the
//!   transcript before the opening challenges are drawn. Treat it as covering the opening, not
//!   that specific comparison.
//! - [`swapped_model_commitments_are_rejected`] exercises commitment binding through
//!   `PCS::combine_commitments` / `PCS::verify`, which live in `dp_crypto` and so were not
//!   mutated here.
//!
//! When adding a case, mutate the check it targets and confirm the test fails. Otherwise it is
//! decoration.
//!
//! # What these do NOT cover
//!
//! `ConvCtx::verify_convolution` calls `IOPVerifierState::verify` six times and discards every
//! returned subclaim, so convolution sumchecks are never tied back to the values they are meant
//! to bind. That cannot be demonstrated by tampering with a single scalar:
//!
//! - the scalars that feed a sumcheck's `claimed_sum` are caught inside
//!   `check_and_generate_subclaim`, which checks `evaluations[0] + evaluations[1] == asserted_sum`
//!   for round 0;
//! - the scalars that are not (`fft_claims[0]`, for instance) are used to *construct* the layer's
//!   returned claim, so tampering is caught by claim chaining instead.
//!
//! Exposing the discarded-subclaim gap requires synthesising a self-consistent sumcheck transcript
//! for a false statement -- which is exactly what a malicious prover would do, and what the
//! missing `expected_evaluation` check would reject. That is a larger construction and is left for
//! the fix to that bug; an `#[ignore]`d single-tamper test was tried here and passed for the wrong
//! reason, so it was removed rather than left as false reassurance.

use std::panic::{AssertUnwindSafe, catch_unwind};

use ark_ff::Field;
use itertools::Itertools;

use crate::{
    SerializableField, Tensor,
    layers::{Layer, einsum::EinSum},
    model::{
        Model,
        test::{
            ProvenModel, prove_quantized_model_parts, prove_quantized_model_parts_with,
            quantize_model,
        },
    },
    poly_commit::context::PolyBacking,
    rng_from_env_or_random,
    tensor::KeyedTensor,
    testing::Pcs,
    verify,
};
use ark_std::rand::Rng;
use dp_crypto::{arkyper::transcript::blake3::Blake3Transcript, poly::dense::DensePolynomial};
use tenstore::GenStore;

type F = crate::curve::F;
type T = Blake3Transcript;

/// Require that `verify` rejects, reporting which obligation went unchecked if it does not.
///
/// A caught panic counts as rejection because the sumcheck verifier aborts instead of returning;
/// the panic hook is muted so a passing test does not dump a backtrace.
fn assert_rejected(obligation: &str, f: impl FnOnce() -> anyhow::Result<()>) {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let outcome = catch_unwind(AssertUnwindSafe(f));
    std::panic::set_hook(previous);

    match outcome {
        // Rejected, either by an error or by the sumcheck verifier aborting.
        Err(_) | Ok(Err(_)) => {}
        Ok(Ok(())) => panic!(
            "a tampered proof was ACCEPTED, so this obligation is not being checked: {obligation}"
        ),
    }
}

/// Prove a small dense model, returning the proof without verifying it.
///
/// Deliberately tiny: these tests care about which checks run, not about scale, and every case
/// pays for one proving run.
fn proven_dense_model() -> ProvenModel {
    let (model, input) = dense_model();
    let mut store = GenStore::default();
    let (quantized, quantized_inputs) =
        quantize_model(model, vec![input.clone()], Some(vec![input]), &mut store).unwrap();
    prove_quantized_model_parts(quantized, quantized_inputs, &mut store).unwrap()
}

/// A minimal dense model and a matching input.
fn dense_model() -> (Model<f32>, Tensor<f32>) {
    let (rows, cols) = (8usize, 8usize);
    let mut rng = rng_from_env_or_random();

    let weight_data = (0..rows * cols).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let bias_data = (0..rows).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let input_data: Vec<f32> = (0..cols).map(|_| rng.gen_range(-1.0..1.0)).collect();

    let weight = KeyedTensor::new(
        "W".to_string(),
        Tensor::new(vec![rows, cols].into(), weight_data).unwrap(),
    );
    let bias = KeyedTensor::new(
        "BIAS".to_string(),
        Tensor::new(vec![rows].into(), bias_data).unwrap(),
    );
    let dense = EinSum::<f32>::new(
        "I(j)@W(ij)->O(i)+BIAS(i)".to_string(),
        vec![Some(weight.into())],
        vec![Some(bias.into())],
    )
    .unwrap();

    let input = Tensor::new(vec![cols].into(), input_data).unwrap();
    let mut model = Model::new_from_input_shapes(vec![input.shape().clone()]);
    model
        .add_consecutive_layer(Layer::EinSum(dense), None)
        .unwrap();
    model.automatic_output_labelling().unwrap();

    (model, input)
}

/// As [`proven_dense_model`], but `tamper` runs against the prover context between committing and
/// proving.
fn proven_dense_model_tampering(
    tamper: impl FnOnce(&mut crate::iop::context::ProverContext<'_, F, Pcs>),
) -> ProvenModel {
    let (model, input) = dense_model();
    let mut store = GenStore::default();
    let (quantized, quantized_inputs) =
        quantize_model(model, vec![input.clone()], Some(vec![input]), &mut store).unwrap();
    prove_quantized_model_parts_with(quantized, quantized_inputs, &mut store, tamper).unwrap()
}

/// Add one to a single entry of a tensor of field elements, preserving both shapes.
fn perturb_first_entry(tensor: &Tensor<SerializableField<F>>) -> Tensor<SerializableField<F>> {
    let mut data = tensor.data().to_vec();
    assert!(!data.is_empty(), "cannot perturb an empty tensor");
    data[0] = SerializableField::from(*data[0] + F::ONE);
    Tensor::new_with_unpadded_shape(
        tensor.shape().clone(),
        tensor.unpadded_shape().clone(),
        data,
    )
    .unwrap()
}

/// The proof must be bound to the output it claims. Verifying against a different output has to
/// fail, otherwise a prover could reuse one proof to attest to any result.
#[test]
fn tampered_output_is_rejected() {
    let ProvenModel {
        verifier_ctx,
        proof,
        mut io,
        ..
    } = proven_dense_model();

    io.output[0] = perturb_first_entry(&io.output[0]);

    assert_rejected("the proof is bound to the claimed model output", || {
        verify::<_, T, Pcs>(&verifier_ctx, proof, io)
    });
}

/// Likewise for the input: a proof of inference on one input must not verify against another.
#[test]
fn tampered_input_is_rejected() {
    let ProvenModel {
        verifier_ctx,
        proof,
        mut io,
        ..
    } = proven_dense_model();

    io.input[0] = perturb_first_entry(&io.input[0]);

    assert_rejected("the proof is bound to the claimed model input", || {
        verify::<_, T, Pcs>(&verifier_ctx, proof, io)
    });
}

/// The evaluations the opening proof claims for the committed polynomials are checked against the
/// batching sumcheck. Perturbing one must break that tie.
#[test]
fn tampered_opening_eval_is_rejected() {
    let ProvenModel {
        verifier_ctx,
        mut proof,
        io,
        ..
    } = proven_dense_model();

    let evals = proof.chunk_proofs_mut()[0]
        .commit_mut()
        .sumcheck_evals_mut();
    assert!(
        !evals.is_empty(),
        "expected at least one claimed evaluation in the opening proof"
    );
    evals[0] += F::ONE;

    assert_rejected(
        "claimed polynomial evaluations are tied to the batching sumcheck",
        || verify::<_, T, Pcs>(&verifier_ctx, proof, io),
    );
}

/// Each claim must be opened against *its own* committed polynomial. Pointing two claims at each
/// other's commitments has to fail -- this is the obligation that any change to how committed
/// polynomials reach the opening (for instance moving their storage off the heap) could silently
/// weaken.
#[test]
fn swapped_model_commitments_are_rejected() {
    let ProvenModel {
        mut verifier_ctx,
        proof,
        io,
        ..
    } = proven_dense_model();

    {
        let commitments = verifier_ctx.commitment_ctx.model_commitments_mut();
        let ids = commitments.keys().cloned().collect_vec();
        assert!(
            ids.len() >= 2,
            "need at least two committed polynomials to swap, found {}",
            ids.len()
        );
        let first = commitments[&ids[0]].clone();
        let second = commitments[&ids[1]].clone();
        commitments.insert(ids[0].clone(), second);
        commitments.insert(ids[1].clone(), first);
    }

    assert_rejected(
        "each claim is opened against the commitment of its own polynomial",
        || verify::<_, T, Pcs>(&verifier_ctx, proof, io),
    );
}

/// The evaluations the prover opens must be the ones that were committed.
///
/// This corrupts a committed polynomial in the *prover's* context after the commitment has been
/// computed, so the prover opens against altered data while the verifier still holds the
/// commitment derived from the original. Rejection is what ties a commitment to the bytes behind
/// it.
///
/// This is the obligation most at risk from changing where committed polynomials are stored: a
/// wrong offset, a stale mapping or a length mix-up would all surface here, and nowhere else in
/// the suite.
#[test]
fn corrupted_committed_polynomial_is_rejected() {
    let ProvenModel {
        verifier_ctx,
        proof,
        io,
        ..
    } = proven_dense_model_tampering(|prover_ctx| {
        let commitments = prover_ctx.commitment_ctx.model_commitments_mut();
        let id = commitments
            .keys()
            .next()
            .cloned()
            .expect("the dense model commits at least one polynomial");
        let committed = commitments.get_mut(&id).unwrap();

        // Flip one evaluation, leaving `chunk_commitments` (computed from the original data)
        // untouched.
        let mut evals = committed.polynomial().evals();
        evals[0] += F::ONE;
        committed.polynomial = PolyBacking::Heap(std::sync::Arc::new(DensePolynomial::new(evals)));
    });

    assert_rejected(
        "the opened evaluations are the ones that were committed",
        || verify::<_, T, Pcs>(&verifier_ctx, proof, io),
    );
}

/// Guard against the harness passing vacuously: an untouched proof must still verify. If this
/// fails, every test above is meaningless regardless of whether it passes.
#[test]
fn honest_proof_is_accepted() {
    let ProvenModel {
        verifier_ctx,
        proof,
        io,
        ..
    } = proven_dense_model();
    verify::<_, T, Pcs>(&verifier_ctx, proof, io).expect("an honest proof must verify");
}
