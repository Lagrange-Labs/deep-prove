//! This module implements the proving and verifying of a hadamard product
//! as v[i] = v1[i] * v2[i]
//! It can not be integrated as a single layer in the model, but rather it's a
//! a module that can be used within other layers. FOr example it is used within
//! convolution.

use anyhow::{Result, ensure};
use ark_ff::PrimeField;
use dp_crypto::{
    Expression, IntoMLE,
    arkyper::transcript::Transcript,
    poly::eq::evals,
    structs::{IOPProof, IOPProverState, IOPVerifierState},
    util::optimal_sumcheck_threads,
    virtual_poly::VPAuxInfo,
    virtual_polys::VirtualPolynomialsBuilder,
};
use either::Either;
use serde::{Deserialize, Serialize};

use crate::{Claim, Element, Tensor};

pub struct HadamardCtx<F: PrimeField> {
    sumcheck_aux: VPAuxInfo<F>,
}

impl<F: PrimeField> HadamardCtx<F> {
    pub fn new(v1: &Tensor<Element>, v2: &Tensor<Element>) -> Self {
        assert_eq!(v1.shape(), v2.shape());
        let num_vars = if v1.data().len().is_power_of_two() {
            v1.data().len().ilog2() as usize
        } else {
            v1.data().len().next_power_of_two().ilog2() as usize
        };
        Self {
            sumcheck_aux: crate::util::from_mle_list_dimensions(&[vec![
                // v1, v2, beta
                num_vars, num_vars, num_vars,
            ]]),
        }
    }
    pub fn from_len(vector_len: usize) -> Self {
        let num_vars = vector_len.next_power_of_two().ilog2() as usize;
        Self {
            // v1, v2, beta
            sumcheck_aux: crate::util::from_mle_list_dimensions(&[vec![
                num_vars, num_vars, num_vars,
            ]]),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
#[serde(bound(
    serialize = "F: ark_serialize::CanonicalSerialize",
    deserialize = "F: ark_serialize::CanonicalDeserialize"
))]
pub struct HadamardProof<F: PrimeField> {
    sumcheck: IOPProof<F>,
    #[serde(with = "dp_crypto::serialization")]
    individual_claim: Vec<F>,
    #[serde(with = "dp_crypto::serialization")]
    point: Vec<F>,
}

impl<F: PrimeField> HadamardProof<F> {
    #[allow(unused)]
    pub fn random_point(&self) -> &[F] {
        &self.point
    }
    #[allow(unused)]
    pub fn v1_eval(&self) -> F {
        self.individual_claim[0]
    }
    #[allow(unused)]
    pub fn v2_eval(&self) -> F {
        self.individual_claim[1]
    }
}

// - v1, the two input vectors
// - v3 = v1 ° v2, the output vector
// - the last claim on the output vector v3(r) = y
// .  - remember the proving is done backwards
// - We want to prove that $\sum_i v_1(i) * v_2(i) * eq(r,i) = y = v_3(r)$
// - This output one point to evaluate on v1 and v2 and eq.
// NOTE: output claim MUST be valid on v3 but v3 is never computed on this method !
// In the conv application:
//   - v1 is the output of the conv
// . - v2 clearing garbage tensor. the verifier can evaluate v2 and eq easily
//   - the v1 claim is now passed to the previous layer (we prove in reverse)
#[allow(unused)]
pub fn prove<F: PrimeField, T: Transcript>(
    transcript: &mut T,
    output_claim: &Claim<F>,
    v1: &Tensor<Element>,
    v2: &Tensor<Element>,
) -> HadamardProof<F> {
    assert_eq!(output_claim.point.len(), v1.data().len().ilog2() as usize);
    assert_eq!(output_claim.point.len(), v2.data().len().ilog2() as usize);
    assert!(v1.shape().iter().all(|x| x.is_power_of_two()));
    assert!(v2.shape().iter().all(|x| x.is_power_of_two()));
    let beta_poly = evals(&output_claim.point).into_mle();
    let v1_mle = v1.to_field_mle::<F>();
    let v2_mle = v2.to_field_mle::<F>();
    let num_vars = beta_poly.num_vars();
    let num_threads = optimal_sumcheck_threads(num_vars);
    let mut expr_builder = VirtualPolynomialsBuilder::<F>::new(num_threads, num_vars);
    let expr = [&v1_mle, &v2_mle, &beta_poly]
        .iter()
        .fold(Expression::Constant(F::ONE), |acc, p| {
            acc * expr_builder.lift(Either::Left(p))
        });
    let virtual_poly = expr_builder.to_virtual_polys(&[expr], &[]);
    let (proof, state) = IOPProverState::<F>::prove(virtual_poly, transcript);

    debug_assert!({
        let computed_eval = proof.extract_sum();
        let given_eval = output_claim.eval;
        computed_eval == given_eval
    });
    HadamardProof {
        sumcheck: proof,
        individual_claim: state
            .get_mle_flatten_final_evaluations()
            .into_iter()
            .take(2)
            .collect(),
        point: state.collect_raw_challenges(),
    }
}

#[allow(unused)]
pub fn verify<F: PrimeField, T: Transcript>(
    ctx: &HadamardCtx<F>,
    transcript: &mut T,
    proof: &HadamardProof<F>,
    output_claim: &Claim<F>,
    expected_v2_eval: F,
) -> Result<Claim<F>> {
    let subclaim = IOPVerifierState::<F>::verify(
        output_claim.eval,
        &proof.sumcheck,
        &ctx.sumcheck_aux,
        transcript,
    );
    // !ToDo!: closed formula for beta evaluation
    let beta = evals(&output_claim.point).into_mle();
    let beta_eval = beta.evaluate(&proof.point)?;
    // [v1,v2,beta]
    ensure!(
        expected_v2_eval == proof.v2_eval(),
        "Hadamard verification failed for v2 eval"
    );
    /// Given the evaluations are given outside of the sumcheck proof, by the prover,
    /// we need to verify that they match what the sumcheck have been computed.
    let product = beta_eval * proof.v1_eval() * proof.v2_eval();
    ensure!(
        product == subclaim.expected_evaluation,
        "Hadamard verification failed for product eval"
    );
    Ok(Claim::new(proof.point.clone(), proof.v1_eval()))
}

#[cfg(test)]
mod test {

    use super::*;
    use crate::{default_transcript, testing::random_field_vector};

    type F = crate::curve::F;

    #[test]
    fn test_hadamard_proving() {
        let mut transcript = default_transcript();
        let n: usize = 10;
        let v1 = Tensor::random(&vec![n].into()).pad_next_power_of_two();
        let v2 = Tensor::random(&vec![n].into()).pad_next_power_of_two();
        let r = random_field_vector(n.next_power_of_two().ilog2() as usize);
        let expected_output = v1.mul(&v2);
        let output_mle = expected_output.to_field_mle::<F>();
        let output_eval = output_mle.evaluate(&r).unwrap();
        let output_claim = Claim::new(r, output_eval);
        let proof = prove(
            &mut transcript,
            &output_claim.clone(),
            &v1.clone(),
            &v2.clone(),
        );

        let ctx = HadamardCtx::new(&v1, &v2);
        // NOTE: find closed formula to evaluate it efficiently OR use PCS
        let v2_eval = v2
            .to_field_mle::<F>()
            .evaluate(proof.random_point())
            .unwrap();
        // NOTE: this has to be done by the component integrating the hadamard logic
        // normally by verifying this input claim via another sumcheck.
        let input_claim = verify(
            &ctx,
            &mut default_transcript(),
            &proof,
            &output_claim,
            v2_eval,
        )
        .unwrap();
        let expected_v1_eval = v1.to_field_mle::<F>().evaluate(&input_claim.point).unwrap();
        assert_eq!(expected_v1_eval, input_claim.eval);
    }
}
