use anyhow::ensure;
use ark_ff::PrimeField;
use dp_crypto::{Expression, arkyper::CommitmentScheme, structs::IOPProof, util::log2_strict};
use itertools::Itertools;
use rayon::iter::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};
use serde::{Deserialize, Serialize};

use crate::{tensor::CommitmentId, to_bit_sequence_le};

pub mod context;
pub mod prover;
pub mod verifier;

/// Compute the `CommitmentId` employed to identify the constant polynomials
/// associated to the lookup tables
fn table_poly_id(table_name: String) -> CommitmentId {
    format!("table_{table_name}").into()
}

/// Data structure containing all the information about polynomials committed as chunks
/// necessary to build the expression for the opening proof sumcheck
struct ChunkedCommittedPolyInfo<F> {
    // number of chunks the committed polynomial is split into
    num_chunks: usize,
    // number of claims to be aggregated for the committed polynomial
    num_claims: usize,
    // A set of `num_chunks` batching challenges for each of the `num_claims` claims for the committed polynomial
    batching_coefficients: Vec<Vec<F>>,
}

/// A utility trait to be implemented by data structures that operate over committed
/// polynomials that have been split in chunks in order to be committed
trait ChunkedCommitment {
    fn num_chunks(&self) -> usize;

    fn num_vars(&self) -> usize;

    /// Compute the coefficients employed in claims batching sumheck in the opening proof
    /// to reconstruct the claim of a committed polynomial from claims over the chunks of
    /// the committed polynomials. In other words, given a MLE P(x_1,...,x_n) with n variables,
    /// which is committed as M chunks MLEs P_1(x_1,..,x_m),...,P_M(x_1,...,x_m) with m variables each,
    /// this method computes the M coefficients for a claim over a point r=(r_1,...,r_n) such that
    /// P(r_1,...,r_n) = C_1*P_1(r_1,...,r_m)+C_2*P_2(r_1,...r_m)+...+C_M*P_M(r_1,...,r_m).
    /// More specifically, these coefficients corresponds to C_1 = eq(0,r_{m+1}..r_n), C_2 = eq(1, r_{m+1}..r_n),
    /// and so on until C_M=eq(M-1,r_{m+1}..r_n)
    fn batching_coefficients_for_chunks<F: PrimeField>(&self, point: &[F]) -> Vec<F> {
        let num_chunks = self.num_chunks();
        let num_batching_vars = log2_strict(num_chunks);
        let (_, batching_coords) = point.split_at(point.len() - num_batching_vars);
        (0..num_chunks)
            .map(|i| {
                let bits = to_bit_sequence_le(i, num_batching_vars)
                    .map(|b| F::from(b as u64))
                    .collect_vec();
                identity_eval(batching_coords, &bits)
            })
            .collect()
    }

    /// Given a claim over a point r=(r_1,...,r_n) for a polynomial P with `n` variables
    /// committed as `M` chunks MLEs `P_1,...,P_M` of `m` variables each, this method
    /// computes the portion of the point employed to build the `eq` polynomials to be
    /// employed in the opening proof sumcheck for each chunked MLE P_1,...,P_M
    fn eq_point_per_chunk<'a, F: PrimeField>(&self, point: &'a [F]) -> &'a [F] {
        let num_chunks = self.num_chunks();
        let num_batching_vars = log2_strict(num_chunks);
        point.split_at(point.len() - num_batching_vars).0
    }

    fn to_chunked_info<F>(&self, batching_challenges: Vec<Vec<F>>) -> ChunkedCommittedPolyInfo<F> {
        ChunkedCommittedPolyInfo {
            num_chunks: self.num_chunks(),
            num_claims: batching_challenges.len(),
            batching_coefficients: batching_challenges,
        }
    }

    /// Compute the number of variables each chunk of a committed polynomial
    fn num_vars_for_chunk(&self) -> usize {
        num_vars_for_chunk(self.num_vars(), self.num_chunks())
    }
}

/// Compute the number of variables each chunk of a committed polynomial with `poly_num_vars`
/// variables
fn num_vars_for_chunk(poly_num_vars: usize, num_chunks: usize) -> usize {
    poly_num_vars - log2_strict(num_chunks)
}

/// Build the sumcheck expression for the sumcheck employed in the opening proof to batch claims
/// over the committed polynomials. It requires as input the information about the committed polynomials
/// and how they are chunked in order to be committed
fn build_sumcheck_expression<F: PrimeField>(
    chunked_poly_info: Vec<ChunkedCommittedPolyInfo<F>>,
) -> anyhow::Result<Expression<F>> {
    let eq_offset: usize = chunked_poly_info
        .iter()
        .map(|chunked_poly_info| chunked_poly_info.num_chunks)
        .sum();
    // basically, for each pair of (poly, claim), we need to add a term to the sumcheck of the
    // type `challenge*poly*eq_poly(claim.point)`. Given that there might be more than one
    // input claim for each model polynomial, we need to make sure to use the same `poly`
    // for all the terms referring to the same polynomial; instead, the `eq_poly` will be different
    // in each term (even for terms related to the same model polynomial), since it depends on
    // `claim.point`. If a polynomial is split into multiple chunks when committed, we replace the
    // polynomial `poly` in each term with its chunk decomposition for the corresponding claim point:
    // in other words, if a polynomial `P` is split into multiple chunks `P_1, ..., P_M`, the polynomial
    // `poly` is replaced in each term of the expression by `C_1*P_1 + C_2*P_2 + ... + C_M*P_M`,
    // where `C_1,...,C_M` are the coefficients found in `chunked_poly_info` for each claim of
    // the polynomial `P` to be batched
    let (mut terms, mut total_num_terms, mut total_polys) = (vec![], 0, 0);
    for chunked_poly_info in chunked_poly_info {
        for (i, chunk_coeffs) in chunked_poly_info
            .batching_coefficients
            .into_iter()
            .enumerate()
        {
            ensure!(
                chunk_coeffs.len() == chunked_poly_info.num_chunks,
                "Expected {} chunk challenges, found {}",
                chunked_poly_info.num_chunks,
                chunk_coeffs.len()
            );
            let chunk_poly_expr = balanced_sum(
                chunk_coeffs
                    .into_iter()
                    .enumerate()
                    .map(|(chunk_index, coeff)| {
                        Expression::Constant(coeff)
                            * Expression::WitIn((total_polys + chunk_index) as u16)
                    })
                    .collect(),
            );
            terms.push(
                Expression::Challenge(0, total_num_terms + i, F::ONE, F::ZERO)
                    * chunk_poly_expr
                    * Expression::WitIn((total_num_terms + i + eq_offset) as u16),
            );
        }
        total_num_terms += chunked_poly_info.num_claims;
        total_polys += chunked_poly_info.num_chunks;
    }
    Ok(balanced_sum(terms))
}

/// The sum of `terms` as a balanced tree of additions, of depth `⌈log₂ n⌉`. Folding `+` over them
/// instead would build a chain as deep as their number (thousands of claims in the opening proof
/// of a large model), deep enough for the recursive walks over expressions to overflow the stack.
fn balanced_sum<F: PrimeField>(mut terms: Vec<Expression<F>>) -> Expression<F> {
    if terms.is_empty() {
        return Expression::Constant(F::ZERO);
    }
    while terms.len() > 1 {
        let mut pairs = terms.into_iter();
        terms = std::iter::from_fn(|| {
            let left = pairs.next()?;
            Some(match pairs.next() {
                Some(right) => left + right,
                None => left,
            })
        })
        .collect();
    }
    terms.pop().expect("one term left")
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(bound(
    serialize = "F: ark_serialize::CanonicalSerialize",
    deserialize = "F: ark_serialize::CanonicalDeserialize"
))]
pub struct OpeningProof<F: PrimeField, PCS: CommitmentScheme> {
    /// This is the sumcheck proof that is used so that all model polynomials are evaluated at the same point.
    sumcheck_proof: IOPProof<F>,
    #[serde(with = "dp_crypto::serialization")]
    /// This is the list of evals for all the model commitments after the sumcheck.
    sumcheck_evals: Vec<F>,
    /// The opening proof for the commitments FOR the witness polynomials
    pcs_proof: PCS::Proof,
}

/// Test-only mutator used by `iop::soundness` to perturb a claimed evaluation.
#[cfg(test)]
impl<F: PrimeField, PCS: CommitmentScheme> OpeningProof<F, PCS> {
    pub(crate) fn sumcheck_evals_mut(&mut self) -> &mut Vec<F> {
        &mut self.sumcheck_evals
    }
}

pub fn aggregated_rlc<F: PrimeField>(claims: &[F], challenges: &[F]) -> anyhow::Result<F> {
    ensure!(
        claims.len() == challenges.len(),
        "claims length not equal to challenges length {} != {}",
        claims.len(),
        challenges.len()
    );
    Ok(claims
        .par_iter()
        .zip(challenges)
        .fold(|| F::ZERO, |acc, (claim, r)| acc + *claim * *r)
        .reduce(|| F::ZERO, |res, acc| res + acc))
}

/// Compute multilinear identity test between two points: returns 1 if points are equal, 0 if different.
/// Used as equality checker in polynomial commitment verification.
/// Compute Beta(r1,r2) = prod_{i \in [n]}((1-r1[i])(1-r2[i]) + r1[i]r2[i])
/// NOTE: the two vectors don't need to be of equal size. It compute the identity eval on the
/// minimum size between the two vector
pub(crate) fn identity_eval<F: PrimeField>(r1: &[F], r2: &[F]) -> F {
    let max_elem = std::cmp::min(r1.len(), r2.len());
    let v1 = &r1[..max_elem];
    let v2 = &r2[..max_elem];
    v1.iter().zip(v2).fold(F::ONE, |eval, (r1_i, r2_i)| {
        let one = F::ONE;
        eval * (*r1_i * *r2_i + (one - *r1_i) * (one - *r2_i))
    })
}

#[cfg(test)]
mod balanced_sum_tests {
    use super::*;
    use ark_bn254::Fr;

    /// Depth of the tree of additions at the root of `expr`.
    fn sum_depth(expr: &Expression<Fr>) -> usize {
        match expr {
            Expression::Sum(a, b) => 1 + sum_depth(a).max(sum_depth(b)),
            _ => 0,
        }
    }

    /// Monomials of `e`, sorted, as text.
    fn monomials(e: &Expression<Fr>) -> Vec<String> {
        let mut terms = e
            .get_monomial_terms()
            .into_iter()
            .map(|t| t.to_string())
            .collect::<Vec<_>>();
        terms.sort();
        terms
    }

    fn terms(n: usize) -> Vec<Expression<Fr>> {
        (0..n)
            .map(|i| Expression::Constant(Fr::from(i as u64 + 1)) * Expression::WitIn(i as u16))
            .collect()
    }

    #[test]
    fn test_balanced_sum() {
        for n in [0usize, 1, 2, 3, 7, 1000] {
            let terms = terms(n);
            let balanced = balanced_sum(terms.clone());
            let depth = sum_depth(&balanced);
            assert!(
                depth <= n.max(1).next_power_of_two().ilog2() as usize,
                "{n} terms summed {depth} deep"
            );
            // The same polynomial as the sum folded term by term.
            let folded = terms
                .into_iter()
                .fold(Expression::Constant(Fr::from(0u64)), |acc, t| acc + t);
            assert_eq!(monomials(&balanced), monomials(&folded), "{n} terms");
        }
    }

    /// As many terms as TinyLlama's opening proof batches, on a stack where a chain of them would
    /// overflow the expressions' recursive walks.
    #[test]
    fn test_balanced_sum_many_terms_small_stack() {
        const N: usize = 9_773;
        let count = std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(|| {
                let balanced = balanced_sum(terms(N));
                assert!(sum_depth(&balanced) <= 14);
                monomials(&balanced).len()
            })
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(count, N);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};

    use anyhow::anyhow;
    use ark_ff::UniformRand;
    use ark_std::rand::{Rng, rngs::StdRng};
    use dp_crypto::{arkyper::transcript::blake3::Blake3Transcript, poly::dense::DensePolynomial};
    use itertools::Itertools;
    use parking_lot::RwLockUpgradableReadGuard;
    use rstest::rstest;

    use crate::{
        Claim,
        curve::{CurveKind, ProvingCurve},
        lookup::table::Table,
        poly_commit::{
            context::{CHUNK_SIZE_THRESHOLD, GlobalCommitmentContext},
            prover::CommitmentProver,
            verifier::{CommitmentVerifier, VerifierClaim},
        },
        rng_from_env_or_random,
        tensor::CommitmentId,
    };

    #[rstest]
    #[case::no_chunked_committed_polys(false)]
    #[case::chunked_committed_polys(true)]
    fn test_poly_commit(
        #[case] chunked_committed_polys: bool,
        #[values(CurveKind::Bn254, CurveKind::Bls12_381)] curve: CurveKind,
    ) -> anyhow::Result<()> {
        crate::with_curve!(curve, C => poly_commit_on::<C>(chunked_committed_polys))
    }

    fn poly_commit_on<C: ProvingCurve>(chunked_committed_polys: bool) -> anyhow::Result<()> {
        use parking_lot::RwLockWriteGuard;

        let lock = if chunked_committed_polys {
            // Set CHUNK_SIZE_THRESHOLD to 10 to test chunked committed polynomials
            let mut lock = CHUNK_SIZE_THRESHOLD.write();
            lock.replace(10);
            lock
        } else {
            // Set `CHUNK_SIZE_THRESHOLD` to `None` to use the default value
            let mut lock = CHUNK_SIZE_THRESHOLD.write();
            lock.take();
            lock
        };

        // downgrade to read lock on `CHUNK_SIZE_THRESHOLD`
        let read_lock = RwLockWriteGuard::downgrade_to_upgradable(lock);
        let max_witness_num_vars = 14;
        // sample model polynomials
        let mut rng = rng_from_env_or_random();
        let model_polys: HashMap<_, _> = (0..5)
            .map(|i| {
                let num_vars = rng.gen_range(10..16);
                (
                    CommitmentId::from(format!("model_poly_{i}")),
                    DensePolynomial::<C::F>::random(num_vars, &mut rng),
                )
            })
            .collect();

        let max_node_id = 10;

        let lookup_ctx = [Table::new_gelu(1.0, 1.0, 10)];

        let (prover_ctx, verifier_ctx) = GlobalCommitmentContext::<C::F, C::Pcs>::new(
            max_witness_num_vars,
            model_polys.clone(),
            lookup_ctx.iter().collect_vec().as_slice(),
            max_node_id.into(),
            &crate::srs::SrsSource::insecure_for_tests(),
        )?
        .generate_contexts()?;

        let gen_point = |num_vars, rng: &mut StdRng| {
            let mut point = vec![];
            for _ in 0..num_vars {
                point.push(C::F::rand(rng))
            }
            point
        };

        let mut commit_prover = CommitmentProver::<C::F, C::Pcs>::default();

        // compute claims for model polynomials
        let model_claims = model_polys
            .iter()
            .enumerate()
            .map(|(i, (poly_id, poly))| {
                let point = gen_point(poly.num_vars(), &mut rng);
                let eval = poly.evaluate(&point)?;
                let mut claims = vec![(0.into(), Claim::new(point, eval))];
                if i % 2 == 1 {
                    // add another claim
                    let point = gen_point(poly.num_vars(), &mut rng);
                    let eval = poly.evaluate(&point)?;
                    claims.push((1.into(), Claim::new(point, eval)));
                }
                commit_prover.add_common_claims([(poly_id.clone(), claims.clone())].into());
                anyhow::Ok((
                    poly_id.clone(),
                    claims.into_iter().collect::<HashMap<_, _>>(),
                ))
            })
            .collect::<anyhow::Result<HashMap<_, _>>>()?;

        // compute claim for tables
        let table_claims = lookup_ctx
            .iter()
            .filter_map(|table| table.committed_columns::<C::F>().map(|poly| (table, poly)))
            .map(|(table, poly)| {
                let point = gen_point(poly.num_vars(), &mut rng);
                let eval = poly.evaluate(&point)?;
                let claim = Claim::new(point, eval);
                commit_prover.add_table_claim(prover_ctx.table_node_id(), table, claim.clone());
                Ok((table, claim))
            })
            .collect::<anyhow::Result<HashMap<_, _>>>()?;

        // compute witness polynomials and their commitments
        let num_witness_polys = 8;
        let witness_polys = (0..num_witness_polys)
            .map(|_| {
                let num_vars = rng.gen_range(10..max_witness_num_vars);
                DensePolynomial::<C::F>::random(num_vars, &mut rng)
            })
            .collect_vec();

        // compute commitemnts
        let committed_polys = prover_ctx.batch_commit(witness_polys)?;

        // split committed polynomials in different batches, each identified by an incremental node id
        let batch_sizes: [usize; 2] = [2, 3];

        let witness_commitments = committed_polys
            .into_iter()
            .fold(
                (HashMap::new(), 0, 0),
                |(mut witness_commitments, mut node_id, mut current_batch_size), poly| {
                    witness_commitments
                        .entry(node_id.into())
                        .or_insert(vec![])
                        .push(poly);
                    current_batch_size += 1;
                    if current_batch_size == batch_sizes[node_id % batch_sizes.len()] {
                        // the current batch has enough polynomials, so we go to the next batch
                        node_id += 1;
                        current_batch_size = 0;
                    }
                    (witness_commitments, node_id, current_batch_size)
                },
            )
            .0;

        let witness_claims = witness_commitments
            .iter()
            .map(|(node_id, committed_polys)| {
                let claims = committed_polys
                    .iter()
                    .map(|poly| {
                        let view = poly.polynomial();
                        let point = gen_point(view.num_vars(), &mut rng);
                        let eval = view.evaluate(&point)?;
                        let claim = Claim::new(point, eval);
                        Ok(vec![claim])
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?;
                commit_prover.add_witness_claim(*node_id, claims.clone());
                Ok((*node_id, claims))
            })
            .collect::<anyhow::Result<BTreeMap<_, _>>>()?;

        let mut transcript = Blake3Transcript::new(b"commit test");
        let proof = commit_prover.prove(&prover_ctx, &witness_commitments, &mut transcript)?;

        let mut commit_verifier = CommitmentVerifier::<C::F, C::Pcs>::default();

        commit_verifier.add_common_claims(model_claims);

        table_claims.into_iter().for_each(|(table_type, claim)| {
            commit_verifier.add_table_claim(verifier_ctx.table_node_id(), table_type, claim)
        });

        for (node_id, claims) in witness_claims {
            let committed_polys = witness_commitments
                .get(&node_id)
                .ok_or(anyhow!("Commitments not found for node {node_id}"))?;
            let verifier_claims = claims
                .into_iter()
                .zip(committed_polys)
                .map(|(claims, poly)| VerifierClaim {
                    commitment: poly.into(),
                    claims,
                })
                .collect();
            commit_verifier.add_witness_claim(node_id, verifier_claims)
        }

        let mut transcript = Blake3Transcript::new(b"commit test");
        commit_verifier.verify(&verifier_ctx, proof, &mut transcript)?;
        // Write `None` to `CHUNK_SIZE_THRESHOLD`
        RwLockUpgradableReadGuard::upgrade(read_lock).take();
        Ok(())
    }
}
