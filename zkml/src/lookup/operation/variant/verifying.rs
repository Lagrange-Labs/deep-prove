//! Methods and functionality called by the verifier during lookup variant operations.

use super::*;

/// Evaluates the row less than polynomial at the given row point for the given unpadded sequence length.
pub(crate) fn evaluate_dim_lt_poly<F: PrimeField>(
    row_point: &[F],
    unpadded_seq_len: usize,
) -> Result<F> {
    let bit_len = ceil_log2(unpadded_seq_len);
    ensure!(
        row_point.len() == bit_len,
        "Row point length {} does not match unpadded seq len log2 {bit_len}",
        row_point.len(),
    );

    let seq_len_bits = to_bit_sequence_le(unpadded_seq_len - 1, bit_len)
        .map(|bit| F::from(bit as u64))
        .collect::<Vec<F>>();
    let row_eval = eval_zeroifier_mle(row_point, &seq_len_bits);
    Ok(row_eval)
}

impl LookupVariant {
    /// Method that given the normalisation lookup verifier evals for a chunk transforms them into evaluations that can be linked to the lookup output.
    pub fn compute_norm_eval<F: PrimeField>(
        &self,
        unpadded_dim_size: usize,
        point: &[F],
        evals: &[F],
    ) -> Result<Vec<F>> {
        // We need the less than evaluation for the dimension so that we can zero out the contribution from the padded portion of the input
        let lt_eval = evaluate_dim_lt_poly(point, unpadded_dim_size)?;

        match self {
            LookupVariant::Softmax {
                normalised_sum_value,
                error_bound,
            } => {
                ensure!(
                    evals.len() == 1,
                    "Expected single eval for softmax normalisation"
                );
                let offset: Element = (1 << SHIFT_CHECK_TABLE_BIT_SIZE) - 1 - (2 * error_bound);
                let offset_field: F = offset.to_field();
                let norm_sum_const: F = (*normalised_sum_value + error_bound).to_field();

                Ok(vec![offset_field + lt_eval * norm_sum_const - evals[0]])
            }

            LookupVariant::Normalisation { .. } => {
                // For each check, the lookups hold the chunks of `u = s - (t - b)` then those of
                // `w = 2b - u` on real rows, and zeros on padding rows (see `norm_check_chunks`).
                // Recombining the chunks gives the evaluations of `u` and `w`, from each of which
                // the evaluation of the checked quantity `s` follows:
                //   s = u + lt * (t - b)   and   s = lt * (t + b) - w.
                // Both must agree: that ties `u + w = 2b` on real rows, so that the range checks
                // on both prove `|s - t| <= b`.
                let checks = self.norm_checks();
                let expected = checks
                    .iter()
                    .map(|(_, bound, _)| 2 * norm_check_chunks(*bound))
                    .sum::<usize>();
                ensure!(
                    evals.len() == expected,
                    "Expected {expected} normalisation evals, found {}",
                    evals.len()
                );
                let chunk_weight: F = ((1u64 << SHIFT_CHECK_TABLE_BIT_SIZE) as Element).to_field();
                let recombine = |chunk_evals: &[F]| {
                    chunk_evals
                        .iter()
                        .rev()
                        .fold(F::ZERO, |acc, eval| acc * chunk_weight + eval)
                };
                let mut evals = evals;
                checks
                    .into_iter()
                    .map(|(target, bound, _)| {
                        let chunks = norm_check_chunks(bound);
                        let (check_evals, rest) = evals.split_at(2 * chunks);
                        evals = rest;
                        let (u_evals, w_evals) = check_evals.split_at(chunks);
                        let lower: F = (target - bound).to_field();
                        let upper: F = (target + bound).to_field();
                        let from_u = recombine(u_evals) + lt_eval * lower;
                        let from_w = lt_eval * upper - recombine(w_evals);
                        ensure!(
                            from_u == from_w,
                            "Normalisation check failed: the two range checks disagree"
                        );
                        Ok(from_u)
                    })
                    .collect()
            }
            LookupVariant::Standard | LookupVariant::GLU => Ok(vec![]),
        }
    }

    /// Method to compute the initial claimed sum for the sumcheck in a lookup operation of this variant.
    pub fn prepare_sumcheck_verification<F: PrimeField>(
        &self,
        logup_claim: &LogUpBatchVerifierClaim<F>,
        last_claim_eval: F,
        shift_evals: &Option<Vec<F>>,
        challenges: &[F],
        chunking_info: &ChunkingInfo,
        unpadded_input_shape: &Shape,
    ) -> Result<F> {
        // First we need to know what size to chunk the logup evals into
        let table = chunking_info.table();
        let rank = unpadded_input_shape.rank();
        let number_of_chunks = unpadded_input_shape[..rank.saturating_sub(2)]
            .iter()
            .product::<usize>();
        let (second_last_dim, last_dim) = if rank >= 2 {
            (
                unpadded_input_shape.dim(rank - 2),
                unpadded_input_shape.dim(rank - 1),
            )
        } else {
            (1, unpadded_input_shape.dim(0))
        };
        let last_dim_vars = ceil_log2(last_dim);
        // This tells us how many non-normalisation lookups are performed per chunk
        let io_lookups_per_chunk =
            chunking_info.total_inputs_per_chunk() + chunking_info.total_outputs_per_chunk();
        // Convert the logup claims into just the evaluations
        let logup_evals = logup_claim
            .output_claims()
            .iter()
            .map(|c| c.evaluation())
            .collect::<Vec<F>>();
        // Split the evaluations into the IO evals and the normalisation evals, the normalisation evals are always at the end
        let (io_evals, norm_evals) = logup_evals.split_at(io_lookups_per_chunk * number_of_chunks);
        let logup_point = logup_claim.point();

        // Check that if we have some shift evals they are the correct length
        if let Some(evals) = shift_evals {
            ensure!(
                evals.len() == number_of_chunks,
                "Shift evals length {} does not match number of chunks {}",
                evals.len(),
                number_of_chunks
            );
        }

        // The sum challenge is always the first challenge
        let sum_challenge = challenges[0];

        izip!(
            0..number_of_chunks,
            io_evals.chunks(io_lookups_per_chunk),
            challenges[1..1 + number_of_chunks].iter()
        )
        .try_fold(
            last_claim_eval,
            |acc, (chunk_idx, chunk_evals, &chunk_challenge)| {
                // The output linking equation is always the first eval in the chunk
                let (shift_check_evals, rest) =
                    chunk_evals.split_at(chunking_info.number_of_shifted_chunks());
                // Split out the value evals
                let (all_value_evals, rest) = rest.split_at(table.num_columns() * chunking_info.number_of_value_chunks());
                let (value_in_evals, value_out_evals) = match table.num_columns() {
                    1 =>  (all_value_evals.to_vec(), all_value_evals.to_vec()), // If we only have one column then all the value evals are input evals and output evals
                    2 => all_value_evals.chunks(2).map(|pair| (pair[0], pair[1])).unzip::<F, F, Vec<F>, Vec<F>>(), // If we have two columns then we split them into input evals and output evals
                    _ => bail!("Unsupported number of table columns: {}", table.num_columns()),
                };

                let ValueExpression { value: _, initial_sum, witness_offset: _, sum_challenge_offset } = ValueExpression::<F>::evaluate(&value_out_evals, sum_challenge, chunking_info);
                let (zeroing_evals, _) = rest
                    .split_at(2 * chunking_info.number_of_zeroing_chunks());
                let (zero_in_evals, zero_out_evals) = zeroing_evals
                    .chunks(2)
                    .map(|pair| (pair[0], pair[1]))
                    .unzip::<F, F, Vec<F>, Vec<F>>();

                // Calculate the sum contribution from this chunk
                let sum_contribution =  zero_out_evals
                        .iter()
                        .fold(
                            (initial_sum, sum_challenge.pow([sum_challenge_offset as u64])),
                            |(acc, challenge), &zero_out_eval| {
                                (acc + zero_out_eval * challenge, challenge * sum_challenge)
                            },
                        )
                        .0;

                // Now we build the initial_claim contribution based on a variety of options
                let mut initial_claim_contribution = sum_contribution;
                // First add the norm evals if needed
                if !norm_evals.is_empty() {
                    let norm_challenge = *challenges.get(1 + number_of_chunks).ok_or(anyhow!(
                        "Not enough challenges supplied for normalisation evals"
                    ))?;

                    let norm_evals_per_chunk = self.norm_lookups_per_chunk();
                    // If there are multiple normalisation checks then each type of check is grouped together,
                    // so we have to pull out the ones required for this chunk.
                    let chunk_norm_evals = norm_evals
                        .iter()
                        .skip(chunk_idx)
                        .step_by(number_of_chunks)
                        .take(norm_evals_per_chunk)
                        .copied()
                        .collect::<Vec<F>>();

                    initial_claim_contribution += self
                        .compute_norm_eval(
                            second_last_dim,
                            &logup_point[last_dim_vars..],
                            &chunk_norm_evals,
                        )?
                        .into_iter()
                        .fold((F::ZERO, norm_challenge), |(acc, challenge), eval| {
                            (acc + eval * challenge, challenge * norm_challenge)
                        })
                        .0;
                }
                // If this is the normalisation variant we also need to add the input contribution
                // because in normalisation layers the lookup inputs are calculated via sumcheck.
                if matches!(self, LookupVariant::Normalisation { .. }) {
                    let input_challenge = challenges
                        .get(2 + number_of_chunks)
                        .ok_or(anyhow!("Not enough challenges supplied for shift evals"))?;

                    // Use the chunking info to compute the initial_input eval
                    let mut chunk_input_eval = chunking_info.combine_input_claims(
                        shift_check_evals,
                        &value_in_evals,
                        &zero_in_evals,
                    );
                    // We need to subtract the rounding constant used
                    let rounding_field: F = chunking_info.rounding_constant().to_field();
                    chunk_input_eval -= rounding_field;

                    if let Some(shift_evals) = shift_evals {
                        // Since there is a shift eval we need to subtract the shift from the unpadded portion
                        chunk_input_eval += shift_evals[chunk_idx];
                    }
                    // In this case we don't need to multiply by the fixed point multiplier because that is handled by the sumcheck.
                    initial_claim_contribution += chunk_input_eval * *input_challenge;
                }

                Ok(acc + chunk_challenge * initial_claim_contribution)
            },
        )
    }

    /// Internal method to get the number of normalisation lookups per chunk for this variant.
    pub(crate) fn norm_lookups_per_chunk(&self) -> usize {
        match self {
            LookupVariant::Standard | LookupVariant::GLU => 0,
            LookupVariant::Softmax { .. } => 1,
            // Each check range checks two values, each split in chunks (see `norm_check_chunks`).
            LookupVariant::Normalisation { .. } => self
                .norm_checks()
                .iter()
                .map(|(_, bound, _)| 2 * norm_check_chunks(*bound))
                .sum(),
        }
    }
}
