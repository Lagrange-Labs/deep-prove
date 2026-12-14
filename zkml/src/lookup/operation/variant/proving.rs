//! Methods and functionality called by the prover during lookup variant operations.

use dp_crypto::{
    IntoMLE,
    poly::{dense::DensePolynomial, eq::evals},
};

use crate::to_field;

use super::*;

impl LookupVariant {
    /// Provides the number of times items are looked up in the normalisation range checks lookup for this variant.
    pub fn compute_normalisation_witness_counts(
        &self,
        number_of_chunks: usize,
        output: &Tensor<Element>,
    ) -> Result<Vec<HashMap<Element, u64>>> {
        let unpadded_shape = output.unpadded_shape();
        let chunk_size = unpadded_shape.numel() / number_of_chunks;
        let dim_size = unpadded_shape.dim(-1);
        let unpadded_output = output.reduce_to_shape(unpadded_shape)?;

        match self {
            LookupVariant::Softmax {
                normalised_sum_value,
                error_bound,
            } => {
                // This offset is used to ensure the range check performed constrains that the values are within the specified error bound.
                // The largest diff possible is twice the error bound, so we offset al the values so the lie in the final (2 * error_bound) values of the range check table.
                let offset: Element = (1 << SHIFT_CHECK_TABLE_BIT_SIZE) - 1 - (2 * error_bound);
                let norm_sum_const = normalised_sum_value + error_bound;

                let all_lookups = unpadded_output
                    .data()
                    .chunks(chunk_size)
                    .flat_map(|chunk| {
                        let len = chunk.len() / dim_size;
                        let diff = len.next_power_of_two() - len;

                        chunk
                            .chunks(dim_size)
                            .map(|row| offset + norm_sum_const - row.iter().sum::<Element>())
                            .chain(std::iter::repeat_n(offset, diff))
                            .collect::<Vec<Element>>()
                    })
                    .collect::<Vec<Element>>();

                Ok(vec![count_elements(all_lookups)])
            }

            LookupVariant::Normalisation { .. } => {
                // One count map per check, gathering all the chunks of both of its range checks.
                Ok(self
                    .norm_check_columns(number_of_chunks, output)?
                    .into_iter()
                    .map(|check_columns| {
                        count_elements(check_columns.into_iter().flatten().flatten())
                    })
                    .collect())
            }
            LookupVariant::Standard | LookupVariant::GLU => Ok(vec![]),
        }
    }

    /// Method that computes the extra lookup inputs needed for normalisation variants.
    pub fn compute_extra_lookup_inputs<F: PrimeField>(
        &self,
        number_of_chunks: usize,
        output: &Tensor<Element>,
        constant_challenge: F,
        column_sep_challenge: F,
    ) -> Result<Vec<LogUpInput<F>>> {
        // Check that we have been supplied with output tensor in this case
        let unpadded_shape = output.unpadded_shape();
        let chunk_size = unpadded_shape.numel() / number_of_chunks;
        let dim_size = unpadded_shape.dim(-1);
        let unpadded_output = output.reduce_to_shape(unpadded_shape)?;

        let output_chunks = unpadded_output.data().chunks(chunk_size);
        let shift_check_table = Table::new_shift_check();

        match self {
            LookupVariant::Softmax {
                normalised_sum_value,
                error_bound,
            } => {
                // This offset is used to ensure the range check performed constrains that the values are within the specified error bound.
                // The largest diff possible is twice the error bound, so we offset all the values so they lie in the final (2 * error_bound) values of the range check table.
                let offset: Element = (1 << SHIFT_CHECK_TABLE_BIT_SIZE) - 1 - (2 * error_bound);
                let norm_sum_const = normalised_sum_value + error_bound;
                let column_evals = output_chunks
                    .map(|chunk| {
                        let len = chunk.len() / dim_size;
                        let diff = len.next_power_of_two() - len;

                        let chunk_evals = chunk
                            .chunks(dim_size)
                            .map(|row| offset + norm_sum_const - row.iter().sum::<Element>())
                            .chain(std::iter::repeat_n(offset, diff));
                        to_field::<_, F, _>(chunk_evals)
                    })
                    .collect::<Vec<Vec<F>>>();
                let normalisation_input = LogUpInput::<F>::new_lookup(
                    column_evals,
                    constant_challenge,
                    column_sep_challenge,
                    shift_check_table.num_columns(),
                )?;
                Ok(vec![normalisation_input])
            }

            LookupVariant::Normalisation { .. } => {
                // One lookup per chunk of each range check of each check, every lookup having one
                // column per data chunk. The verifier expects them in this order (see
                // `LookupVariant::compute_norm_eval`).
                self.norm_check_columns(number_of_chunks, output)?
                    .into_iter()
                    .flatten()
                    .map(|columns| {
                        let column_evals = columns
                            .into_iter()
                            .map(|column| column.to_field())
                            .collect::<Vec<Vec<F>>>();
                        LogUpInput::<F>::new_lookup(
                            column_evals,
                            constant_challenge,
                            column_sep_challenge,
                            shift_check_table.num_columns(),
                        )
                    })
                    .collect()
            }
            LookupVariant::Standard | LookupVariant::GLU => Ok(Vec::new()),
        }
    }

    /// The range-checked values of the two-sided checks of a [`LookupVariant::Normalisation`] (see
    /// [`norm_check_chunks`]), indexed as `[check][lookup][data chunk][row]`. Checks come in the
    /// order of [`LookupVariant::norm_checks`]; each has `2 * chunks` lookups, first the chunks of
    /// `u`, then those of `w`. Rows are padded to a power of two with zeros.
    ///
    /// Fails if a row of `output` does not satisfy a check.
    fn norm_check_columns(
        &self,
        number_of_chunks: usize,
        output: &Tensor<Element>,
    ) -> Result<Vec<Vec<Vec<Vec<Element>>>>> {
        let unpadded_shape = output.unpadded_shape();
        let chunk_size = unpadded_shape.numel() / number_of_chunks;
        let dim_size = unpadded_shape.dim(-1);
        let unpadded_output = output.reduce_to_shape(unpadded_shape)?;

        self.norm_checks()
            .into_iter()
            .map(|(target, error_bound, is_sum_of_squares)| {
                let chunks = norm_check_chunks(error_bound);
                // [lookup][data chunk][row]
                let mut columns = vec![vec![]; 2 * chunks];
                for data_chunk in unpadded_output.data().chunks(chunk_size) {
                    let rows = data_chunk.len() / dim_size;
                    let mut lookup_columns = vec![Vec::with_capacity(rows); 2 * chunks];
                    let row_values = data_chunk
                        .chunks(dim_size)
                        .map(|row| {
                            Some(if is_sum_of_squares {
                                row.iter().map(|x| x * x).sum::<Element>()
                            } else {
                                row.iter().sum::<Element>()
                            })
                        })
                        .chain(std::iter::repeat_n(None, rows.next_power_of_two() - rows));
                    for value in row_values {
                        let (u_chunks, w_chunks) =
                            norm_check_row_chunks(value, target, error_bound, chunks)?;
                        for (column, chunk_value) in lookup_columns
                            .iter_mut()
                            .zip(u_chunks.into_iter().chain(w_chunks))
                        {
                            column.push(chunk_value);
                        }
                    }
                    for (all, column) in columns.iter_mut().zip(lookup_columns) {
                        all.push(column);
                    }
                }
                Ok(columns)
            })
            .collect()
    }

    pub(crate) fn build_eq_polys<F: PrimeField>(
        &self,
        last_claim_point: &[F],
        logup_point: &[F],
        final_dim_vars: usize,
    ) -> Vec<DensePolynomial<'_, F>> {
        let output_eq_evals = evals(last_claim_point);
        let logup_eq_evals = evals(logup_point);

        match self {
            LookupVariant::Standard | LookupVariant::GLU => {
                vec![output_eq_evals.into_mle(), logup_eq_evals.into_mle()]
            }
            LookupVariant::Softmax { .. } | LookupVariant::Normalisation { .. } => {
                let normalisation_point = std::iter::repeat_n(
                    F::from(2).inverse().expect("Cannot fail when inverting 2"),
                    final_dim_vars,
                )
                .chain(logup_point[final_dim_vars..].iter().cloned())
                .collect::<Vec<F>>();
                let normalisation_eq_evals = evals(&normalisation_point);
                vec![
                    output_eq_evals.into_mle(),
                    logup_eq_evals.into_mle(),
                    normalisation_eq_evals.into_mle(),
                ]
            }
        }
    }

    /// Flag signalling whether the output tensor is required for computing any of the LogUp witness.
    pub fn requires_output(&self) -> bool {
        matches!(
            self,
            LookupVariant::Softmax { .. } | LookupVariant::Normalisation { .. }
        )
    }
}
