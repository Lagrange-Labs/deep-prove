//! Internal methods for quantising an [`EinSum`] layer's weights and biases.

use crate::{
    ScalingFactor,
    layers::{provable::QuantizeOutput, requant::Requant},
    quantization::{self, Quantize, bias_scaling, model_scaling_factor_from_tensor_and_bias},
};

use super::*;

use dp_crypto::util::ceil_log2;
use itertools::izip;

impl EinSum<f32> {
    pub(crate) fn quantise(
        self,
        input_scaling_factors: &[ScalingFactor],
        output_scaling_factors: &[ScalingFactor],
        unpadded_input_shapes: &[Shape],
    ) -> Result<QuantizeOutput<EinSum<Element>>> {
        // Check that the number of output scaling factors agrees with the number of outputs
        let output_count = self.mapping.output_count();
        ensure!(
            output_scaling_factors.len() == output_count,
            "Number of output scaling factors ({}) does not match number of outputs in equation {} (expected: {} outputs)",
            output_scaling_factors.len(),
            self.equation,
            output_count
        );

        // The first input scaling factor and unpadded_input_shape are for the LHS input
        let mut input_scalings_iter = input_scaling_factors.iter();
        let mut unpadded_input_shapes_iter = unpadded_input_shapes.iter();
        let lhs_input_scaling = *input_scalings_iter
            .next()
            .ok_or(anyhow!("Missing LHS input scaling factor"))?;
        let lhs_unpadded_shape = unpadded_input_shapes_iter
            .next()
            .ok_or(anyhow!("Missing LHS unpadded input shape"))?;

        let mut full_shapes = self
            .constant_tensors
            .iter()
            .map(|t| {
                if let Some(tensor) = t {
                    Ok(tensor.shape().clone())
                } else {
                    // This is an input tensor, so we take the shape from the unpadded input shapes
                    unpadded_input_shapes_iter.next().cloned().ok_or(anyhow!(
                        "Missing unpadded input shape for einsum input tensor"
                    ))
                }
            })
            .collect::<Result<Vec<Shape>>>()?;
        full_shapes.insert(0, lhs_unpadded_shape.clone());

        // Calculates the amount of bits the contraction will add to the output values
        let contracted_size = self.mapping.axes_sizes(&full_shapes)?[AxisType::Contracted];
        let contraction_bits = ceil_log2(contracted_size);
        let lhs_bit_size = lhs_input_scaling.bit_size();

        // Now we can iterate through the rhs (that are either constant tensors or inputs) and calculate the requant info for each
        let (requants, quant_weights, quant_biases, output_scaling_factors) = izip!(
            0..,
            self.constant_tensors.iter(),
            self.biases.iter(),
            output_scaling_factors.iter()
        )
        .try_fold(
            (vec![], vec![], vec![], vec![]),
            |(mut requants, mut weight, mut bias, mut output_scalings),
             (output_index, weight_opt, bias_opt, output_scaling)| {
                let intermediate_bit_size = if bias_opt.is_some() {
                    lhs_bit_size + *quantization::BIT_LEN + contraction_bits + 1 // If we have a bias we need an extra bit for the addition
                } else {
                    lhs_bit_size + *quantization::BIT_LEN + contraction_bits
                };
                if let Some(weight_tensor) = weight_opt {
                    let weight_max_abs = weight_tensor.max_abs()?;

                    let (weight_scaling, bias_scaling) = model_scaling_factor_from_tensor_and_bias(
                        &lhs_input_scaling,
                        weight_max_abs,
                        intermediate_bit_size - 1,
                    );
                    // `intermediate_bit_size` above budgets exactly `BIT_LEN` bits for the weight,
                    // unlike the LHS and the non-constant RHS which contribute their scaling's real
                    // `bit_size()`. That holds only because `model_scaling_factor_from_tensor_and_bias`
                    // always picks the default quantized domain. Anything wider (an `Embeddings`
                    // scaling, say, which uses a 24-bit domain) would silently understate the
                    // accumulator width and mis-size the requant and range-check decompositions, so
                    // the coupling is asserted rather than left implicit.
                    ensure!(
                        weight_scaling.bit_size() <= *quantization::BIT_LEN,
                        "einsum weight scaling occupies {} bits, but intermediate_bit_size budgets \
                         only BIT_LEN = {}; widen that computation before using a wider domain",
                        weight_scaling.bit_size(),
                        *quantization::BIT_LEN,
                    );
                    let quantized_weight = weight_tensor.quantize(&weight_scaling);
                    let quantized_bias = bias_opt.as_ref().map(|bias| bias.quantize(&bias_scaling));
                    // If this output is to be requantised we include a requantisation step after evaluation
                    if self.requantise_output(output_index) {
                        let requant = Requant::from_scaling_factors(
                            lhs_input_scaling,
                            weight_scaling,
                            *output_scaling,
                            intermediate_bit_size,
                        );

                        requants.push((output_index, requant));
                        output_scalings.push(*output_scaling);
                    } else {
                        // Otherwise we return no requant step and calculate the output scaling factor accordingly
                        let output_max = output_scaling.max();
                        let output_min = output_scaling.min();
                        let quantised_min: Element = -1 << (intermediate_bit_size - 1);
                        let quantised_max: Element = (1 << (intermediate_bit_size - 1)) - 1;
                        let updated_scaling = ScalingFactor::from_parts(
                            output_max,
                            output_min,
                            bias_scaling.scale(),
                            (quantised_min, quantised_max),
                        );
                        output_scalings.push(updated_scaling);
                    }
                    weight.push(Some(quantized_weight));
                    bias.push(quantized_bias);
                } else {
                    // In this case we need the next input_scaling
                    let rhs_input_scaling = *input_scalings_iter
                        .next()
                        .expect("Missing input scaling factor for einsum input tensor");

                    let rhs_bit_size = rhs_input_scaling.bit_size();
                    let intermediate_bit_size = if bias_opt.is_some() {
                        lhs_bit_size + rhs_bit_size + contraction_bits + 2 // If we have a bias we need an extra bit for the addition
                    } else {
                        lhs_bit_size + rhs_bit_size + contraction_bits + 1
                    };
                    let bias_scaling = bias_scaling(
                        &lhs_input_scaling,
                        &rhs_input_scaling,
                        intermediate_bit_size - 1,
                    );
                    let quantized_bias = bias_opt.as_ref().map(|bias| bias.quantize(&bias_scaling));
                    // If this output is to be requantised we include a requantisation step after evaluation
                    if self.requantise_output(output_index) {
                        let requant = Requant::from_scaling_factors(
                            lhs_input_scaling,
                            rhs_input_scaling,
                            *output_scaling,
                            intermediate_bit_size,
                        );
                        requants.push((output_index, requant));
                        output_scalings.push(*output_scaling);
                    } else {
                        // Otherwise we return no requant step and calculate the output scaling factor accordingly
                        let output_max = output_scaling.max();
                        let output_min = output_scaling.min();
                        let quantised_min: Element = -1 << (intermediate_bit_size - 1);
                        let quantised_max: Element = (1 << (intermediate_bit_size - 1)) - 1;
                        let updated_scaling = ScalingFactor::from_parts(
                            output_max,
                            output_min,
                            bias_scaling.scale(),
                            (quantised_min, quantised_max),
                        );
                        output_scalings.push(updated_scaling);
                    }
                    weight.push(None);
                    bias.push(quantized_bias);
                }
                Result::<(
                    Vec<(usize, Requant)>,
                    Vec<Option<TensorHandle<Element>>>,
                    Vec<Option<TensorHandle<Element>>>,
                    Vec<ScalingFactor>,
                )>::Ok((requants, weight, bias, output_scalings))
            },
        )?;

        let caches = self
            .caches
            .into_iter()
            .map(|opt_cache| {
                opt_cache.map(|cache| {
                    let mut cache = cache.lock().unwrap();
                    cache.reset();
                    let (rank, concatenation_dim) = cache.cache_info();
                    Arc::new(Mutex::new(ConcatenationCache::<Element>::new(
                        rank,
                        concatenation_dim,
                    )))
                })
            })
            .collect::<Vec<_>>();

        let quantized_op = EinSum {
            equation: self.equation,
            name: self.name,
            mapping: self.mapping,
            evaluation_info: self.evaluation_info,
            constant_tensors: quant_weights,
            constant_unpadded_shapes: self.constant_unpadded_shapes,
            biases: quant_biases,
            bias_unpadded_shapes: self.bias_unpadded_shapes,
            caches,
            requantise: self.requantise,
            requantised_outputs: self.requantised_outputs,
        };

        if !requants.is_empty() {
            QuantizeOutput::new(quantized_op, output_scaling_factors).with_port_requants(requants)
        } else {
            Ok(QuantizeOutput::new(quantized_op, output_scaling_factors))
        }
    }
}
