//! LLM quantisation strategy for Deep Prove.

use super::*;
use crate::{
    layers::requant::FIXED_POINT_SCALE,
    lookup::table::SHIFT_CHECK_TABLE_BIT_SIZE,
    parser::llm::{Token, metadata::LLMMetadata},
    quantization::strategy::llm_tracker::{LLMInferenceTracker, LLMTrackerRunner},
};

use dp_crypto::util::ceil_log2;
use serde::{Deserialize, Serialize};

/// Quantization strategy for LLMs: observes the float model's inference over calibration sequences
/// (see [`crate::quantization::calibration`]) and derives each layer's scaling from the ranges seen.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LLMInferenceObserver {
    /// The calibration sequences, all as long as the model's context window. Calibration runs
    /// over each in turn and covers the ranges seen across all.
    representative_sequences: Vec<Vec<Token>>,
    llm_metadata: LLMMetadata,
}

impl LLMInferenceObserver {
    pub fn new(llm_metadata: LLMMetadata, representative_sequences: Vec<Vec<Token>>) -> Self {
        Self {
            representative_sequences,
            llm_metadata,
        }
    }

    /// The calibration sequences, which must be `context_length` tokens long.
    pub fn make_representative_inputs(&self, context_length: usize) -> Result<Vec<Vec<Token>>> {
        ensure!(
            !self.representative_sequences.is_empty(),
            "No calibration sequence"
        );
        ensure!(
            self.representative_sequences
                .iter()
                .all(|s| s.len() == context_length),
            "Calibration sequences must be {context_length} tokens long, the model's context window"
        );
        Ok(self.representative_sequences.clone())
    }
}

impl ScalingStrategy for LLMInferenceObserver {
    type AuxData = LLMInferenceTracker;

    fn quantize(
        &self,
        model: Model<f32>,
        store: &mut GenStore,
    ) -> Result<(Model<Element>, ModelMetadata)> {
        let mut tracker = LLMInferenceTracker::new(self.llm_metadata.clone());

        let unpadded_input_shapes = model.input_shapes();
        let context_length = unpadded_input_shapes[0].numel();
        let input_node_id = model.graph().input_node_id(0)?;
        for representative_input_tokens in self.make_representative_inputs(context_length)? {
            let input_tensor = Tensor::<f32>::new(
                unpadded_input_shapes[0].clone(),
                representative_input_tokens
                    .iter()
                    .map(|t| t.as_tensor_type_param::<f32>())
                    .collect::<Vec<f32>>(),
            )?;

            let handle = TensorHandle::from_tensor(
                input_node_id.output_at(0).to_storage_key(),
                store.clone(),
                input_tensor,
            );

            let runner = BaseRunner::from(store.clone());
            let runner = LLMTrackerRunner {
                inner: runner,
                tracker: &mut tracker,
            };
            #[cfg(test)]
            let runner = SanityCheckRunner { inner: runner };
            let mut runner = HandleLifetimeRunner::new(runner, model.graph());
            model.run_with_runner(&mut runner, vec![handle])?;
            // Clear the caches the run filled (e.g. attention), so the next calibration
            // sequence starts from scratch.
            model.reset();
        }

        // Get the scaling factor of the input
        let num_model_inputs = unpadded_input_shapes.len();
        let input_scaling = (0..num_model_inputs)
            .map(|i| {
                let input_node_id = model.graph().input_node_id(i)?;
                let (input_min, input_max) =
                    tracker.scaling_range(input_node_id.output_at(0)).unwrap();
                Ok(ScalingFactor::from_absolute_max(
                    input_min.abs().max(input_max.abs()),
                    None,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        quantize_model::<LLMInferenceObserver>(model, tracker, input_scaling)
    }

    fn scaling_factors_for_node(
        tracker: &LLMInferenceTracker,
        node_id: NodeId,
        num_outputs: usize,
    ) -> Vec<ScalingFactor> {
        let llm_metadata = tracker.llm_metadata();
        if let Some(positional_id) = llm_metadata.positional
            && positional_id == node_id
        {
            // In this case we want to add every row of the positional embedding matrix to the embedding matrix and find the max value
            let embeddings_max = tracker.calculate_embeddings_max().unwrap();
            // This output starts the residual stream, so it gets the residual domain: a fixed
            // 24 bits would not be a whole number of `BIT_LEN`-bit chunks for the requant after
            // the positional addition when `BIT_LEN` does not divide 24 (e.g. 10 or 16).
            let sf = ScalingFactor::from_absolute_max(embeddings_max, Some(residual_domain()));
            return vec![sf];
        }

        // The attention output and feed-forward down projections: in models with post norms
        // (Gemma 3) they are requantised before the norm, to the residual stream's width so the
        // norm keeps most of their precision. Without a requant this domain is not used.
        if llm_metadata
            .transformers
            .iter()
            .any(|block| block.transformer.final_proj_id == node_id || block.ffn.down_id == node_id)
        {
            return (0..num_outputs)
                .map(|i| {
                    let (min, max) = tracker.scaling_range(node_id.output_at(i)).unwrap();
                    ScalingFactor::from_absolute_max(
                        min.abs().max(max.abs()),
                        Some(residual_domain()),
                    )
                })
                .collect();
        }

        let is_activation = llm_metadata
            .transformers
            .iter()
            .any(|block| block.ffn.activation_id == node_id);
        (0..num_outputs)
            .map(|i| {
                let node_output = node_id.output_at(i);
                let (min, max) = tracker.scaling_range(node_output).unwrap();
                if !tracker.is_add_layer(node_output) {
                    ScalingFactor::from_absolute_max(min.abs().max(max.abs()), None)
                } else if is_activation {
                    let contraction_size = ceil_log2(llm_metadata.config.intermediate_size);
                    let max_bits = 63usize;
                    let available_bits =
                        max_bits - contraction_size - *quantization::BIT_LEN - FIXED_POINT_SCALE;
                    let bit_size = (available_bits - 1).min(SHIFT_CHECK_TABLE_BIT_SIZE);
                    ScalingFactor::from_absolute_max(
                        min.abs().max(max.abs()),
                        Some((-1 << bit_size, (1 << bit_size) - 1)),
                    )
                } else {
                    // In this case we are in an Add layer, so we know its the residual that we wish to keep in higher precision.
                    ScalingFactor::from_absolute_max(
                        min.abs().max(max.abs()),
                        Some(residual_domain()),
                    )
                }
            })
            .collect()
    }

    fn scaling_factor_for_intermediate_data(
        tracker: &LLMInferenceTracker,
        node_id: NodeId,
        data_id: TrackedDataId,
    ) -> ScalingFactor {
        tracker.scaling_factor_for_intermediate_data(node_id, data_id)
    }

    fn name(&self) -> String {
        "LLMInferenceObserver".to_string()
    }
}

/// The domain the residual stream is quantized to: the largest multiple of
/// [`quantization::BIT_LEN`] that is at most 24 bits, so that the requantization after each
/// residual addition range-checks it in whole `BIT_LEN`-bit chunks.
fn residual_domain() -> (Element, Element) {
    let mut multiple = 1usize;
    while (multiple + 1) * *quantization::BIT_LEN <= 24 {
        multiple += 1;
    }
    let bits = multiple * *quantization::BIT_LEN;
    (-1 << (bits - 1), (1 << (bits - 1)) - 1)
}
