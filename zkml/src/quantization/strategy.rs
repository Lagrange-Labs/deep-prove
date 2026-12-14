use super::ScalingFactor;
use crate::{
    Element, Shape, Tensor,
    graph::{Node, NodeId, NodeOutput, PortId},
    layers::provable::{OpInfo, QuantizeOp, TrackedDataId},
    model::{
        BaseRunner, HandleLifetimeRunner, Model, ToStorageKey, TrackerRunner,
        transform::apply_transformations,
    },
    padding::PaddingMode,
    quantization::{self, ModelMetadata, metadata::MetadataBuilder},
    tensor::{TensorHandle, TensorTypeParam, WrappedTensor},
};
use anyhow::{Result, anyhow, ensure};
use average::{Estimate, Max, Min, Quantile, Variance};
use itertools::Itertools;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap},
    ops::Deref,
};
use tenstore::GenStore;
use tracing::{debug, info, warn};

#[cfg(test)]
use crate::model::SanityCheckRunner;

pub mod llm;
pub mod llm_tracker;

/// Trait for quantizing a float-based model into a quantized model. The current implementation
/// simply looks at the absolute maximum value of the model and uses that as the scaling factor
/// to quantize the model, one scaling factor per layer.
pub trait ScalingStrategy: std::fmt::Debug {
    type AuxData: Sized;

    fn quantize(
        &self,
        model: Model<f32>,
        store: &mut GenStore,
    ) -> Result<(Model<Element>, ModelMetadata)>;

    /// Returns the scaling factors for the outputs of the node with the given ID. The number of
    /// outputs is given by the `num_outputs` parameter. The scaling factors are computed based on
    /// the auxiliary data provided.
    fn scaling_factors_for_node(
        data: &Self::AuxData,
        node_id: NodeId,
        num_outputs: usize,
    ) -> Vec<ScalingFactor>;

    fn scaling_factor_for_intermediate_data(
        data: &Self::AuxData,
        node_id: NodeId,
        data_id: TrackedDataId,
    ) -> ScalingFactor;

    fn name(&self) -> String;
}

/// Implementors of [`ScalingStrategy`]
#[derive(Debug, Clone, Copy, derive_more::Display, Serialize, Deserialize)]
pub enum ScalingStrategyKind {
    InferenceObserver,
    AbsoluteMax,
}

/// Quantization strategy that observes the inference of the model with different inputs and uses the
/// min/max values of the output to determine the output scaling factor of each layer that needs
/// requantization afterwards.
#[derive(Debug)]
pub struct InferenceObserver {
    /// A collection of inputs.
    input_samples: Vec<Vec<Vec<f32>>>,
}

impl Default for InferenceObserver {
    fn default() -> Self {
        Self::new()
    }
}

impl InferenceObserver {
    pub fn new_with_representative_input(input_samples: Vec<Vec<Vec<f32>>>) -> Self {
        Self { input_samples }
    }
    pub fn new() -> Self {
        Self {
            input_samples: vec![],
        }
    }
}

impl ScalingStrategy for InferenceObserver {
    type AuxData = InferenceTracker;

    fn name(&self) -> String {
        format!("inference [{},{}]", *quantization::MIN, *quantization::MAX)
    }

    fn quantize(
        &self,
        model: Model<f32>,
        store: &mut GenStore,
    ) -> Result<(Model<Element>, ModelMetadata)> {
        // Alternatively:
        // let tracking_mode = InferenceTrackingMode::Quantiles(0.05, 0.95);
        // let tracking_mode = InferenceTrackingMode::NSigmas(3);
        let tracking_mode = InferenceTrackingMode::MinMax;
        let mut tracker = InferenceTracker::new(tracking_mode);

        let unpadded_input_shapes = model.input_shapes();
        let input_samples: Vec<Vec<Tensor<f32>>> = if self.input_samples.is_empty() {
            warn!("No representative inputs provided, generating random ones");
            (0..10)
                .map(|_| {
                    unpadded_input_shapes
                        .iter()
                        .map(Tensor::random)
                        .collect::<Vec<Tensor<f32>>>()
                })
                .collect::<Vec<Vec<Tensor<f32>>>>()
        } else {
            info!(
                "Using the {} provided representative inputs to quantize model",
                self.input_samples.len()
            );
            self.input_samples
                .clone()
                .into_iter()
                .map(|inputs| {
                    inputs
                        .into_iter()
                        .zip(&unpadded_input_shapes)
                        .map(|(input, unpadded_shape)| Tensor::new(unpadded_shape.clone(), input))
                        .collect::<Result<_, _>>()
                })
                .collect::<Result<_, _>>()?
        };

        // Run model over sample inputs
        for (sample, inputs) in input_samples.into_iter().enumerate() {
            debug!("Running float inference with the {}-th input", sample + 1);

            let input_handles = inputs
                .into_iter()
                .zip(&unpadded_input_shapes)
                .enumerate()
                .map(|(i, (input_tensor, unpadded_shape))| {
                    let input_node_id = model.graph().input_node_id(i)?;
                    let wrapped_tensor = WrappedTensor::try_from(input_tensor)?;
                    let handle = TensorHandle::from_wrapped_tensor_with_unpadded_shape(
                        input_node_id.output_at(0).to_storage_key(),
                        store.clone(),
                        wrapped_tensor,
                        unpadded_shape.clone(),
                    );
                    Ok(handle)
                })
                .collect::<Result<Vec<_>>>()?;

            let runner = BaseRunner::from(store.clone());
            let runner = TrackerRunner {
                inner: runner,
                tracker: &mut tracker,
            };
            #[cfg(test)]
            let runner = SanityCheckRunner { inner: runner };
            let mut runner = HandleLifetimeRunner::new(runner, model.graph());
            model.run_with_runner(&mut runner, input_handles)?;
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
        quantize_model::<InferenceObserver>(model, tracker, input_scaling)
    }

    fn scaling_factors_for_node(
        tracker: &InferenceTracker,
        node_id: NodeId,
        num_outputs: usize,
    ) -> Vec<ScalingFactor> {
        (0..num_outputs)
            .map(|i| {
                let (min, max) = tracker.scaling_range(node_id.output_at(i)).unwrap();
                ScalingFactor::from_absolute_max(min.abs().max(max.abs()), None)
            })
            .collect()
    }

    fn scaling_factor_for_intermediate_data(
        tracker: &InferenceTracker,
        node_id: NodeId,
        data_id: TrackedDataId,
    ) -> ScalingFactor {
        tracker.scaling_factor_for_intermediate_data(node_id, data_id)
    }
}

/// The inference tracker observes the execution of a model over a given set of
/// inputs to determine adequate scaling factors for each node.
pub struct InferenceTracker {
    /// What statistics to estimate.
    mode: InferenceTrackingMode,
    /// Streaming estimator of the selected statistics for each output of each
    /// node.
    accumulators: HashMap<NodeOutput, InferenceTrackingAccumulator>,
    /// Streaming estimator of the selected statistics for given intermediate data of
    /// each node, if any
    intermediate_data_trackers: HashMap<(NodeId, TrackedDataId), InferenceTrackingAccumulator>,
}
/// Selects the statistic to use to generate the scaling range.
pub enum InferenceTrackingMode {
    /// Register the min. and max. values encountered for each node.
    MinMax,
    /// Estimate the p- and q-quantiles from the encountered distribution of values.
    #[allow(dead_code)]
    Quantiles(f32, f32),
    /// Assume the distribution is gaussian and return the mean +/- n std. dev.
    #[allow(dead_code)]
    NSigmas(i32),
}
impl InferenceTrackingMode {
    /// Return a new accumulator adequate for this tracking mode.
    fn new_accumulator(&self) -> InferenceTrackingAccumulator {
        match self {
            InferenceTrackingMode::MinMax => {
                InferenceTrackingAccumulator::MinMax(Min::new(), Max::new())
            }
            InferenceTrackingMode::Quantiles(p, q) => InferenceTrackingAccumulator::Quantiles(
                Box::new(Quantile::new(*p as f64)),
                Box::new(Quantile::new(*q as f64)),
            ),
            InferenceTrackingMode::NSigmas(n) => {
                InferenceTrackingAccumulator::NSigmas(*n as f32, Variance::new())
            }
        }
    }
}
/// Aggregate, in a streaming fashion, statistics for the encountered values in
/// the given output of a node.
enum InferenceTrackingAccumulator {
    MinMax(Min, Max),
    Quantiles(Box<Quantile>, Box<Quantile>),
    NSigmas(f32, Variance),
}
impl InferenceTrackingAccumulator {
    fn range(&self) -> (f32, f32) {
        match self {
            InferenceTrackingAccumulator::MinMax(min, max) => (min.min() as f32, max.max() as f32),
            InferenceTrackingAccumulator::Quantiles(p, q) => {
                (p.quantile() as f32, q.quantile() as f32)
            }
            InferenceTrackingAccumulator::NSigmas(n, variance) => (
                variance.mean() as f32 - n * variance.sample_variance().sqrt() as f32,
                variance.mean() as f32 + n * variance.sample_variance().sqrt() as f32,
            ),
        }
    }

    fn add(&mut self, x: f64) {
        match self {
            InferenceTrackingAccumulator::MinMax(min, max) => {
                min.add(x);
                max.add(x);
            }
            InferenceTrackingAccumulator::Quantiles(p, q) => {
                p.add(x);
                q.add(x);
            }
            InferenceTrackingAccumulator::NSigmas(_, variance) => {
                variance.add(x);
            }
        }
    }
}
impl InferenceTracker {
    pub fn new(mode: InferenceTrackingMode) -> Self {
        Self {
            mode,
            accumulators: HashMap::new(),
            intermediate_data_trackers: HashMap::new(),
        }
    }
    pub(crate) fn track<N>(
        &mut self,
        output: NodeOutput,
        handle: &TensorHandle<N>,
    ) -> anyhow::Result<()>
    where
        N: TensorTypeParam,
    {
        let accumulator = self
            .accumulators
            .entry(output)
            .or_insert_with(|| self.mode.new_accumulator());
        let guard = handle.wrapped_tensor().unwrap();
        let tensor = guard.deref();
        for el in N::tensor_to_float(tensor.clone()).get_data() {
            accumulator.add(el as f64);
        }
        Ok(())
    }

    pub(crate) fn track_intermediate_data<N>(
        &mut self,
        node_id: NodeId,
        data_id: TrackedDataId,
        wrapped_tensor: WrappedTensor<N>,
    ) where
        N: TensorTypeParam,
    {
        let accumulator = self
            .intermediate_data_trackers
            .entry((node_id, data_id))
            .or_insert_with(|| self.mode.new_accumulator());
        for el in N::tensor_to_float(wrapped_tensor.clone()).get_data() {
            accumulator.add(el as f64);
        }
    }

    pub fn scaling_range(&self, output: NodeOutput) -> Option<(f32, f32)> {
        self.accumulators.get(&output).map(|a| a.range())
    }

    pub(crate) fn scaling_factor_for_intermediate_data(
        &self,
        node_id: NodeId,
        data_id: TrackedDataId,
    ) -> ScalingFactor {
        let (min, max) = self
            .intermediate_data_trackers
            .get(&(node_id, data_id))
            .unwrap()
            .range();
        ScalingFactor::from_absolute_max(min.abs().max(max.abs()), None)
    }
}

#[derive(Debug)]
pub struct AbsoluteMax(Option<Vec<Vec<f32>>>);

impl Default for AbsoluteMax {
    fn default() -> Self {
        Self::new()
    }
}

impl AbsoluteMax {
    pub fn new_with_representative_input(input: Vec<Vec<f32>>) -> Self {
        Self(Some(input))
    }
    pub fn new() -> Self {
        Self(None)
    }
}

impl ScalingStrategy for AbsoluteMax {
    type AuxData = ();

    fn name(&self) -> String {
        "absolute_max".to_string()
    }

    fn quantize(
        &self,
        model: Model<f32>,
        _store: &mut GenStore,
    ) -> Result<(Model<Element>, ModelMetadata)> {
        let input_scaling_factor = if let Some(ref input) = self.0 {
            let input_tensor = model.load_input_flat(input.clone())?;
            model
                .input_shapes()
                .into_iter()
                .zip(&input_tensor)
                .try_for_each(|(shape, input)| {
                    ensure!(
                        shape == *input.shape(),
                        "input shape mismatch: expected {:?}, got {:?}",
                        shape,
                        input.shape()
                    );
                    Ok(())
                })?;
            input_tensor
                .into_iter()
                .map(|input| ScalingFactor::from_absolute_max(input.max_abs(), None))
                .collect_vec()
        } else {
            (0..model.num_inputs())
                .map(|_| ScalingFactor::default())
                .collect_vec()
        };
        quantize_model::<AbsoluteMax>(model, (), input_scaling_factor)
    }

    fn scaling_factors_for_node(
        _data: &Self::AuxData,
        _node_id: NodeId,
        num_outputs: usize,
    ) -> Vec<ScalingFactor> {
        vec![ScalingFactor::default(); num_outputs]
    }

    fn scaling_factor_for_intermediate_data(
        _data: &Self::AuxData,
        _node_id: NodeId,
        _data_id: TrackedDataId,
    ) -> ScalingFactor {
        ScalingFactor::default()
    }
}

fn quantize_model<S: ScalingStrategy>(
    model: Model<f32>,
    data: S::AuxData,
    input_scaling: Vec<ScalingFactor>,
) -> anyhow::Result<(Model<Element>, ModelMetadata)> {
    let input_shapes = model.input_shapes();
    let mut md = MetadataBuilder::new();
    let mut requant_layers = vec![];
    let mut transforms = vec![];
    // Accumulate all the layer output shapes as they are being encountered,
    // required for `quantize_op`.
    let mut shape_map = HashMap::<NodeOutput, Shape>::new();
    let quantized_graph = model
        .into_graph()
        // we create the quantized graph going in the inference order sometimes
        // some layer may need to know some parts of the previously visited
        // nodes
        //
        // XXX: is it true?
        .try_into_map_forward(|node_id, node, incoming_feeds| {
            Ok(match node {
                Node::Inner(layer) => {
                    tracing::debug!(
                        "Quantising node {}, with node ID {node_id}",
                        layer.short_name()
                    );
                    let shape_info = incoming_feeds
                        .iter()
                        .try_fold(BTreeMap::<PortId, Shape>::new(), |mut ax, in_feed| {
                            let shape = shape_map
                                .get(&in_feed.source)
                                .ok_or(anyhow!("fetching shape info for {:?}", in_feed.source))?;
                            ax.insert(in_feed.target.port, shape.clone());
                            anyhow::Result::<BTreeMap<PortId, Shape>>::Ok(ax)
                        })?
                        .into_values()
                        .collect::<Vec<Shape>>();

                    // Ordered list of the input scalings for each input port of
                    // this node. The ordering should be respected thanks to
                    // `.incomings`
                    let input_scalings = incoming_feeds
                        .iter()
                        .map(|feed| md.get_output_layer_scaling(feed.source))
                        .collect::<Result<Vec<_>>>()?;

                    let unpadded_output_shapes =
                        layer.output_shapes(&shape_info, PaddingMode::NoPadding)?;
                    let num_outputs = unpadded_output_shapes.len();
                    let output_scalings = S::scaling_factors_for_node(&data, node_id, num_outputs);

                    // Compute the quantization for this node
                    let quantized_out = layer.quantize_op::<S>(
                        &data,
                        node_id,
                        &input_scalings,
                        &shape_info,
                        &output_scalings,
                        &unpadded_output_shapes,
                    )?;
                    // Save this layer output scaling factors
                    md.insert_layer_scalings(
                        node_id,
                        quantized_out.output_scalings,
                        input_scalings,
                    );

                    // Extend the shape register with the output shapes for the
                    // current node.
                    shape_map.extend(
                        quantized_out
                            .quantized_op
                            .output_shapes(&shape_info, PaddingMode::NoPadding)?
                            .into_iter()
                            .enumerate()
                            .map(|(out_port, shape)| (NodeOutput::new(node_id, out_port), shape)),
                    );
                    if let Some(requant) = quantized_out.requant_layer {
                        requant_layers.push((node_id, requant));
                    }
                    if let Some(transform) = quantized_out.post_quant_rule {
                        transforms.push(transform);
                    }
                    Node::Inner(quantized_out.quantized_op)
                }
                // Looks silly, but the `Node` are not actually of the same
                // types left & right
                Node::Input(i) => {
                    md.insert_layer_scalings(node_id, vec![input_scaling[i]], vec![]);
                    shape_map.insert(NodeOutput::new(node_id, 0), input_shapes[i].clone());
                    Node::Input(i)
                }
                Node::Output(o) => {
                    let sfs = incoming_feeds
                        .iter()
                        .map(|feed| md.get_output_layer_scaling(feed.source))
                        .collect::<Result<Vec<_>>>()?;
                    md.insert_layer_scalings(node_id, vec![], sfs);
                    Node::Output(o)
                }
            })
        })?;
    let mut model = Model::new_from_shapes(input_shapes, quantized_graph);

    // add scaling factor to `md` for requant layers: the scaling factors of
    // the inputs correspond to the scaling factors of the outputs of the
    // previous node
    for (input_node_id, requant) in requant_layers {
        let requant_ids = model.add_requant_layer(requant, input_node_id)?;
        for (port, requant_id) in requant_ids {
            let node_out = NodeOutput::new(input_node_id, port);
            let scaling_factor = md.get_output_layer_scaling(node_out)?;

            md.insert_layer_scalings(requant_id, vec![scaling_factor], vec![scaling_factor]);
        }
    }

    // Apply any model transformations
    model = apply_transformations(model, transforms)?;
    let md = md.build(
        model.graph().input_node_ids(),
        model.graph().output_node_ids(),
    )?;
    info!(
        "Quantized model with {} layers, output node ids: {:?}",
        model.graph().node_count(),
        model.graph().output_node_ids()
    );
    Ok((model, md))
}
