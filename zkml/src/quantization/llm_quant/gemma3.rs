//! Implementation of the DuQuant quantisation method as described in https://arxiv.org/pdf/2406.01721

use crate::{
    Shape,
    graph::{Direction, NodeId},
    layers::{
        Layer,
        einsum::EinSum,
        transformer::{embeddings::Embeddings, normalisation::rmsnorm::RMSNorm},
    },
    model::{
        llm::Driver,
        transform::{ModelTransform, impls::gemma3transform::Gemma3Transform},
    },
    parser::llm::models::gemma3::Gemma3,
    quantization::llm_quant::rotation::{apply_hadamard, apply_hadamard_with_perm},
    tensor::{KeyedTensor, TensorHandle, WrappedTensor},
};

use super::*;

use anyhow::{Context, Result, anyhow, bail, ensure};

impl FPTransformModel for Gemma3 {
    fn adapt_model(driver: Driver<f32>) -> Result<Driver<f32>> {
        let Driver {
            model,
            md,
            max_context,
            padding_mode,
            ignore_eos,
            quantization_seed,
        } = driver;
        let mut norm_adapted_model = Gemma3Transform.apply(model)?;

        let Layer::Embeddings(embeddings) = norm_adapted_model
            .graph_mut()
            .node_mut(md.embeddings)
            .ok_or(anyhow!("No Embeddings node for model"))?
            .as_inner_mut()
            .ok_or(anyhow!("COuldn't get inner embedding node"))?
        else {
            unreachable!("Expected embeddings node to be of Embeddings type");
        };

        modify_embeddings_layer(embeddings)?;

        for transformer_metadata in md.transformers.iter() {
            let Layer::EinSum(qkv_einsum) = norm_adapted_model
                .graph_mut()
                .node_mut(transformer_metadata.transformer.qkv_id)
                .ok_or(anyhow!("No QKV Einsum node for model"))?
                .as_inner_mut()
                .ok_or(anyhow!("Couldn't get inner QKV Einsum node"))?
            else {
                unreachable!("Expected QKV node to be of EinSum type");
            };
            pre_hadamard_einsum_layer(qkv_einsum)?;
            post_hadamard_qkv_einsum_layer(qkv_einsum)?;

            let Layer::EinSum(final_proj_einsum) = norm_adapted_model
                .graph_mut()
                .node_mut(transformer_metadata.transformer.final_proj_id)
                .ok_or(anyhow!("No Final Projection Einsum node for model"))?
                .as_inner_mut()
                .ok_or(anyhow!("Couldn't get inner Final Projection Einsum node"))?
            else {
                unreachable!("Expected Final Projection node to be of EinSum type");
            };
            pre_hadamard_output_projection_layer(final_proj_einsum)?;
            post_hadamard_einsum_layer(final_proj_einsum)?;

            // After the output projection is a RMSNorm layer, then we have moved the scaling part of this layer into
            // an additional EinSum layer, we transform the additional Einsum layer now
            let output_norm_node = norm_adapted_model
                .graph()
                .neighbors(
                    transformer_metadata.transformer.final_proj_id,
                    Direction::Outgoing,
                )
                .map(|(_, edge)| edge.target())
                .collect::<Vec<NodeId>>();
            ensure!(
                output_norm_node.len() == 1,
                "Expected exactly one output from final projection to RMSNorm"
            );
            let rmsnorm_node_id = output_norm_node[0];
            let scaling_einsum_id = norm_adapted_model
                .graph()
                .neighbors(rmsnorm_node_id, Direction::Outgoing)
                .map(|(_, edge)| edge.target())
                .collect::<Vec<NodeId>>();
            ensure!(
                scaling_einsum_id.len() == 1,
                "Expected exactly one output from RMSNorm to scaling Einsum"
            );

            let Layer::EinSum(final_proj_scaling_einsum) = norm_adapted_model
                .graph_mut()
                .node_mut(scaling_einsum_id[0])
                .ok_or(anyhow!("No Final Projection Scaling Einsum node for model"))?
                .as_inner_mut()
                .ok_or(anyhow!(
                    "Couldn't get inner Final Projection Scaling Einsum node"
                ))?
            else {
                unreachable!("Expected Final Projection node to be of EinSum type");
            };

            pre_hadamard_einsum_layer(final_proj_scaling_einsum)?;
            post_hadamard_einsum_layer(final_proj_scaling_einsum)?;
            // Once rotated, the post-attention norm gets its epsilon back.
            fold_rmsnorm_epsilon(
                &mut norm_adapted_model,
                transformer_metadata.transformer.final_proj_id,
                rmsnorm_node_id,
                scaling_einsum_id[0],
            )?;

            let Layer::EinSum(ffn_up_einsum) = norm_adapted_model
                .graph_mut()
                .node_mut(transformer_metadata.ffn.up_id)
                .ok_or(anyhow!("No FFN Up Einsum node for model"))?
                .as_inner_mut()
                .ok_or(anyhow!("Couldn't get inner FFN Up Einsum node"))?
            else {
                unreachable!("Expected FFN Up node to be of EinSum type");
            };
            pre_hadamard_einsum_layer(ffn_up_einsum)?;
            let Layer::EinSum(ffn_down_einsum) = norm_adapted_model
                .graph_mut()
                .node_mut(transformer_metadata.ffn.down_id)
                .ok_or(anyhow!("No FFN Down Einsum node for model"))?
                .as_inner_mut()
                .ok_or(anyhow!("Couldn't get inner FFN Down Einsum node"))?
            else {
                unreachable!("Expected FFN Down node to be of EinSum type");
            };
            post_hadamard_einsum_layer(ffn_down_einsum)?;
            // After the down projection is a RMSNorm layer, then we have moved the scaling part of this layer into
            // an additional EinSum layer, we transform the additional Einsum layer now
            let down_output_norm_node = norm_adapted_model
                .graph()
                .neighbors(transformer_metadata.ffn.down_id, Direction::Outgoing)
                .map(|(_, edge)| edge.target())
                .collect::<Vec<NodeId>>();
            ensure!(
                down_output_norm_node.len() == 1,
                "Expected exactly one output from down projection to RMSNorm"
            );
            let rmsnorm_node_id = down_output_norm_node[0];
            let scaling_einsum_id = norm_adapted_model
                .graph()
                .neighbors(rmsnorm_node_id, Direction::Outgoing)
                .map(|(_, edge)| edge.target())
                .collect::<Vec<NodeId>>();
            ensure!(
                scaling_einsum_id.len() == 1,
                "Expected exactly one output from RMSNorm to scaling Einsum"
            );

            let Layer::EinSum(down_scaling_einsum) = norm_adapted_model
                .graph_mut()
                .node_mut(scaling_einsum_id[0])
                .ok_or(anyhow!("No Final Projection Scaling Einsum node for model"))?
                .as_inner_mut()
                .ok_or(anyhow!(
                    "Couldn't get inner Final Projection Scaling Einsum node"
                ))?
            else {
                unreachable!("Expected Final Projection node to be of EinSum type");
            };

            pre_hadamard_einsum_layer(down_scaling_einsum)?;
            post_hadamard_einsum_layer(down_scaling_einsum)?;
            // Once rotated, the post-feed-forward norm gets its epsilon back.
            fold_rmsnorm_epsilon(
                &mut norm_adapted_model,
                transformer_metadata.ffn.down_id,
                rmsnorm_node_id,
                scaling_einsum_id[0],
            )?;
        }

        let Layer::EinSum(final_proj) = norm_adapted_model
            .graph_mut()
            .node_mut(md.final_proj)
            .ok_or(anyhow!("No Final Projection Einsum node for model"))?
            .as_inner_mut()
            .ok_or(anyhow!("Couldn't get inner Final Projection Einsum node"))?
        else {
            unreachable!("Expected Final Projection node to be of EinSum type");
        };
        pre_hadamard_final_proj_layer(final_proj)?;

        Ok(Driver {
            model: norm_adapted_model,
            md,
            max_context,
            padding_mode,
            ignore_eos,
            quantization_seed,
        })
    }
}

/// Applies the epsilon of the [`RMSNorm`] `norm_id`, fed by the [`EinSum`] `producer_id` and
/// feeding the [`EinSum`] `consumer_id`, through an extra constant column, as the quantised
/// [`RMSNorm`] cannot apply an epsilon itself (its proof checks that every normalised row has the
/// same magnitude).
///
/// `x / sqrt(mean(x²) + eps)` over `d` columns equals, up to the constant factor `sqrt(D / d)`,
/// the epsilon-free norm over `D = d + 1` columns of `x` extended by the constant `c = sqrt(d·eps)`:
/// `x·sqrt(D) / sqrt(Σx² + c²)`. So the producer emits `c` in an extra output column (a zero weight
/// column and a bias of `c`), the norm normalises `D` columns without epsilon, and the consumer
/// drops the extra column (a zero weight row) and absorbs `sqrt(d / D)` in its weights. In float
/// this is the same model; quantised, a row whose magnitude is below the epsilon (e.g. Gemma 3's
/// BOS token after its feed-forward network, around 1e-4) is no longer blown up to unit
/// magnitude.
pub(crate) fn fold_rmsnorm_epsilon(
    model: &mut crate::model::Model<f32>,
    producer_id: NodeId,
    norm_id: NodeId,
    consumer_id: NodeId,
) -> Result<()> {
    let Some(Layer::RMSNorm(norm)) = model.graph().node(norm_id).and_then(|n| n.as_inner()) else {
        bail!("Expected node {norm_id} to be a RMSNorm");
    };
    ensure!(
        norm.alpha.is_none(),
        "RMSNorm {norm_id} must have its weights folded before its epsilon"
    );
    let (eps, d) = (norm.eps, norm.normalisation_dim_size());
    if eps <= f32::MIN_POSITIVE {
        return Ok(());
    }
    let big_d = d + 1;
    let column = (d as f32 * eps).sqrt();

    // The producer: one more output column, of constant value `column`.
    let Some(Layer::EinSum(producer)) = model.graph().node(producer_id).and_then(|n| n.as_inner())
    else {
        bail!("Expected node {producer_id} to be an EinSum");
    };
    let (inputs, outputs) = producer
        .equation
        .split_once("->")
        .context("EinSum equation without an output")?;
    ensure!(
        !outputs.contains(':') && !inputs.contains(':'),
        "Expected a single-weight, single-output producer, found {}",
        producer.equation
    );
    let output_term = outputs.split('+').next().unwrap_or(outputs);
    let axis = einsum_term_axes(output_term)?
        .last()
        .copied()
        .context("Producer output has no axis")?;
    let weight_term = inputs
        .split('@')
        .nth(1)
        .context("Producer has no weight term")?;
    let weight_dim = einsum_term_axes(weight_term)?
        .iter()
        .position(|&a| a == axis)
        .context("Producer weight lacks the output axis")?;
    let weight = producer.constant_tensors[0]
        .as_ref()
        .context("Producer has no constant weight")?;
    let new_weight = append_slice(&Tensor::try_from(weight)?, weight_dim, 0.0)?;
    let new_bias = match producer.biases[0].as_ref() {
        Some(bias) => {
            let bias = Tensor::try_from(bias)?;
            ensure!(
                bias.shape().len() == 1,
                "Expected a vector bias on the producer, found {:?}",
                bias.shape()
            );
            append_slice(&bias, 0, column)?
        }
        None => Tensor::new(
            Shape::new(vec![d + 1]),
            std::iter::repeat_n(0.0, d)
                .chain(std::iter::once(column))
                .collect(),
        )?,
    };
    let equation = if outputs.contains("+BIAS(") {
        producer.equation.clone()
    } else {
        format!("{}+BIAS({axis})", producer.equation)
    };
    let new_producer = rebuild_einsum(
        producer,
        equation,
        KeyedTensor::new(format!("{}-eps", weight.storage_key().id()), new_weight),
        Some(KeyedTensor::new(
            format!("{}-eps-bias", weight.storage_key().id()),
            new_bias,
        )),
    )?;

    // The consumer: an extra zero weight row for the extra column, and the `sqrt(d / D)` factor.
    let Some(Layer::EinSum(consumer)) = model.graph().node(consumer_id).and_then(|n| n.as_inner())
    else {
        bail!("Expected node {consumer_id} to be an EinSum");
    };
    let (inputs, _) = consumer
        .equation
        .split_once("->")
        .context("EinSum equation without an output")?;
    let mut terms = inputs.split('@');
    let lhs_axis = einsum_term_axes(terms.next().context("Consumer has no input term")?)?
        .last()
        .copied()
        .context("Consumer input has no axis")?;
    let weight_term = terms.next().context("Consumer has no weight term")?;
    ensure!(
        !weight_term.contains(':') && consumer.constant_tensors.len() == 1,
        "Expected a single-weight consumer, found {}",
        consumer.equation
    );
    let weight_dim = einsum_term_axes(weight_term)?
        .iter()
        .position(|&a| a == lhs_axis)
        .context("Consumer weight lacks the contracted axis")?;
    let weight = consumer.constant_tensors[0]
        .as_ref()
        .context("Consumer has no constant weight")?;
    let factor = (d as f32 / big_d as f32).sqrt();
    let scaled = Tensor::try_from(weight)?;
    let scaled = Tensor::new(
        scaled.shape().clone(),
        scaled.data().iter().map(|w| w * factor).collect(),
    )?;
    let new_weight = append_slice(&scaled, weight_dim, 0.0)?;
    let consumer_bias = consumer.biases[0]
        .as_ref()
        .map(|b| -> Result<_> {
            Ok(KeyedTensor::new(
                b.storage_key().id().to_owned(),
                Tensor::try_from(b)?,
            ))
        })
        .transpose()?;
    let new_consumer = rebuild_einsum(
        consumer,
        consumer.equation.clone(),
        KeyedTensor::new(format!("{}-eps", weight.storage_key().id()), new_weight),
        consumer_bias,
    )?;

    // The float norm needs a positive epsilon; next to the extra column's `c² / D = d·eps / D`
    // floor on the mean square, the smallest positive one is nil.
    let new_norm = RMSNorm::<f32>::new(None, f32::MIN_POSITIVE, Some(big_d))?;
    model
        .graph
        .replace_inner(producer_id, |_| Layer::EinSum(new_producer))?;
    model
        .graph
        .replace_inner(consumer_id, |_| Layer::EinSum(new_consumer))?;
    model
        .graph
        .replace_inner(norm_id, |_| Layer::RMSNorm(new_norm))?;
    Ok(())
}

/// The axes of an EinSum term such as `WO(hde)`.
fn einsum_term_axes(term: &str) -> Result<Vec<char>> {
    let (_, rest) = term
        .split_once('(')
        .with_context(|| format!("Malformed EinSum term {term}"))?;
    let (axes, _) = rest
        .split_once(')')
        .with_context(|| format!("Malformed EinSum term {term}"))?;
    Ok(axes.chars().collect())
}

/// `tensor` with one more slice along `dim`, filled with `value`.
fn append_slice(tensor: &Tensor<f32>, dim: usize, value: f32) -> Result<Tensor<f32>> {
    let dims: Vec<usize> = tensor.shape().iter().copied().collect();
    ensure!(
        dim < dims.len(),
        "Cannot extend dimension {dim} of {dims:?}"
    );
    let inner: usize = dims[dim + 1..].iter().product();
    let block = dims[dim] * inner;
    let data = tensor.data();
    let mut out = Vec::with_capacity(data.len() + data.len() / dims[dim].max(1));
    for chunk in data.chunks(block) {
        out.extend_from_slice(chunk);
        out.extend(std::iter::repeat_n(value, inner));
    }
    let mut new_dims = dims;
    new_dims[dim] += 1;
    Tensor::new(Shape::new(new_dims), out)
}

/// `einsum` with a new equation, weight and bias, keeping its name, caches and requantisation.
fn rebuild_einsum(
    einsum: &EinSum<f32>,
    equation: String,
    weight: KeyedTensor<f32>,
    bias: Option<KeyedTensor<f32>>,
) -> Result<EinSum<f32>> {
    einsum.reset_caches();
    let concatenation_dims = einsum
        .caches
        .iter()
        .map(|c| c.clone().map(|cache| cache.lock().unwrap().cache_info().1))
        .collect::<Vec<Option<usize>>>();
    let mut output = EinSum::new(
        equation,
        vec![Some(weight.into())],
        vec![bias.map(Into::into)],
    )?;
    output.with_caches(concatenation_dims)?;
    if let Some(name) = einsum.name.as_ref() {
        output = output.with_name(name.clone());
    }
    Ok(output.with_requant_settings_of(einsum))
}

fn modify_embeddings_layer(embeddings: &mut Embeddings<f32>) -> Result<()> {
    let tensor = &mut embeddings.mat;
    let dim_size = tensor.shape().dim(-1);
    let log_dim_size = dim_size.ilog2() as usize;
    let block_size = dim_size - (1 << log_dim_size);
    let log_block_size = block_size.ilog2() as usize;
    let inner_tensor = Tensor::try_from(tensor.wrapped_tensor()?.as_ref())?;
    let rotated = apply_hadamard_with_perm::<true, false>(&inner_tensor, log_block_size)?;
    drop(inner_tensor);

    *tensor = TensorHandle::from_tensor(
        tensor.storage_key().to_owned(),
        tensor.store().clone(),
        rotated,
    )
    .wrapped_tensor_variant()?;
    Ok(())
}

fn pre_hadamard_einsum_layer(einsum: &mut EinSum<f32>) -> Result<()> {
    einsum
        .constant_tensors
        .iter_mut()
        .try_for_each(|opt_tensor| {
            if let Some(tensor) = opt_tensor {
                let dim_size = tensor.shape().dim(0);
                let log_dim_size = dim_size.ilog2() as usize;
                let block_size = dim_size - (1 << log_dim_size);
                let log_block_size = block_size.ilog2() as usize;
                let inner_tensor = Tensor::try_from(tensor.wrapped_tensor()?.as_ref())?;
                let rotated =
                    apply_hadamard_with_perm::<false, true>(&inner_tensor, log_block_size)?;

                drop(inner_tensor);
                *tensor = TensorHandle::from_tensor(
                    tensor.storage_key().to_owned(),
                    tensor.store().clone(),
                    rotated,
                )
                .wrapped_tensor_variant()?;
                Result::<()>::Ok(())
            } else {
                bail!("Expected constant tensor in Einsum to modify")
            }
        })?;

    Ok(())
}

fn pre_hadamard_final_proj_layer(einsum: &mut EinSum<f32>) -> Result<()> {
    einsum
        .constant_tensors
        .iter_mut()
        .try_for_each(|opt_tensor| {
            if let Some(old_tensor) = opt_tensor {
                let tensor = Tensor::try_from(old_tensor.wrapped_tensor()?.clone().transpose())?;
                let dim_size = tensor.dim(0);
                let log_dim_size = dim_size.ilog2() as usize;
                let block_size = dim_size - (1 << log_dim_size);
                let log_block_size = block_size.ilog2() as usize;

                let rotated = apply_hadamard_with_perm::<false, true>(&tensor, log_block_size)?;
                let new_tensor = rotated.transpose()?;
                *old_tensor = TensorHandle::from_tensor(
                    old_tensor.storage_key().to_owned(),
                    old_tensor.store().clone(),
                    new_tensor,
                )
                .wrapped_tensor_variant()?;
                Result::<()>::Ok(())
            } else {
                bail!("Expected constant tensor in Einsum to modify")
            }
        })?;

    Ok(())
}

pub(super) fn pre_hadamard_output_projection_layer(einsum: &mut EinSum<f32>) -> Result<()> {
    einsum
        .constant_tensors
        .iter_mut()
        .try_for_each(|opt_tensor| {
            if let Some(old_tensor) = opt_tensor {
                let rank = old_tensor.shape().rank();
                let wrapped_tensor = old_tensor.wrapped_tensor()?.clone();
                let mut axes: Vec<isize> = (0..rank as isize).collect();
                axes[0] = (rank - 2) as isize;
                axes[rank - 2] = 0;
                let permuted = wrapped_tensor.permute(&axes)?;
                let tensor = Tensor::try_from(&permuted)?;

                let dim_size = tensor.dim(0);

                let block_size = dim_size;
                let log_block_size = block_size.ilog2() as usize;

                let rotated = apply_hadamard::<false, true>(&tensor, log_block_size)?;
                let wrapped_rotated = WrappedTensor::try_from(&rotated)?;
                let permuted_wrapped = wrapped_rotated.permute(&axes)?;

                *old_tensor = TensorHandle::from_wrapped_tensor(
                    old_tensor.storage_key().to_owned(),
                    old_tensor.store().clone(),
                    permuted_wrapped,
                );
                Result::<()>::Ok(())
            } else {
                bail!("Expected constant tensor in Einsum to modify")
            }
        })?;

    Ok(())
}

fn post_hadamard_einsum_layer(einsum: &mut EinSum<f32>) -> Result<()> {
    einsum
        .constant_tensors
        .iter_mut()
        .try_for_each(|opt_tensor| {
            if let Some(tensor) = opt_tensor {
                let dim_size = tensor.shape().dim(-1);
                let log_dim_size = dim_size.ilog2() as usize;
                let block_size = dim_size - (1 << log_dim_size);
                let log_block_size = block_size.ilog2() as usize;

                let inner_tensor = Tensor::try_from(tensor.wrapped_tensor()?.as_ref())?;
                let rotated =
                    apply_hadamard_with_perm::<true, false>(&inner_tensor, log_block_size)?;

                *tensor = TensorHandle::from_tensor(
                    tensor.storage_key().to_owned(),
                    tensor.store().clone(),
                    rotated,
                )
                .wrapped_tensor_variant()?;
                Result::<()>::Ok(())
            } else {
                bail!("Expected constant tensor in Einsum to modify")
            }
        })?;

    Ok(())
}

pub(super) fn post_hadamard_qkv_einsum_layer(einsum: &mut EinSum<f32>) -> Result<()> {
    einsum
        .constant_tensors
        .iter_mut()
        .skip(2)
        .try_for_each(|opt_tensor| {
            if let Some(tensor) = opt_tensor {
                let dim_size = tensor.shape().dim(-1);
                let log_dim_size = dim_size.ilog2() as usize;
                let block_size = 1usize << log_dim_size;
                let log_block_size = block_size.ilog2() as usize;

                let inner_tensor = Tensor::try_from(tensor.wrapped_tensor()?.as_ref())?;
                let rotated = apply_hadamard::<true, false>(&inner_tensor, log_block_size)?;

                *tensor = TensorHandle::from_tensor(
                    tensor.storage_key().to_owned(),
                    tensor.store().clone(),
                    rotated,
                )
                .wrapped_tensor_variant()?;
                Result::<()>::Ok(())
            } else {
                bail!("Expected constant tensor in Einsum to modify")
            }
        })?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Model;
    use tenstore::GenStore;

    const ROWS: usize = 4;
    const P: usize = 8;
    const D: usize = 6;
    const F: usize = 5;
    const EPS: f32 = 1e-6;

    /// `producer -> norm -> consumer`: dense layers without bias around a norm with epsilon.
    fn chain(
        producer_weight: &Tensor<f32>,
        consumer_weight: &Tensor<f32>,
    ) -> Result<(Model<f32>, [NodeId; 3])> {
        let mut model = Model::<f32>::new_from_input_shapes(vec![Shape::new(vec![ROWS, P])]);
        let producer = EinSum::new(
            "X(sp)@WD(pe)->Y(se)".into(),
            vec![Some(
                KeyedTensor::new("producer".to_string(), producer_weight.clone()).into(),
            )],
            vec![None],
        )?;
        let producer_id = model.add_consecutive_layer(Layer::EinSum(producer), None)?;
        let norm = RMSNorm::<f32>::new(None, EPS, Some(D))?;
        let norm_id = model.add_consecutive_layer(Layer::RMSNorm(norm), Some(producer_id))?;
        let consumer = EinSum::new(
            "X(se)@WS(ef)->O(sf)".into(),
            vec![Some(
                KeyedTensor::new("consumer".to_string(), consumer_weight.clone()).into(),
            )],
            vec![None],
        )?;
        let consumer_id = model.add_consecutive_layer(Layer::EinSum(consumer), Some(norm_id))?;
        model.automatic_output_labelling()?;
        Ok((model, [producer_id, norm_id, consumer_id]))
    }

    fn output(model: &Model<f32>, input: &Tensor<f32>, node: NodeId) -> Result<Tensor<f32>> {
        let trace = model.run(vec![input.clone()], &mut GenStore::default())?;
        let step = trace.get_step(&node).context("no step for the consumer")?;
        Ok(step.outputs()[0].tensor()?.clone())
    }

    #[test]
    fn test_fold_rmsnorm_epsilon_preserves_the_float_model() -> Result<()> {
        let producer_weight = Tensor::<f32>::random(&Shape::new(vec![P, D]));
        let consumer_weight = Tensor::<f32>::random(&Shape::new(vec![D, F]));
        // Row 0 is far below the epsilon, as Gemma 3's BOS row after its feed-forward network.
        let random = Tensor::<f32>::random(&Shape::new(vec![ROWS, P]));
        let input = Tensor::new(
            Shape::new(vec![ROWS, P]),
            random
                .data()
                .iter()
                .enumerate()
                .map(|(i, x)| if i < P { x * 1e-5 } else { *x })
                .collect(),
        )?;

        let (reference, [_, _, consumer_id]) = chain(&producer_weight, &consumer_weight)?;
        let expected = output(&reference, &input, consumer_id)?;

        let (mut folded, [producer_id, norm_id, consumer_id]) =
            chain(&producer_weight, &consumer_weight)?;
        fold_rmsnorm_epsilon(&mut folded, producer_id, norm_id, consumer_id)?;
        let Some(Layer::RMSNorm(norm)) = folded.graph().node(norm_id).and_then(|n| n.as_inner())
        else {
            bail!("the norm is gone");
        };
        assert_eq!(norm.normalisation_dim_size(), D + 1);
        let got = output(&folded, &input, consumer_id)?;

        assert_eq!(got.shape(), expected.shape());
        for (row, (g, e)) in got
            .data()
            .chunks(F)
            .zip(expected.data().chunks(F))
            .enumerate()
        {
            let norm = e.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            let err = g
                .iter()
                .zip(e)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                .sqrt();
            assert!(
                err / norm < 1e-4,
                "row {row}: folded {g:?} vs reference {e:?}"
            );
        }
        // Without its epsilon, the norm would bring the tiny row to the magnitude of the others.
        let magnitude = |row: &[f32]| row.iter().map(|x| x * x).sum::<f32>().sqrt();
        let (tiny, other) = (
            magnitude(&expected.data()[..F]),
            magnitude(&expected.data()[F..2 * F]),
        );
        assert!(
            tiny < 0.5 * other,
            "the tiny row is not attenuated: {tiny} vs {other}"
        );
        Ok(())
    }
}
