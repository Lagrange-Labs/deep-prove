//! Accuracy-path rewrite of Llama 2 architecture models (e.g. TinyLlama): a function-preserving
//! transformation of the float model that makes it easier to quantize, as for GPT-2 and Gemma 3.
//!
//! - Every RMSNorm's weights are folded into the matmul it feeds (QKV, the gate and up
//!   projections, the final projection), so the norms output their normalised values directly,
//!   without a requantisation.
//! - The residual stream is rotated by a Hadamard matrix: the embeddings and the projections
//!   writing to the stream (attention output, down) on their output side, the projections reading
//!   it (QKV, gate and up, final projection) on their input side. Once weightless, RMSNorm commutes
//!   with the rotation, which spreads the stream's outlier channels over all of them before they
//!   are quantized with a single scale.
//! - The values and the attention output projection are rotated within each head. The queries and
//!   keys are not: RoPE rotates pairs of their channels, which a Hadamard rotation would mix.

use crate::{
    graph::NodeId,
    layers::{Layer, einsum::EinSum, transformer::embeddings::Embeddings},
    model::{
        Model,
        llm::Driver,
        transform::{ModelTransform, impls::gemma3transform::Gemma3Transform},
    },
    parser::llm::models::llama2::Llama2,
    quantization::llm_quant::{
        gemma3::{post_hadamard_qkv_einsum_layer, pre_hadamard_output_projection_layer},
        rotation::apply_residual_hadamard,
    },
    tensor::TensorHandle,
};

use super::*;

use anyhow::{Context, Result, anyhow, ensure};

impl FPTransformModel for Llama2 {
    fn adapt_model(driver: Driver<f32>) -> Result<Driver<f32>> {
        let Driver {
            model,
            md,
            max_context,
            padding_mode,
            ignore_eos,
            quantization_seed,
        } = driver;
        // Folds the weights of every RMSNorm into the EinSum it feeds: in Llama 2 they all feed one.
        let mut model = Gemma3Transform.apply(model)?;

        let Layer::Embeddings(embeddings) = inner_mut(&mut model, md.embeddings)? else {
            anyhow::bail!("Expected node {} to be the embeddings", md.embeddings);
        };
        // The residual stream's width.
        let dim = embeddings.mat.shape().dim(-1);
        rotate_embeddings(embeddings, dim)?;

        for block in &md.transformers {
            let qkv = einsum_mut(&mut model, block.transformer.qkv_id)?;
            rotate_einsum_weights(qkv, dim, Side::Input)?;
            post_hadamard_qkv_einsum_layer(qkv)?;

            let output = einsum_mut(&mut model, block.transformer.final_proj_id)?;
            pre_hadamard_output_projection_layer(output)?;
            rotate_einsum_weights(output, dim, Side::Output)?;

            rotate_einsum_weights(einsum_mut(&mut model, block.ffn.up_id)?, dim, Side::Input)?;
            rotate_einsum_weights(
                einsum_mut(&mut model, block.ffn.down_id)?,
                dim,
                Side::Output,
            )?;
        }

        rotate_final_projection(einsum_mut(&mut model, md.final_proj)?, dim)?;

        Ok(Driver {
            model,
            md,
            max_context,
            padding_mode,
            ignore_eos,
            quantization_seed,
        })
    }
}

fn inner_mut(model: &mut Model<f32>, id: NodeId) -> Result<&mut Layer<f32>> {
    model
        .graph_mut()
        .node_mut(id)
        .ok_or_else(|| anyhow!("No node {id} in the model"))?
        .as_inner_mut()
        .ok_or_else(|| anyhow!("Node {id} is not a layer"))
}

fn einsum_mut(model: &mut Model<f32>, id: NodeId) -> Result<&mut EinSum<f32>> {
    match inner_mut(model, id)? {
        Layer::EinSum(einsum) => Ok(einsum),
        _ => anyhow::bail!("Expected node {id} to be an EinSum"),
    }
}

/// Which side of a weight the residual stream is on.
#[derive(Clone, Copy)]
enum Side {
    /// The weight reads the stream: its first dimension.
    Input,
    /// The weight writes to the stream: its last dimension.
    Output,
}

/// `handle`'s tensor, replaced by `f` of it under the same storage key.
fn map_tensor(
    handle: &mut TensorHandle<f32>,
    f: impl FnOnce(&Tensor<f32>) -> Result<Tensor<f32>>,
) -> Result<()> {
    let tensor = Tensor::try_from(handle.wrapped_tensor()?.as_ref())?;
    let mapped = f(&tensor)?;
    *handle = TensorHandle::from_tensor(
        handle.storage_key().to_owned(),
        handle.store().clone(),
        mapped,
    )
    .wrapped_tensor_variant()?;
    Ok(())
}

fn rotate_embeddings(embeddings: &mut Embeddings<f32>, dim: usize) -> Result<()> {
    map_tensor(&mut embeddings.mat, |t| {
        apply_residual_hadamard::<true, false>(t, dim)
    })
}

/// Rotates the residual-stream side of every weight of `einsum`: `x R` read through `Rᵀ W` (the
/// first dimension), `W R` written (the last).
fn rotate_einsum_weights(einsum: &mut EinSum<f32>, dim: usize, side: Side) -> Result<()> {
    einsum.reset_caches();
    for handle in einsum.constant_tensors.iter_mut() {
        let handle = handle
            .as_mut()
            .context("Expected constant weights in the EinSum")?;
        let shape = handle.shape();
        let width = match side {
            Side::Input => shape.dim(0),
            Side::Output => shape.dim(-1),
        };
        ensure!(
            width == dim,
            "Expected a weight with the residual width {dim} on its {} side, found {shape:?}",
            match side {
                Side::Input => "input",
                Side::Output => "output",
            }
        );
        map_tensor(handle, |t| match side {
            Side::Input => apply_residual_hadamard::<false, true>(t, dim),
            Side::Output => apply_residual_hadamard::<true, false>(t, dim),
        })?;
    }
    Ok(())
}

/// The final projection `X(se)@WE(ve)` reads the residual stream on its weight's last dimension.
fn rotate_final_projection(einsum: &mut EinSum<f32>, dim: usize) -> Result<()> {
    einsum.reset_caches();
    for handle in einsum.constant_tensors.iter_mut() {
        let handle = handle
            .as_mut()
            .context("Expected constant weights in the final projection")?;
        ensure!(
            handle.shape().dim(-1) == dim,
            "Expected a final projection reading width {dim}, found {:?}",
            handle.shape()
        );
        map_tensor(handle, |t| {
            apply_residual_hadamard::<false, true>(&t.transpose()?, dim)?.transpose()
        })?;
    }
    Ok(())
}
