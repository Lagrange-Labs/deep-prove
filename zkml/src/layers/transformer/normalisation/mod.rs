//! Module for code relating to normalisation layers.

use crate::{
    Claim, Element, Shape, Tensor,
    graph::NodeId,
    iop::{prover::Prover, verifier::Verifier},
    layers::{
        LayerOut, ShapeStep,
        provable::{QuantizeOp, QuantizeOutput},
    },
    lookup::{logup_gkr::structs::LogUpBatchProof, table::Table},
    model::Step,
    parser::{
        gguf, json,
        llm::{LLMConfig, transformer::NormType},
        safe,
    },
    quantization::{Quantize, ScalingFactor, ScalingStrategy},
    tensor::{TensorHandle, WrappedTensor},
};

use anyhow::{Context as _, Result, anyhow, bail, ensure};

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::sync::{Arc, Mutex};
use tenstore::StorageKey;
use tracing::trace;

pub mod layernorm;
pub mod rmsnorm;

/// The scaling of a normalised output over `dim_size` elements: `BIT_LEN` bits over
/// `[-sqrt(dim_size), sqrt(dim_size)]`, the range a normalised value can take, so that no row is
/// ever clamped (a clamped row would fail the magnitude check).
///
/// The magnitude check's error bound, `dim_size * (2 / scale + 1)`, grows as the scale shrinks;
/// the check splits its range checks in as many shift-check chunks as that needs (see
/// `norm_check_chunks`), so the scale is not limited by the shift-check table's size.
pub(crate) fn normalised_output_scaling(dim_size: usize) -> ScalingFactor {
    let bits = *crate::quantization::BIT_LEN;
    let norm_max = (dim_size as f32).sqrt();
    let norm_min = -norm_max;
    let scale = (norm_max - norm_min) / ((1u64 << bits) as f32);
    ScalingFactor::from_parts(
        norm_max,
        norm_min,
        scale,
        (-1 << (bits - 1), (1 << (bits - 1)) - 1),
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct NormalisationCache {
    max_shift: Element,
    initialized: bool,
}

impl NormalisationCache {
    fn new() -> Self {
        Self {
            max_shift: 0,
            initialized: false,
        }
    }

    fn update(&mut self, shift: Element) {
        if !self.initialized || shift > self.max_shift {
            self.max_shift = shift;
            self.initialized = true;
        }
    }

    fn get_shift(&self) -> Element {
        self.max_shift
    }

    fn reset(&mut self) {
        self.max_shift = 0;
        self.initialized = false;
    }
}
