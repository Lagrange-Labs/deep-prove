//! The pairing-friendly curve everything is proven over, named in this one place.
//!
//! The whole IOP (sumchecks, LogUp-GKR, claim aggregation) runs over the curve's scalar field,
//! and the polynomial commitment scheme is HyperKZG over the same curve. BLS12-381 gives about
//! 120–128 bits of security; BN254, used before, is down to about 100 since the improved
//! number-field-sieve attacks.
//!
//! The rest of the code is generic over the field and the commitment scheme; binaries, benches
//! and tests pick these aliases instead of naming a curve.

use ark_ec::pairing::Pairing;
use dp_crypto::arkyper::HyperKZG;

/// The pairing-friendly curve.
pub type Curve = ark_bls12_381::Bls12_381;

/// The field everything is proven over: the scalar field of [`Curve`].
///
/// Named directly rather than as `<Curve as Pairing>::ScalarField`, which trait impls can't be
/// written for; `_SAME_FIELD` checks that the two agree.
pub type F = ark_bls12_381::Fr;

const _SAME_FIELD: fn(F) -> <Curve as Pairing>::ScalarField = |f| f;

/// HyperKZG over [`Curve`], computed on the CPU.
pub type Pcs = HyperKZG<Curve>;

/// HyperKZG over [`Curve`], with commitments and openings on the GPU. Proofs and keys are
/// interchangeable with [`Pcs`]'s, but parameters record the scheme's type name, so a setup made
/// with one is refused by the other.
#[cfg(feature = "cuda")]
pub type GpuPcs = dp_crypto::arkyper::HyperKZGGpu<Curve>;
