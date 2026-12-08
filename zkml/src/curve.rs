//! The pairing-friendly curves everything can be proven over, chosen at runtime.
//!
//! The whole IOP (sumchecks, LogUp-GKR, claim aggregation) runs over the curve's scalar field, and
//! the polynomial commitment scheme is HyperKZG over the same curve. Two curves are supported:
//!
//! - **BN254**, the default: the faster of the two, but down to about 100 bits of security since
//!   the improved number-field-sieve attacks;
//! - **BLS12-381**: about 120–128 bits of security, for ~7% more proving time and a slightly larger
//!   verifying key.
//!
//! The rest of the code is generic over the field and the commitment scheme. A binary picks a
//! [`CurveKind`] at runtime and runs its body generic over [`ProvingCurve`], through
//! [`with_curve!`](crate::with_curve). Files and payloads that hold curve-specific data record the
//! curve as a [`CurveKind`] tag ahead of the data, so a reader knows what to decode.

use std::fmt;

use anyhow::{Context, Result, bail};
use ark_ec::pairing::Pairing;
use ark_ff::PrimeField;
use dp_crypto::arkyper::{CommitmentScheme, HyperKZG};
use serde::{Deserialize, Serialize};

use crate::{mapped::MappableElement, srs::SrsSetup};

/// Which curve to prove over, as chosen on a command line or read from a file.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, clap::ValueEnum,
)]
pub enum CurveKind {
    #[default]
    #[value(name = "bn254")]
    #[serde(rename = "bn254")]
    Bn254,
    #[value(name = "bls12-381")]
    #[serde(rename = "bls12-381")]
    Bls12_381,
}

impl CurveKind {
    /// The one-byte tag recording this curve in a file or payload.
    pub fn to_byte(self) -> u8 {
        match self {
            Self::Bn254 => 0,
            Self::Bls12_381 => 1,
        }
    }

    /// The curve a tag written by [`Self::to_byte`] names.
    pub fn from_byte(byte: u8) -> Result<Self> {
        match byte {
            0 => Ok(Self::Bn254),
            1 => Ok(Self::Bls12_381),
            other => bail!("unknown curve tag {other}: written by a newer version?"),
        }
    }

    /// Split the curve tag off the front of `bytes`.
    pub fn split_tag(bytes: &[u8]) -> Result<(Self, &[u8])> {
        match bytes.split_first() {
            Some((&tag, rest)) => Ok((Self::from_byte(tag)?, rest)),
            None => bail!("empty payload: no curve tag"),
        }
    }

    /// `payload` with this curve's tag in front.
    pub fn tagged(self, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(payload.len() + 1);
        out.push(self.to_byte());
        out.extend_from_slice(payload);
        out
    }

    /// The curve whose scalar field `F` is, if it is one of the supported curves'.
    pub fn of_field<F: 'static>() -> Option<Self> {
        use std::any::TypeId;
        let f = TypeId::of::<F>();
        if f == TypeId::of::<ark_bn254::Fr>() {
            Some(Self::Bn254)
        } else if f == TypeId::of::<ark_bls12_381::Fr>() {
            Some(Self::Bls12_381)
        } else {
            None
        }
    }

    /// [`Self::of_field`], as an error for a field of no supported curve.
    pub fn of_field_or_err<F: 'static>() -> Result<Self> {
        Self::of_field::<F>().with_context(|| {
            format!(
                "{} is not the scalar field of a supported curve",
                std::any::type_name::<F>()
            )
        })
    }

    /// Refuse data made for another curve, naming both.
    pub fn ensure_is(self, expected: CurveKind, what: &str) -> Result<()> {
        if self != expected {
            bail!("{what} is for {self}, but this run uses {expected}");
        }
        Ok(())
    }

    /// The curve to use when one may be both requested and recorded in a file: the recorded one,
    /// unless a different one was explicitly requested.
    pub fn resolve(requested: Option<CurveKind>, recorded: CurveKind, what: &str) -> Result<Self> {
        match requested {
            Some(requested) => {
                recorded.ensure_is(requested, what)?;
                Ok(requested)
            }
            None => Ok(recorded),
        }
    }
}

impl fmt::Display for CurveKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Bn254 => "BN254",
            Self::Bls12_381 => "BLS12-381",
        })
    }
}

/// A curve the prover can run over: its field and commitment schemes, as types.
pub trait ProvingCurve: 'static + Send + Sync {
    /// The runtime name of this curve.
    const KIND: CurveKind;

    /// The pairing-friendly curve.
    type Pairing: Pairing<ScalarField = Self::F>;

    /// The field everything is proven over: the curve's scalar field.
    type F: PrimeField + MappableElement;

    /// HyperKZG over the curve, computed on the CPU.
    type Pcs: CommitmentScheme<Field = Self::F> + SrsSetup + fmt::Debug + 'static;

    /// HyperKZG over the curve, with commitments and openings on the GPU. Proofs and keys are
    /// interchangeable with [`Self::Pcs`]'s, but parameters record the scheme's type name, so a
    /// setup made with one is refused by the other.
    #[cfg(feature = "cuda")]
    type GpuPcs: CommitmentScheme<Field = Self::F> + SrsSetup + fmt::Debug + 'static;
}

/// BN254, as a [`ProvingCurve`].
pub struct Bn254;

impl ProvingCurve for Bn254 {
    const KIND: CurveKind = CurveKind::Bn254;
    type Pairing = ark_bn254::Bn254;
    type F = ark_bn254::Fr;
    type Pcs = HyperKZG<ark_bn254::Bn254>;
    #[cfg(feature = "cuda")]
    type GpuPcs = dp_crypto::arkyper::HyperKZGGpu<ark_bn254::Bn254>;
}

/// BLS12-381, as a [`ProvingCurve`].
pub struct Bls12_381;

impl ProvingCurve for Bls12_381 {
    const KIND: CurveKind = CurveKind::Bls12_381;
    type Pairing = ark_bls12_381::Bls12_381;
    type F = ark_bls12_381::Fr;
    type Pcs = HyperKZG<ark_bls12_381::Bls12_381>;
    #[cfg(feature = "cuda")]
    type GpuPcs = dp_crypto::arkyper::HyperKZGGpu<ark_bls12_381::Bls12_381>;
}

/// Run `body` with the type `$c` bound to the [`ProvingCurve`] that `$kind` names.
///
/// ```ignore
/// with_curve!(curve, C => run::<C>(args))
/// ```
#[macro_export]
macro_rules! with_curve {
    ($kind:expr, $c:ident => $body:expr) => {
        match $kind {
            $crate::curve::CurveKind::Bn254 => {
                type $c = $crate::curve::Bn254;
                $body
            }
            $crate::curve::CurveKind::Bls12_381 => {
                type $c = $crate::curve::Bls12_381;
                $body
            }
        }
    };
}

/// Run each named test function, generic over `C: ProvingCurve`, once per curve: `name` becomes
/// the tests `name::bn254` and `name::bls12_381`.
#[cfg(test)]
macro_rules! test_on_each_curve {
    ($($test:ident),* $(,)?) => {
        $(
            mod $test {
                #[test]
                fn bn254() {
                    super::$test::<$crate::curve::Bn254>()
                }
                #[test]
                fn bls12_381() {
                    super::$test::<$crate::curve::Bls12_381>()
                }
            }
        )*
    };
}
#[cfg(test)]
pub(crate) use test_on_each_curve;

/// The default curve, [`CurveKind::default`].
pub type DefaultCurve = Bn254;

/// The default curve's pairing. Like the other aliases below, for tests, benches and examples:
/// binaries choose a curve at runtime.
pub type Curve = <DefaultCurve as ProvingCurve>::Pairing;

/// The default curve's scalar field.
///
/// Named directly rather than as a projection, which trait impls can't be written for;
/// `_SAME_FIELD` checks that the two agree.
pub type F = ark_bn254::Fr;

const _SAME_FIELD: fn(F) -> <DefaultCurve as ProvingCurve>::F = |f| f;

/// HyperKZG over the default curve, on the CPU.
pub type Pcs = <DefaultCurve as ProvingCurve>::Pcs;

/// HyperKZG over the default curve, on the GPU.
#[cfg(feature = "cuda")]
pub type GpuPcs = <DefaultCurve as ProvingCurve>::GpuPcs;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags_round_trip() {
        for kind in [CurveKind::Bn254, CurveKind::Bls12_381] {
            assert_eq!(CurveKind::from_byte(kind.to_byte()).unwrap(), kind);
            let tagged = kind.tagged(b"payload");
            assert_eq!(
                CurveKind::split_tag(&tagged).unwrap(),
                (kind, &b"payload"[..])
            );
        }
        assert!(CurveKind::from_byte(7).is_err());
        assert!(CurveKind::split_tag(&[]).is_err());
    }

    #[test]
    fn default_is_bn254() {
        assert_eq!(CurveKind::default(), CurveKind::Bn254);
        assert_eq!(<DefaultCurve as ProvingCurve>::KIND, CurveKind::default());
    }

    #[test]
    fn resolve_prefers_the_recorded_curve_and_refuses_a_conflict() {
        let bls = CurveKind::Bls12_381;
        assert_eq!(CurveKind::resolve(None, bls, "x").unwrap(), bls);
        assert_eq!(CurveKind::resolve(Some(bls), bls, "x").unwrap(), bls);
        let err = CurveKind::resolve(Some(CurveKind::Bn254), bls, "the parameters")
            .unwrap_err()
            .to_string();
        assert!(err.contains("BLS12-381") && err.contains("BN254"), "{err}");
    }

    #[test]
    fn with_curve_binds_the_named_curve() {
        for kind in [CurveKind::Bn254, CurveKind::Bls12_381] {
            assert_eq!(crate::with_curve!(kind, C => C::KIND), kind);
        }
    }
}
