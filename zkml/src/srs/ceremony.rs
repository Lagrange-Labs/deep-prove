//! Loading the SRS from a public powers-of-tau ceremony transcript, in the format of the curve's
//! ceremonies:
//!
//! - BN254: the snarkjs `.ptau` format of the Perpetual Powers of Tau, identified by BLAKE2b-512
//!   ([`ptau`]);
//! - BLS12-381: the challenge format of the Zcash `powersoftau` tool, used by Zcash's and
//!   Filecoin's ceremonies, identified by SHA-256 ([`powersoftau`]).

use std::path::Path;

use anyhow::{Result, bail, ensure};

use crate::curve::CurveKind;

pub mod bls12_381;
pub mod bn254;

/// A ceremony transcript for one curve, mapped and hashed but not yet parsed: how many powers are
/// needed is only known once the model's largest polynomial is.
#[derive(Clone, Debug)]
pub enum Ceremony {
    Bn254(bn254::Ceremony),
    Bls12_381(bls12_381::Ceremony),
}

impl Ceremony {
    /// Map and hash the transcript of a `curve` ceremony at `path`, checking it against
    /// `expected_digest` when given: BLAKE2b-512 (64 bytes) for BN254, SHA-256 (32 bytes) for
    /// BLS12-381.
    pub fn open(
        path: impl AsRef<Path>,
        curve: CurveKind,
        expected_digest: Option<&[u8]>,
    ) -> Result<Self> {
        let len = Self::digest_len(curve);
        let expected = expected_digest
            .map(|d| {
                ensure!(
                    d.len() == len,
                    "a {curve} ceremony is identified by its {} digest, {len} bytes ({} hex \
                     characters); {} bytes were given",
                    Self::hash_name_of(curve),
                    2 * len,
                    d.len()
                );
                Ok(d)
            })
            .transpose()?;
        Ok(match curve {
            CurveKind::Bn254 => Self::Bn254(bn254::Ceremony::open(
                path,
                expected.map(|d| d.try_into().expect("length checked above")),
            )?),
            CurveKind::Bls12_381 => Self::Bls12_381(bls12_381::Ceremony::open(
                path,
                expected.map(|d| d.try_into().expect("length checked above")),
            )?),
        })
    }

    /// The curve this transcript is for.
    pub fn curve(&self) -> CurveKind {
        match self {
            Self::Bn254(_) => CurveKind::Bn254,
            Self::Bls12_381(_) => CurveKind::Bls12_381,
        }
    }

    /// File name, for the record: the digest is what identifies the transcript.
    pub fn name(&self) -> &str {
        match self {
            Self::Bn254(c) => &c.name,
            Self::Bls12_381(c) => &c.name,
        }
    }

    /// The digest of the whole file, to compare with the one published for it.
    pub fn digest(&self) -> &[u8] {
        match self {
            Self::Bn254(c) => &c.digest,
            Self::Bls12_381(c) => &c.digest,
        }
    }

    /// The hash [`Self::digest`] is computed with.
    pub fn hash_name(&self) -> &'static str {
        Self::hash_name_of(self.curve())
    }

    fn hash_name_of(curve: CurveKind) -> &'static str {
        match curve {
            CurveKind::Bn254 => "BLAKE2b",
            CurveKind::Bls12_381 => "SHA-256",
        }
    }

    fn digest_len(curve: CurveKind) -> usize {
        match curve {
            CurveKind::Bn254 => 64,
            CurveKind::Bls12_381 => 32,
        }
    }

    /// The BN254 transcript, or an error naming the curve this one is for.
    pub(crate) fn bn254(&self) -> Result<&bn254::Ceremony> {
        match self {
            Self::Bn254(c) => Ok(c),
            other => bail!(
                "the ceremony {} is for {}, not BN254",
                other.name(),
                other.curve()
            ),
        }
    }

    /// The BLS12-381 transcript, or an error naming the curve this one is for.
    pub(crate) fn bls12_381(&self) -> Result<&bls12_381::Ceremony> {
        match self {
            Self::Bls12_381(c) => Ok(c),
            other => bail!(
                "the ceremony {} is for {}, not BLS12-381",
                other.name(),
                other.curve()
            ),
        }
    }
}

/// Write a well-formed transcript of a `curve` ceremony with known `tau` and `2^power` G2 powers,
/// in that curve's format.
#[cfg(test)]
pub(crate) fn write_for_tests(curve: CurveKind, path: &Path, tau: u64, power: u32) {
    match curve {
        CurveKind::Bn254 => bn254::tests::write_ptau(path, ark_bn254::Fr::from(tau), power, None),
        CurveKind::Bls12_381 => {
            bls12_381::tests::write_transcript(path, ark_bls12_381::Fr::from(tau), power, None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opens_the_format_of_each_curve() {
        let dir = tempfile::tempdir().unwrap();

        let ptau = dir.path().join("bn.ptau");
        bn254::tests::write_ptau(&ptau, ark_bn254::Fr::from(5u64), 2, None);
        let c = Ceremony::open(&ptau, CurveKind::Bn254, None).unwrap();
        assert_eq!(
            (c.curve(), c.hash_name(), c.digest().len()),
            (CurveKind::Bn254, "BLAKE2b", 64)
        );
        assert!(c.bn254().is_ok());
        let err = c.bls12_381().unwrap_err().to_string();
        assert!(err.contains("for BN254, not BLS12-381"), "{err}");
        // The other curve's loader refuses the file rather than misreading it.
        assert!(Ceremony::open(&ptau, CurveKind::Bls12_381, None).is_err());

        let challenge = dir.path().join("challenge");
        bls12_381::tests::write_transcript(&challenge, ark_bls12_381::Fr::from(5u64), 2, None);
        let c = Ceremony::open(&challenge, CurveKind::Bls12_381, None).unwrap();
        assert_eq!(
            (c.curve(), c.hash_name(), c.digest().len()),
            (CurveKind::Bls12_381, "SHA-256", 32)
        );
        assert!(c.bn254().is_err());
        assert!(Ceremony::open(&challenge, CurveKind::Bn254, None).is_err());
    }

    #[test]
    fn refuses_a_digest_of_the_other_hash() {
        let dir = tempfile::tempdir().unwrap();
        let ptau = dir.path().join("bn.ptau");
        bn254::tests::write_ptau(&ptau, ark_bn254::Fr::from(5u64), 2, None);
        let err = Ceremony::open(&ptau, CurveKind::Bn254, Some(&[0; 32]))
            .unwrap_err()
            .to_string();
        assert!(err.contains("BLAKE2b") && err.contains("128 hex"), "{err}");
    }
}
