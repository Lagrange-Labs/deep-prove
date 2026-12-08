//! The BLS12-381 loader: the SRS from a Zcash `powersoftau` challenge transcript.
//!
//! A ceremony never reveals τ: it outputs `[τ^i]G1` and `[τ^i]G2`, and τ is the product of every
//! participant's secret, so as long as one participant discarded theirs nobody can reconstruct
//! it. HyperKZG needs only the first `n + 1` G1 powers and `[1]G2`, `[τ]G2` (it never uses the
//! hiding `gamma` powers), so those are all that is read.
//!
//! # File format
//!
//! The "challenge" format of the Zcash `powersoftau` tool, in which BLS12-381 ceremonies are
//! distributed, for example:
//! - Zcash's Powers of Tau, `2^21` powers: the final challenge is the last accumulator of the
//!   transcript the ceremony published, after its random beacon;
//! - the Perpetual Powers of Tau used by Filecoin, `2^27` powers (`challenge_19`).
//!
//! The layout is:
//!
//! ```text
//! hash      64 bytes, BLAKE2b of the previous contribution
//! τ·G1      2^(n+1) - 1 points
//! τ·G2      2^n points
//! α·τ·G1    2^n points
//! β·τ·G1    2^n points
//! β·G2      1 point
//! ```
//!
//! There is no header: `n` follows from the file size. Points are affine and uncompressed, in the
//! Zcash encoding: coordinates big-endian, G2 coordinates `c1` then `c0`, and the top three bits
//! of the first byte are flags (compressed, infinity, sign), all clear in a challenge file. The
//! compressed "response" files are not supported. Only `τ·G1` and the first two `τ·G2` points are
//! read; the `phase1radix2m*` files, in the Lagrange basis, are not this format.

use std::{fs::File, ops::Range, path::Path, sync::Arc};

use anyhow::{Context, Result, bail, ensure};
use ark_bls12_381::{Bls12_381, Fq, Fq2, Fr, G1Affine, G1Projective, G2Affine};
use ark_ec::{AffineRepr, VariableBaseMSM, pairing::Pairing};
use ark_ff::{BigInt, Field, PrimeField, UniformRand, Zero};
use ark_poly_commit::kzg10::{Powers, VerifierKey};
use ark_std::rand::{
    SeedableRng,
    rngs::{OsRng, StdRng},
};
use dp_crypto::arkyper::{HyperKZGProverKey, HyperKZGVerifierKey};
use memmap2::Mmap;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use tracing::{info, warn};

/// The BLAKE2b hash a challenge file starts with.
const HASH_BYTES: usize = 64;
/// Bytes per BLS12-381 base field element.
const FQ_BYTES: usize = 48;
const G1_BYTES: usize = 2 * FQ_BYTES;
const G2_BYTES: usize = 4 * FQ_BYTES;
/// Flag bits of the first byte of a Zcash point encoding.
const COMPRESSED: u8 = 1 << 7;
const INFINITY: u8 = 1 << 6;
const SIGN: u8 = 1 << 5;

/// A ceremony transcript, mapped and hashed but not yet parsed: how many powers are needed is
/// only known once the model's largest polynomial is.
#[derive(Clone, derive_more::Debug)]
pub struct Ceremony {
    /// File name, for the record: the digest is what identifies the transcript.
    pub name: String,
    /// SHA-256 of the whole file (`sha256sum`), to compare with the digest published for the
    /// transcript.
    pub digest: [u8; 32],
    #[debug(skip)]
    map: Arc<Mmap>,
}

impl Ceremony {
    /// Map and hash the transcript at `path`, checking it against `expected_digest` when given.
    ///
    /// Without an expected digest the file is still checked to be a well-formed set of powers of
    /// *some* τ, but nothing ties it to a public ceremony: whoever produced it may know τ.
    pub fn open(path: impl AsRef<Path>, expected_digest: Option<[u8; 32]>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: read-only mapping. The file is hashed and parsed through this one mapping, so
        // the bytes checked against the digest are the bytes used, unless the file is modified
        // concurrently, in which case the pairing check still rejects inconsistent powers.
        let map =
            unsafe { Mmap::map(&file) }.with_context(|| format!("mapping {}", path.display()))?;
        // Fail on a file of the wrong shape before reading all of it.
        Layout::of(map.len()).with_context(|| path.display().to_string())?;

        info!("Hashing {} ({} bytes)", path.display(), map.len());
        let digest: [u8; 32] = Sha256::digest(&map[..]).into();
        match expected_digest {
            Some(expected) => ensure!(
                digest == expected,
                "{}: SHA-256 digest is {}, expected {}",
                path.display(),
                hex::encode(digest),
                hex::encode(expected)
            ),
            None => warn!(
                "{} is not checked against a published digest ({}): it is a well-formed \
                 powers-of-tau, but nothing ties it to a public ceremony",
                path.display(),
                hex::encode(digest)
            ),
        }
        let name = path
            .file_name()
            .unwrap_or(path.as_os_str())
            .to_string_lossy()
            .into_owned();
        Ok(Self {
            name,
            digest,
            map: Arc::new(map),
        })
    }

    /// The HyperKZG keys for polynomials of up to `max_num_vars` variables, mirroring what
    /// `HyperKZGSRS::setup(.., 1 << max_num_vars).trim(1 << max_num_vars)` produces from a fresh
    /// τ — minus the hiding powers, which HyperKZG never uses.
    pub fn hyperkzg_keys(
        &self,
        max_num_vars: usize,
    ) -> Result<(HyperKZGProverKey<Bls12_381>, HyperKZGVerifierKey<Bls12_381>)> {
        // `trim` bumps a degree of 1 to 2, and keeps `degree + 1` powers.
        let degree = (1usize << max_num_vars).max(2);
        let points = Transcript::parse(&self.map)?.powers(degree + 1)?;
        let g = points.g1[0];
        let kzg_vk = VerifierKey {
            g,
            gamma_g: G1Affine::zero(),
            h: points.h,
            beta_h: points.beta_h,
            prepared_h: points.h.into(),
            prepared_beta_h: points.beta_h.into(),
        };
        let kzg_pk = Powers {
            powers_of_g: points.g1.into(),
            powers_of_gamma_g: Vec::new().into(),
        };
        Ok((HyperKZGProverKey { kzg_pk }, HyperKZGVerifierKey { kzg_vk }))
    }
}

/// Where the sections the loader reads sit in a challenge file of `2^power` G2 powers.
#[derive(Debug, PartialEq, Eq)]
struct Layout {
    power: u32,
    tau_g1: Range<usize>,
    tau_g2: Range<usize>,
}

impl Layout {
    /// The layout of `power`, and the size of a file with that layout. `None` if it overflows.
    fn with_power(power: u32) -> Option<(Self, usize)> {
        let n = 1usize.checked_shl(power)?;
        let g1_end = (2 * n - 1).checked_mul(G1_BYTES)?.checked_add(HASH_BYTES)?;
        let g2_end = n.checked_mul(G2_BYTES)?.checked_add(g1_end)?;
        let size = n
            .checked_mul(2 * G1_BYTES)?
            .checked_add(g2_end)?
            .checked_add(G2_BYTES)?;
        Some((
            Self {
                power,
                tau_g1: HASH_BYTES..g1_end,
                tau_g2: g1_end..g2_end,
            },
            size,
        ))
    }

    /// The layout of a challenge file of `len` bytes.
    fn of(len: usize) -> Result<Self> {
        (0..usize::BITS)
            .map_while(Self::with_power)
            .find_map(|(layout, size)| (size == len).then_some(layout))
            .with_context(|| {
                format!(
                    "{len} bytes is not the size of an uncompressed powers-of-tau challenge file \
                     (a compressed response file is not supported)"
                )
            })
    }
}

/// The point sections of a mapped transcript.
struct Transcript<'a> {
    /// The base-2 log of the number of G2 powers.
    power: u32,
    tau_g1: &'a [u8],
    tau_g2: &'a [u8],
}

/// Validated powers: `g1[i] = [τ^i]G1`, `h = [1]G2`, `beta_h = [τ]G2`.
struct Points {
    g1: Vec<G1Affine>,
    h: G2Affine,
    beta_h: G2Affine,
}

impl<'a> Transcript<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self> {
        let layout = Layout::of(bytes.len())?;
        Ok(Self {
            power: layout.power,
            tau_g1: &bytes[layout.tau_g1],
            tau_g2: &bytes[layout.tau_g2],
        })
    }

    /// The first `count` G1 powers and the first two G2 powers, checked to be what they claim.
    fn powers(&self, count: usize) -> Result<Points> {
        let available = self.tau_g1.len() / G1_BYTES;
        ensure!(
            count <= available,
            "the transcript has {available} G1 powers (power {}), {count} are needed; use a \
             larger one",
            self.power
        );
        ensure!(count >= 2, "at least two powers are needed");

        info!("Reading {count} powers of tau");
        let g1 = self.tau_g1[..count * G1_BYTES]
            .par_chunks_exact(G1_BYTES)
            .enumerate()
            .map(|(i, bytes)| g1(bytes).with_context(|| format!("τ^{i}·G1")))
            .collect::<Result<Vec<_>>>()?;
        let h = g2(&self.tau_g2[..G2_BYTES]).context("G2 generator")?;
        let beta_h = g2(&self.tau_g2[G2_BYTES..2 * G2_BYTES]).context("τ·G2")?;

        ensure!(
            g1[0] == G1Affine::generator() && h == G2Affine::generator(),
            "the transcript does not start from the standard BLS12-381 generators"
        );
        ensure!(beta_h != h, "τ = 1: degenerate transcript");

        check_consistency(&g1, h, beta_h)?;
        Ok(Points { g1, h, beta_h })
    }
}

/// Check that `g1` holds successive powers of the τ behind `beta_h = [τ]h`, i.e. that
/// `e(g1[i+1], h) = e(g1[i], beta_h)` for every `i`.
///
/// Batched with powers of a random `ρ`: `e(Σ ρ^i·g1[i+1], h) = e(Σ ρ^i·g1[i], beta_h)`. A
/// transcript failing any single equation passes the batch with probability at most
/// `count / |Fr|`.
fn check_consistency(g1: &[G1Affine], h: G2Affine, beta_h: G2Affine) -> Result<()> {
    let mut rng = StdRng::from_rng(OsRng).context("seeding consistency check")?;
    let rho = Fr::rand(&mut rng);
    let n = g1.len() - 1;
    let mut rhos = Vec::with_capacity(n);
    let mut acc = Fr::ONE;
    for _ in 0..n {
        rhos.push(acc);
        acc *= rho;
    }
    let shifted = G1Projective::msm_unchecked(&g1[1..], &rhos);
    let base = G1Projective::msm_unchecked(&g1[..n], &rhos);
    ensure!(
        Bls12_381::multi_pairing([shifted, -base], [h, beta_h]).is_zero(),
        "the G1 powers are not successive powers of the τ in τ·G2"
    );
    Ok(())
}

/// The flag bits of a point encoding starting with `first`: all must be clear in a challenge
/// file.
fn check_flags(first: u8) -> Result<()> {
    ensure!(
        first & COMPRESSED == 0,
        "compressed point: this is a response file, not a challenge file"
    );
    ensure!(first & INFINITY == 0, "point at infinity");
    ensure!(first & SIGN == 0, "sign flag set on an uncompressed point");
    Ok(())
}

/// A base field element, big-endian, in canonical (non-Montgomery) form.
fn fq(bytes: &[u8]) -> Result<Fq> {
    let limbs: [u64; 6] = std::array::from_fn(|i| {
        let end = FQ_BYTES - 8 * i;
        u64::from_be_bytes(bytes[end - 8..end].try_into().expect("8 bytes"))
    });
    Fq::from_bigint(BigInt(limbs)).context("coordinate is not reduced")
}

/// `bytes` with the flag bits of its first byte cleared, so that it reads as a coordinate.
fn without_flags(bytes: &[u8]) -> [u8; FQ_BYTES] {
    let mut coordinate: [u8; FQ_BYTES] = bytes[..FQ_BYTES].try_into().expect("48 bytes");
    coordinate[0] &= !(COMPRESSED | INFINITY | SIGN);
    coordinate
}

fn g1(bytes: &[u8]) -> Result<G1Affine> {
    check_flags(bytes[0])?;
    let x = fq(&without_flags(bytes))?;
    let y = fq(&bytes[FQ_BYTES..])?;
    let point = G1Affine::new_unchecked(x, y);
    ensure!(
        point.is_on_curve() && point.is_in_correct_subgroup_assuming_on_curve(),
        "not a point of the BLS12-381 G1 group"
    );
    Ok(point)
}

fn g2(bytes: &[u8]) -> Result<G2Affine> {
    check_flags(bytes[0])?;
    let x = Fq2::new(
        fq(&bytes[FQ_BYTES..2 * FQ_BYTES])?,
        fq(&without_flags(bytes))?,
    );
    let y = Fq2::new(
        fq(&bytes[3 * FQ_BYTES..])?,
        fq(&bytes[2 * FQ_BYTES..3 * FQ_BYTES])?,
    );
    if x.is_zero() && y.is_zero() {
        bail!("point at infinity");
    }
    let point = G2Affine::new_unchecked(x, y);
    ensure!(
        point.is_on_curve() && point.is_in_correct_subgroup_assuming_on_curve(),
        "not a point of the BLS12-381 G2 group"
    );
    Ok(point)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::Write;

    use ark_bls12_381::G2Projective;
    use ark_ec::{CurveGroup, scalar_mul::ScalarMul};
    use ark_ff::BigInteger;

    use super::*;

    /// Encode a base field element the way the challenge format does: canonical, big-endian.
    fn put_fq(out: &mut Vec<u8>, x: Fq) {
        out.extend_from_slice(&x.into_bigint().to_bytes_be());
    }

    fn put_g1(out: &mut Vec<u8>, p: &G1Affine) {
        put_fq(out, p.x);
        put_fq(out, p.y);
    }

    fn put_g2(out: &mut Vec<u8>, p: &G2Affine) {
        for c in [p.x.c1, p.x.c0, p.y.c1, p.y.c0] {
            put_fq(out, c);
        }
    }

    fn powers(tau: Fr, n: usize) -> Vec<Fr> {
        let mut acc = Fr::ONE;
        (0..n)
            .map(|_| {
                let p = acc;
                acc *= tau;
                p
            })
            .collect()
    }

    /// Write a well-formed challenge file for `tau`, with `2^power` G2 powers. `g2_tau`, when
    /// given, replaces τ in the G2 section, to produce an inconsistent transcript.
    ///
    /// α and β, which the loader ignores, are 1: their sections repeat the first τ powers.
    pub(crate) fn write_transcript(path: &Path, tau: Fr, power: u32, g2_tau: Option<Fr>) {
        let n = 1usize << power;
        let g1s = G1Projective::from(G1Affine::generator()).batch_mul(&powers(tau, 2 * n - 1));
        let g2s =
            G2Projective::from(G2Affine::generator()).batch_mul(&powers(g2_tau.unwrap_or(tau), n));

        let mut file = vec![0xa5; HASH_BYTES];
        g1s.iter().for_each(|p| put_g1(&mut file, p));
        g2s.iter().for_each(|p| put_g2(&mut file, p));
        for _alpha_beta in 0..2 {
            g1s[..n].iter().for_each(|p| put_g1(&mut file, p));
        }
        put_g2(&mut file, &G2Affine::generator());
        assert_eq!(Layout::with_power(power).unwrap().1, file.len());
        std::fs::File::create(path)
            .unwrap()
            .write_all(&file)
            .unwrap();
    }

    fn keys(
        path: &Path,
        max_num_vars: usize,
    ) -> Result<(HyperKZGProverKey<Bls12_381>, HyperKZGVerifierKey<Bls12_381>)> {
        Ceremony::open(path, None)?.hyperkzg_keys(max_num_vars)
    }

    /// The layout documented for Filecoin's `challenge_19`, 2^27 powers.
    #[test]
    fn layout_matches_the_filecoin_transcript() {
        let layout = Layout::of(77_309_411_488).unwrap();
        assert_eq!(
            layout,
            Layout {
                power: 27,
                tau_g1: 64..25_769_803_744,
                tau_g2: 25_769_803_744..51_539_607_520,
            }
        );
    }

    /// The layout of Zcash's final Powers of Tau challenge, 2^21 powers.
    #[test]
    fn layout_matches_the_zcash_transcript() {
        let layout = Layout::of(1_207_959_712).unwrap();
        assert_eq!(
            layout,
            Layout {
                power: 21,
                tau_g1: 64..402_653_152,
                tau_g2: 402_653_152..805_306_336,
            }
        );
    }

    #[test]
    fn reads_the_powers_of_the_transcripts_tau() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("challenge");
        let tau = Fr::from(123456789u64);
        write_transcript(&path, tau, 4, None);

        let (pk, vk) = keys(&path, 3).unwrap();
        let g1 = pk.g1_powers();
        assert_eq!(g1.len(), (1 << 3) + 1);
        let mut acc = Fr::ONE;
        for p in g1 {
            assert_eq!(*p, (G1Affine::generator() * acc).into_affine());
            acc *= tau;
        }
        assert_eq!(vk.kzg_vk.g, G1Affine::generator());
        assert_eq!(vk.kzg_vk.h, G2Affine::generator());
        assert_eq!(
            vk.kzg_vk.beta_h,
            (G2Affine::generator() * tau).into_affine()
        );
    }

    /// The reference point encodings: the standard generators, as the Zcash/`bls12_381`
    /// serialization writes them, uncompressed.
    #[test]
    fn decodes_the_zcash_encoding_of_the_generators() {
        let g1_hex = "17f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb\
                      08b3f481e3aaa0f1a09e30ed741d8ae4fcf5e095d5d00af600db18cb2c04b3edd03cc744a2888ae40caa232946c5e7e1";
        let g2_hex = "13e02b6052719f607dacd3a088274f65596bd0d09920b61ab5da61bbdc7f5049334cf11213945d57e5ac7d055d042b7e\
                      024aa2b2f08f0a91260805272dc51051c6e47ad4fa403b02b4510b647ae3d1770bac0326a805bbefd48056c8c121bdb8\
                      0606c4a02ea734cc32acd2b02bc28b99cb3e287e85a763af267492ab572e99ab3f370d275cec1da1aaa9075ff05f79be\
                      0ce5d527727d6e118cc9cdc6da2e351aadfd9baa8cbdd3a76d429a695160d12c923ac9cc3baca289e193548608b82801";
        assert_eq!(
            g1(&hex::decode(g1_hex).unwrap()).unwrap(),
            G1Affine::generator()
        );
        assert_eq!(
            g2(&hex::decode(g2_hex).unwrap()).unwrap(),
            G2Affine::generator()
        );
    }

    #[test]
    fn checks_the_published_digest() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("challenge");
        write_transcript(&path, Fr::from(7u64), 2, None);

        let digest = Ceremony::open(&path, None).unwrap().digest;
        assert_eq!(
            digest,
            <[u8; 32]>::from(Sha256::digest(std::fs::read(&path).unwrap()))
        );
        Ceremony::open(&path, Some(digest)).unwrap();
        let err = Ceremony::open(&path, Some([0; 32]))
            .unwrap_err()
            .to_string();
        assert!(err.contains("SHA-256 digest"), "{err}");
    }

    #[test]
    fn refuses_a_transcript_too_small() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("challenge");
        write_transcript(&path, Fr::from(7u64), 2, None);
        // 2^2 G2 powers mean 2^3 - 1 = 7 G1 powers; 2^3 + 1 = 9 are needed for 3 variables.
        keys(&path, 2).unwrap();
        let err = keys(&path, 3).unwrap_err().to_string();
        assert!(err.contains("larger one"), "{err}");
    }

    /// G1 and G2 powers of different τ: every point is valid on its own, only the pairing check
    /// can tell.
    #[test]
    fn refuses_inconsistent_powers() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("challenge");
        write_transcript(&path, Fr::from(7u64), 3, Some(Fr::from(8u64)));
        let err = format!("{:#}", keys(&path, 2).unwrap_err());
        assert!(err.contains("not successive powers"), "{err}");
    }

    /// Rewrite one byte of the transcript at `path`, then return the error loading it gives.
    fn corrupted(path: &Path, offset: usize, edit: impl FnOnce(&mut u8)) -> String {
        let mut bytes = std::fs::read(path).unwrap();
        edit(&mut bytes[offset]);
        std::fs::write(path, &bytes).unwrap();
        format!("{:#}", keys(path, 2).unwrap_err())
    }

    #[test]
    fn refuses_a_corrupted_point() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("challenge");
        write_transcript(&path, Fr::from(7u64), 3, None);
        // The last byte of the y coordinate of τ^2·G1.
        let err = corrupted(&path, HASH_BYTES + 3 * G1_BYTES - 1, |b| *b ^= 1);
        assert!(err.contains("τ^2·G1") && err.contains("G1 group"), "{err}");
    }

    #[test]
    fn refuses_flagged_points() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("challenge");
        for (flag, message) in [
            (COMPRESSED, "response file"),
            (INFINITY, "infinity"),
            (SIGN, "sign flag"),
        ] {
            write_transcript(&path, Fr::from(7u64), 2, None);
            let err = corrupted(&path, HASH_BYTES + G1_BYTES, |b| *b |= flag);
            assert!(err.contains("τ^1·G1") && err.contains(message), "{err}");
        }
    }

    #[test]
    fn refuses_other_files() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("challenge");
        std::fs::write(&path, b"not a transcript").unwrap();
        let err = format!("{:#}", Ceremony::open(&path, None).unwrap_err());
        assert!(err.contains("not the size"), "{err}");

        // One byte short of a valid transcript.
        write_transcript(&path, Fr::from(7u64), 2, None);
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        let err = format!("{:#}", Ceremony::open(&path, None).unwrap_err());
        assert!(err.contains("not the size"), "{err}");
    }

    /// Against a real ceremony file, e.g. Zcash's final challenge or Filecoin's `challenge_19`.
    #[test]
    #[ignore = "needs a downloaded transcript: set ZKML_TEST_CEREMONY to its path"]
    fn reads_a_real_transcript() {
        let path = std::env::var("ZKML_TEST_CEREMONY").expect("ZKML_TEST_CEREMONY");
        let ceremony = Ceremony::open(&path, None).unwrap();
        println!("{} {}", ceremony.name, hex::encode(ceremony.digest));
        ceremony.hyperkzg_keys(8).unwrap();
    }
}
