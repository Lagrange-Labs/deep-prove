//! The BN254 loader: the SRS from a snarkjs `.ptau` powers-of-tau transcript.
//!
//! A ceremony never reveals τ: it outputs `[τ^i]G1` and `[τ^i]G2`, and τ is the product of every
//! participant's secret, so as long as one participant discarded theirs nobody can reconstruct
//! it. HyperKZG needs only the first `n + 1` G1 powers and `[1]G2`, `[τ]G2` (it never uses the
//! hiding `gamma` powers), so those are all that is read.
//!
//! # File format
//!
//! The snarkjs `.ptau` format, which the BN254 ceremonies in common use (Perpetual Powers of Tau
//! and the Hermez files built on it) are distributed in:
//!
//! ```text
//! magic        "ptau"
//! version      u32 LE (1)
//! n_sections   u32 LE
//! sections     n_sections × { id: u32 LE, size: u64 LE, data: size bytes }, in any order
//!
//! section 1    header: n8 u32 (bytes per base field element), prime (n8 bytes LE),
//!              power u32, ceremony power u32
//! section 2    τ·G1: 2^(power+1) - 1 points
//! section 3    τ·G2: 2^power points
//! ```
//!
//! Points are affine, uncompressed, coordinates little-endian in Montgomery form; G2 coordinates
//! are `c0` then `c1`. Other sections (α, β, contributions, Lagrange bases) are ignored.

use std::{collections::HashMap, fs::File, path::Path, sync::Arc};

use anyhow::{Context, Result, bail, ensure};
use ark_bn254::{Bn254, Fq, Fq2, Fr, G1Affine, G1Projective, G2Affine};
use ark_ec::{AffineRepr, VariableBaseMSM, pairing::Pairing};
use ark_ff::{BigInt, BigInteger, Field, PrimeField, UniformRand, Zero};
use ark_poly_commit::kzg10::{Powers, VerifierKey};
use ark_std::rand::{
    SeedableRng,
    rngs::{OsRng, StdRng},
};
use blake2::{Blake2b512, Digest};
use dp_crypto::arkyper::{HyperKZGProverKey, HyperKZGVerifierKey};
use memmap2::Mmap;
use rayon::prelude::*;
use tracing::{info, warn};

const MAGIC: &[u8; 4] = b"ptau";
const HEADER: u32 = 1;
const TAU_G1: u32 = 2;
const TAU_G2: u32 = 3;
/// Bytes per BN254 base field element.
const N8: usize = 32;
const G1_BYTES: usize = 2 * N8;
const G2_BYTES: usize = 4 * N8;

/// A ceremony transcript, mapped and hashed but not yet parsed: how many powers are needed is
/// only known once the model's largest polynomial is.
#[derive(Clone, derive_more::Debug)]
pub struct Ceremony {
    /// File name, for the record: the digest is what identifies the transcript.
    pub name: String,
    /// BLAKE2b-512 of the whole file, the digest the ceremonies publish (`b2sum`).
    pub digest: [u8; 64],
    #[debug(skip)]
    map: Arc<Mmap>,
}

impl Ceremony {
    /// Map and hash the transcript at `path`, checking it against `expected_digest` when given.
    ///
    /// Without an expected digest the file is still checked to be a well-formed set of powers of
    /// *some* τ, but nothing ties it to a public ceremony: whoever produced it may know τ.
    pub fn open(path: impl AsRef<Path>, expected_digest: Option<[u8; 64]>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: read-only mapping. The file is hashed and parsed through this one mapping, so
        // the bytes checked against the digest are the bytes used, unless the file is modified
        // concurrently, in which case the pairing check still rejects inconsistent powers.
        let map =
            unsafe { Mmap::map(&file) }.with_context(|| format!("mapping {}", path.display()))?;
        // The section table first, so another kind of file fails before tens of gigabytes are
        // hashed.
        Transcript::parse(&map).with_context(|| format!("reading {}", path.display()))?;
        let digest: [u8; 64] = Blake2b512::digest(&map[..]).into();
        match expected_digest {
            Some(expected) => ensure!(
                digest == expected,
                "{}: BLAKE2b digest is {}, expected {}",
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
    ) -> Result<(HyperKZGProverKey<Bn254>, HyperKZGVerifierKey<Bn254>)> {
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

/// The section table of a mapped transcript.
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
        let mut cursor = Cursor(bytes);
        ensure!(
            cursor.take(4)? == MAGIC,
            "not a powers-of-tau (.ptau) file: bad magic"
        );
        let version = cursor.u32()?;
        ensure!(version == 1, "unsupported .ptau version {version}");
        let n_sections = cursor.u32()?;

        let mut sections = HashMap::new();
        for _ in 0..n_sections {
            let id = cursor.u32()?;
            let size = usize::try_from(cursor.u64()?).context("section too large")?;
            let data = cursor
                .take(size)
                .with_context(|| format!("section {id} is truncated"))?;
            ensure!(
                sections.insert(id, data).is_none(),
                "section {id} appears twice"
            );
        }
        let section = |id: u32| {
            sections
                .get(&id)
                .copied()
                .with_context(|| format!("missing section {id}"))
        };

        let mut header = Cursor(section(HEADER)?);
        let n8 = header.u32()? as usize;
        ensure!(
            n8 == N8,
            "field elements of {n8} bytes: not a BN254 transcript"
        );
        let prime = header.take(N8)?;
        ensure!(
            prime == Fq::MODULUS.to_bytes_le().as_slice(),
            "the transcript's prime is not BN254's base field modulus"
        );
        let power = header.u32()?;
        ensure!(power < 64, "implausible power {power}");

        let (tau_g1, tau_g2) = (section(TAU_G1)?, section(TAU_G2)?);
        let n_g1 = (1usize << (power + 1)) - 1;
        let n_g2 = 1usize << power;
        ensure!(
            tau_g1.len() == n_g1 * G1_BYTES && tau_g2.len() == n_g2 * G2_BYTES,
            "section sizes do not match power {power}"
        );
        Ok(Self {
            power,
            tau_g1,
            tau_g2,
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
            "the transcript does not start from the standard BN254 generators"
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
        Bn254::multi_pairing([shifted, -base], [h, beta_h]).is_zero(),
        "the G1 powers are not successive powers of the τ in τ·G2"
    );
    Ok(())
}

/// A base field element in little-endian Montgomery form.
fn fq(bytes: &[u8]) -> Result<Fq> {
    let limbs: [u64; 4] = std::array::from_fn(|i| {
        u64::from_le_bytes(bytes[8 * i..8 * (i + 1)].try_into().expect("8 bytes"))
    });
    let repr = BigInt(limbs);
    ensure!(repr < Fq::MODULUS, "coordinate is not reduced");
    Ok(Fq::new_unchecked(repr))
}

fn g1(bytes: &[u8]) -> Result<G1Affine> {
    let (x, y) = (fq(&bytes[..N8])?, fq(&bytes[N8..])?);
    if x.is_zero() && y.is_zero() {
        bail!("point at infinity");
    }
    let point = G1Affine::new_unchecked(x, y);
    ensure!(
        point.is_on_curve() && point.is_in_correct_subgroup_assuming_on_curve(),
        "not a point of the BN254 G1 group"
    );
    Ok(point)
}

fn g2(bytes: &[u8]) -> Result<G2Affine> {
    let x = Fq2::new(fq(&bytes[..N8])?, fq(&bytes[N8..2 * N8])?);
    let y = Fq2::new(fq(&bytes[2 * N8..3 * N8])?, fq(&bytes[3 * N8..])?);
    if x.is_zero() && y.is_zero() {
        bail!("point at infinity");
    }
    let point = G2Affine::new_unchecked(x, y);
    ensure!(
        point.is_on_curve() && point.is_in_correct_subgroup_assuming_on_curve(),
        "not a point of the BN254 G2 group"
    );
    Ok(point)
}

/// Sequential little-endian reads over a byte slice.
struct Cursor<'a>(&'a [u8]);

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(self.0.len() >= n, "unexpected end of file");
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        Ok(head)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::Write;

    use ark_bn254::G2Projective;
    use ark_ec::CurveGroup;

    use super::*;

    /// Encode a base field element the way `.ptau` does: Montgomery form, little-endian.
    fn put_fq(out: &mut Vec<u8>, x: Fq) {
        for limb in x.0.0 {
            out.extend_from_slice(&limb.to_le_bytes());
        }
    }

    /// Write a well-formed `.ptau` for `tau`, with `2^power` G2 powers. `g2_tau`, when given,
    /// replaces τ in the G2 section, to produce an inconsistent transcript.
    pub(crate) fn write_ptau(path: &Path, tau: Fr, power: u32, g2_tau: Option<Fr>) {
        let n_g1 = (1usize << (power + 1)) - 1;
        let n_g2 = 1usize << power;
        let powers = |tau: Fr, n: usize| {
            let mut acc = Fr::ONE;
            (0..n)
                .map(|_| {
                    let p = acc;
                    acc *= tau;
                    p
                })
                .collect::<Vec<_>>()
        };
        let g1s = G1Projective::normalize_batch(
            &powers(tau, n_g1)
                .into_par_iter()
                .map(|t| G1Affine::generator() * t)
                .collect::<Vec<_>>(),
        );
        let g2s = G2Projective::normalize_batch(
            &powers(g2_tau.unwrap_or(tau), n_g2)
                .into_par_iter()
                .map(|t| G2Affine::generator() * t)
                .collect::<Vec<_>>(),
        );

        let mut header = Vec::new();
        header.extend_from_slice(&(N8 as u32).to_le_bytes());
        header.extend_from_slice(&Fq::MODULUS.to_bytes_le());
        header.extend_from_slice(&power.to_le_bytes());
        header.extend_from_slice(&28u32.to_le_bytes());
        let mut tau_g1 = Vec::new();
        for p in &g1s {
            put_fq(&mut tau_g1, p.x);
            put_fq(&mut tau_g1, p.y);
        }
        let mut tau_g2 = Vec::new();
        for p in &g2s {
            for c in [p.x.c0, p.x.c1, p.y.c0, p.y.c1] {
                put_fq(&mut tau_g2, c);
            }
        }

        let mut file = Vec::new();
        file.extend_from_slice(MAGIC);
        file.extend_from_slice(&1u32.to_le_bytes());
        file.extend_from_slice(&3u32.to_le_bytes());
        // Deliberately out of order: sections may come in any order.
        for (id, data) in [(TAU_G2, tau_g2), (HEADER, header), (TAU_G1, tau_g1)] {
            file.extend_from_slice(&id.to_le_bytes());
            file.extend_from_slice(&(data.len() as u64).to_le_bytes());
            file.extend_from_slice(&data);
        }
        std::fs::File::create(path)
            .unwrap()
            .write_all(&file)
            .unwrap();
    }

    fn keys(
        path: &Path,
        max_num_vars: usize,
    ) -> Result<(HyperKZGProverKey<Bn254>, HyperKZGVerifierKey<Bn254>)> {
        Ceremony::open(path, None)?.hyperkzg_keys(max_num_vars)
    }

    #[test]
    fn reads_the_powers_of_the_transcripts_tau() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.ptau");
        let tau = Fr::from(123456789u64);
        write_ptau(&path, tau, 4, None);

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

    #[test]
    fn checks_the_published_digest() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.ptau");
        write_ptau(&path, Fr::from(7u64), 2, None);

        let digest = Ceremony::open(&path, None).unwrap().digest;
        Ceremony::open(&path, Some(digest)).unwrap();
        let err = Ceremony::open(&path, Some([0; 64]))
            .unwrap_err()
            .to_string();
        assert!(err.contains("BLAKE2b digest"), "{err}");
    }

    #[test]
    fn refuses_a_transcript_too_small() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.ptau");
        write_ptau(&path, Fr::from(7u64), 2, None);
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
        let path = dir.path().join("t.ptau");
        write_ptau(&path, Fr::from(7u64), 3, Some(Fr::from(8u64)));
        let err = format!("{:#}", keys(&path, 2).unwrap_err());
        assert!(err.contains("not successive powers"), "{err}");
    }

    #[test]
    fn refuses_a_corrupted_point() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.ptau");
        write_ptau(&path, Fr::from(7u64), 3, None);
        let mut bytes = std::fs::read(&path).unwrap();
        let map = bytes.clone();
        let tau_g1 = Transcript::parse(&map).unwrap().tau_g1;
        // The y coordinate of τ^2·G1.
        let offset = tau_g1.as_ptr() as usize - map.as_ptr() as usize + 2 * G1_BYTES + N8;
        bytes[offset] ^= 1;
        std::fs::write(&path, &bytes).unwrap();
        let err = format!("{:#}", keys(&path, 2).unwrap_err());
        assert!(err.contains("τ^2·G1"), "{err}");
    }

    #[test]
    fn refuses_other_files() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.ptau");
        std::fs::write(&path, b"not a transcript").unwrap();
        let err = format!("{:#}", keys(&path, 1).unwrap_err());
        assert!(err.contains("bad magic"), "{err}");

        write_ptau(&path, Fr::from(7u64), 2, None);
        let mut bytes = std::fs::read(&path).unwrap();
        let map = bytes.clone();
        let tau_g1 = Transcript::parse(&map).unwrap().tau_g1;
        // The modulus sits right after `n8` in the header, which the writer puts between the two
        // point sections; bump its lowest byte.
        let header_start = tau_g1.as_ptr() as usize - map.as_ptr() as usize - 12 - (4 + N8 + 8);
        bytes[header_start + 4] ^= 1;
        std::fs::write(&path, &bytes).unwrap();
        let err = format!("{:#}", keys(&path, 1).unwrap_err());
        assert!(err.contains("modulus"), "{err}");
    }

    /// Against a real ceremony file, e.g. `ppot_0080_08.ptau` from Perpetual Powers of Tau.
    #[test]
    #[ignore = "needs a downloaded transcript: set ZKML_TEST_PTAU to its path"]
    fn reads_a_real_transcript() {
        let path = std::env::var("ZKML_TEST_PTAU").expect("ZKML_TEST_PTAU");
        let ceremony = Ceremony::open(&path, None).unwrap();
        println!("{} {}", ceremony.name, hex::encode(ceremony.digest));
        ceremony.hyperkzg_keys(8).unwrap();
    }
}
