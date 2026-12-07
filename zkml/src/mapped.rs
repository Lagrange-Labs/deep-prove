//! File-backed, immutable element storage.
//!
//! [`MappedVec`] holds a slice of `T` whose bytes live in a memory mapping rather than on the
//! heap. It is written once through [`MappedVecBuilder`] and is read-only afterwards.
//!
//! The motivation is the committed model polynomials: for GPT-2 they occupy ~8.5 GiB of
//! `Vec<F>` of field elements that is written once during context generation and then only ever read
//! (once per element, sequentially, in adjacent pairs, by the sumcheck's first round). Moving
//! those bytes into a file mapping turns unevictable anonymous memory into reclaimable page
//! cache.
//!
//! Note that this only pays off when the backing file lives on a real filesystem. `tmpfs` and
//! `memfd` pages are shmem: they are not reclaimable as clean file pages and can only go to
//! swap, so a mapping placed there costs a write and buys nothing.

use std::{marker::PhantomData, mem, ops::Deref, path::Path, sync::Arc};

use anyhow::{Context, Result, ensure};
use memmap2::{Mmap, MmapOptions};

/// Element types whose values may be reconstructed from their raw bytes.
///
/// # Safety
///
/// Implementors must guarantee all of the following for `Self`:
///
/// 1. **No invalid bit patterns.** Every sequence of `size_of::<Self>()` bytes, interpreted as
///    `Self`, is a value that satisfies `Self`'s Rust validity invariant. This is what makes it
///    sound to reinterpret bytes that may have been truncated, corrupted, or written by a
///    different run; without it, such bytes could produce an invalid value and reading it would
///    be undefined behaviour.
/// 2. **No padding.** `Self` has no padding bytes, so copying a `Self` value into a byte buffer
///    initializes every one of its `size_of::<Self>()` bytes. Reading uninitialized padding back
///    out as `u8` would otherwise be undefined behaviour.
/// 3. **No pointers, provenance, or ownership.** `Self` contains no references, raw pointers,
///    or other values carrying provenance, no interior mutability, and nothing requiring `Drop`.
///    A reinterpreted byte range must not be able to forge a pointer or duplicate ownership.
///
/// The `Send + Sync` supertraits follow from obligation 3 and are required because a mapping is
/// shared behind an `Arc`.
///
/// Implementors need *not* guarantee a stable layout across builds: a [`MappedVec`] is only ever
/// read back by the same build that wrote it, so `size_of`/`align_of` are consistent by
/// construction. Obligation 1 is what keeps a stale or damaged file from being unsound rather
/// than merely wrong.
///
/// Satisfying these obligations makes reinterpretation memory-safe. It does **not** promise that
/// the recovered values are meaningful: a type may carry library-level invariants beyond its Rust
/// validity invariant (a field element being in canonical Montgomery form, say), and arbitrary
/// bytes can satisfy obligation 1 while violating those. Callers that care must keep the backing
/// file under their own control.
pub unsafe trait MappableElement: Copy + Send + Sync + 'static {}

// SAFETY:
// 1. No invalid bit patterns: the Rust Reference specifies that the integer types have no invalid
//    bit patterns, so every 8-byte sequence is a valid `i64`.
// 2. No padding: `size_of::<i64>() == 8` and `i64` is a single primitive, so it has no padding.
// 3. No pointers, provenance, interior mutability, or `Drop`: `i64` is a primitive integer.
unsafe impl MappableElement for i64 {}

// SAFETY, for each field `Fr` below:
// `Fr` is `Fp<MontBackend<FrConfig, 4>, 4>` (true of both the BLS12-381 and BN254 scalar fields),
// declared as
// `pub struct Fp<P: FpConfig<N>, const N: usize>(pub BigInt<N>, pub PhantomData<P>)`, and
// `BigInt<N>` is `pub struct BigInt<const N: usize>(pub [u64; N])`. Both fields are public, so
// this reasoning rests on the declared shape rather than on inference.
//
// 1. No invalid bit patterns: the only non-zero-sized field is `[u64; 4]`. Arrays have the
//    validity invariant of their elements, and the Reference specifies that integers have no
//    invalid bit patterns; `PhantomData` is a zero-sized type with no validity requirement.
//    Hence every 32-byte sequence is a valid `Fp` *value* in the Rust sense.
// 2. No padding: asserted below at compile time as `size_of::<Fr>() == size_of::<[u64; 4]>()`,
//    which rules out trailing or interior padding for a type whose sole non-ZST field is that
//    array.
// 3. No pointers, provenance, interior mutability, or `Drop`: the representation is an integer
//    array plus a `PhantomData`; `Fp` is `Copy`, so it has no `Drop` glue.
//
// What this does NOT establish is that recovered values are in canonical Montgomery form, which
// is a library invariant of `Fp` and not part of its Rust validity invariant. Bytes from a
// damaged or foreign file could decode to a non-canonical element: wrong arithmetic, not
// undefined behaviour. Keeping the backing file process-local is what addresses that, and it is
// the caller's concern rather than this trait's.
macro_rules! mappable_field {
    ($fr:ty) => {
        unsafe impl MappableElement for $fr {}

        const _: () = assert!(
            mem::size_of::<$fr>() == mem::size_of::<[u64; 4]>(),
            concat!(
                stringify!($fr),
                " is no longer exactly its [u64; 4] limbs; the `MappableElement` impl's \
                 no-padding obligation no longer holds"
            )
        );
        const _: () = assert!(
            mem::align_of::<$fr>() == mem::align_of::<[u64; 4]>(),
            concat!(stringify!($fr), " alignment no longer matches its limbs")
        );
    };
}

mappable_field!(ark_bls12_381::Fr);
// Only for the snarkjs ceremony test in `params.rs`, until the ceremony loader moves to
// BLS12-381.
mappable_field!(ark_bn254::Fr);

/// Reinterpret `values` as the bytes backing them.
///
/// Used by the builder to stream elements to a file.
pub(crate) fn as_bytes<T: MappableElement>(values: &[T]) -> &[u8] {
    let len = mem::size_of_val(values);

    // SAFETY:
    // Operation: `core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), len)`.
    //
    // Required contract: the pointer must be non-null, aligned for `u8`, valid for reads of `len`
    // bytes, confined to a single allocation, and point to `len` initialized `u8` values, none of
    // which may be mutated through another alias for the returned lifetime.
    //
    // Evidence:
    // - TYPE FACT: `values` is a live `&[T]`, so `values.as_ptr()` is non-null, is valid for
    //   reads of `size_of_val(values)` bytes, and lies within one allocation. Casting it to
    //   `*const u8` preserves address and provenance.
    // - AXIOM: `align_of::<u8>() == 1`, so any address is adequately aligned for `u8`.
    // - LOCAL FACT: `len` is exactly `mem::size_of_val(values)`, so the byte range requested is
    //   precisely the range the input slice already guarantees.
    // - PRECONDITION (`MappableElement` obligation 2): `T` has no padding, so every byte in that
    //   range belongs to an initialized `T` and is therefore itself initialized. This is the
    //   obligation that makes reading the range as `u8` legitimate; it would be undefined
    //   behaviour for a type with padding.
    // - TYPE FACT: the returned lifetime is tied to `values`, a shared borrow, so no `&mut`
    //   alias to the same bytes can exist concurrently. `MappableElement` obligation 3 rules out
    //   interior mutability, so the bytes cannot change through the shared reference either.
    //
    // Therefore every obligation of `from_raw_parts` is discharged.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), len) }
}

/// Whether [`MappedVec`] should be used for large element storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MappedStoreKind {
    /// Map when the backing directory is suitable, and use the heap when it is not. The default.
    ///
    /// Unsuitable means shared memory or not writable. Mapping into `tmpfs` would cost a write
    /// and deliver nothing, since those pages are reclaimable only to swap, so falling back is
    /// strictly better than honouring the request.
    Auto,
    /// Never map.
    Heap,
    /// Map even if the directory is shared memory.
    ///
    /// For benchmarking and for tests that need the mapped path exercised regardless of the
    /// host's filesystem. Still falls back to the heap if the directory cannot be written at all,
    /// because there is nothing else to do.
    Always,
}

/// Policy for file-backed element storage.
///
/// Read once from the environment:
///
/// - `ZKML_POLY_STORE`: `auto` (default), `heap`, or `always`
/// - `ZKML_POLY_STORE_DIR`: where backing files go; defaults to a subdirectory of the system
///   temporary directory
/// - `ZKML_POLY_STORE_MIN_BYTES`: below this, stay on the heap (default 1 MiB)
///
/// Suitability is probed once, when this is first read, so the decision and any warning about it
/// happen a single time rather than per polynomial.
/// Only constructible from the environment, by [`store_config`]. There is deliberately no
/// `Default`: the resolved decision and the requested kind have to agree, and a hand-built value
/// could claim [`MappedStoreKind::Auto`] while resolving to nothing.
#[derive(Clone, Debug)]
pub struct MappedStoreConfig {
    /// What was asked for. Not derivable from `resolved`, which cannot distinguish `Heap` from an
    /// `Auto` that fell back.
    pub kind: MappedStoreKind,
    /// Mapping anything smaller than this costs more in page granularity and bookkeeping than it
    /// saves. The committed polynomials worth mapping are orders of magnitude above it.
    pub min_bytes: usize,
    /// Resolved once: `Some(dir)` to map there, `None` to stay on the heap.
    resolved: Option<std::path::PathBuf>,
}

impl MappedStoreConfig {
    fn from_env() -> Self {
        let kind = match std::env::var("ZKML_POLY_STORE").as_deref() {
            Ok("heap") => MappedStoreKind::Heap,
            Ok("always") => MappedStoreKind::Always,
            Ok("auto") | Err(_) => MappedStoreKind::Auto,
            Ok(other) => {
                tracing::warn!("unknown ZKML_POLY_STORE value {other:?}, using auto");
                MappedStoreKind::Auto
            }
        };
        let dir: Option<std::path::PathBuf> =
            std::env::var("ZKML_POLY_STORE_DIR").ok().map(Into::into);
        let min_bytes = std::env::var("ZKML_POLY_STORE_MIN_BYTES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1 << 20);

        Self {
            kind,
            min_bytes,
            resolved: Self::resolve(kind, dir.as_deref()),
        }
    }

    /// Decide once where backing files go, falling back to the heap when the directory will not
    /// serve.
    fn resolve(
        kind: MappedStoreKind,
        configured: Option<&std::path::Path>,
    ) -> Option<std::path::PathBuf> {
        if kind == MappedStoreKind::Heap {
            return None;
        }
        let dir = configured
            .map(Into::into)
            .unwrap_or_else(|| std::env::temp_dir().join("zkml-poly-store"));

        // Shared memory is worse than the heap: the write buys nothing because the pages are
        // reclaimable only to swap. Honour `Always` anyway, since that is what it is for.
        if is_shared_memory(&dir) == Some(true) {
            if kind == MappedStoreKind::Always {
                tracing::warn!(
                    "poly store directory {} is backed by shared memory (tmpfs/ramfs); mapping \
                     there will not reduce memory pressure, but ZKML_POLY_STORE=always was set",
                    dir.display()
                );
            } else {
                tracing::info!(
                    "poly store directory {} is backed by shared memory (tmpfs/ramfs), where \
                     mapped pages are reclaimable only to swap; keeping polynomials on the heap. \
                     Set ZKML_POLY_STORE_DIR to a real filesystem to enable mapping",
                    dir.display()
                );
                return None;
            }
        }

        // Probe writability once rather than discovering it per polynomial.
        if let Err(e) = Self::probe_writable(&dir) {
            tracing::warn!(
                "poly store directory {} is not usable ({e}); keeping polynomials on the heap",
                dir.display()
            );
            return None;
        }
        Some(dir)
    }

    fn probe_writable(dir: &std::path::Path) -> Result<()> {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        // Dropped immediately; this only establishes that a backing file could be created.
        tempfile::tempfile_in(dir).with_context(|| format!("writing in {}", dir.display()))?;
        Ok(())
    }

    /// The directory to place backing files in, or `None` when storage should stay on the heap.
    pub fn backing_dir(&self) -> Option<&std::path::Path> {
        self.resolved.as_deref()
    }
}

/// Whether `dir` lives on a shared-memory filesystem. `None` when it cannot be determined.
#[cfg(target_os = "linux")]
fn is_shared_memory(dir: &std::path::Path) -> Option<bool> {
    // The magic numbers are from `statfs(2)`; `libc` does not export them on every target.
    const TMPFS_MAGIC: libc::__fsword_t = 0x0102_1994;
    const RAMFS_MAGIC: libc::__fsword_t = 0x8584_58f6;

    // `statfs` needs a path that exists, so resolve to the nearest existing ancestor.
    let mut probe = dir;
    while !probe.exists() {
        probe = probe.parent()?;
    }
    let c_path = std::ffi::CString::new(probe.as_os_str().as_encoded_bytes()).ok()?;
    let mut buf: libc::statfs = unsafe { std::mem::zeroed() };

    // SAFETY:
    // Operation: `libc::statfs(c_path.as_ptr(), &mut buf)`.
    //
    // Required contract (from `statfs(2)`): the first argument is a pointer to a NUL-terminated
    // path, and the second a pointer to a writable `struct statfs`.
    //
    // Evidence:
    // - TYPE FACT: `CString::as_ptr` yields a non-null pointer to a NUL-terminated buffer, and
    //   `c_path` outlives the call, so the pointer stays valid for its duration.
    // - LOCAL FACT: `buf` is a live, properly aligned `libc::statfs` local, so `&mut buf` is
    //   valid for writes of `size_of::<libc::statfs>()` bytes for the duration of the call.
    // - LOCAL FACT: `buf` was initialized by `mem::zeroed`. `libc::statfs` is a `repr(C)`
    //   aggregate of integers and integer arrays, for which the all-zero pattern is a valid
    //   value, so no invalid value is produced before the call writes it.
    // - The call writes `buf` and returns a status; it transfers no ownership and retains
    //   neither pointer.
    //
    // Postcondition: on a `0` return, `buf` holds filesystem statistics; on `-1` it is left as
    // the zeroed value and is not read below.
    let rc = unsafe { libc::statfs(c_path.as_ptr(), &mut buf) };
    if rc != 0 {
        return None;
    }
    let fs_type = buf.f_type;
    Some(fs_type == TMPFS_MAGIC || fs_type == RAMFS_MAGIC)
}

#[cfg(not(target_os = "linux"))]
fn is_shared_memory(_dir: &std::path::Path) -> Option<bool> {
    None
}

/// The process-wide store policy, read from the environment on first use.
pub fn store_config() -> &'static MappedStoreConfig {
    static CONFIG: std::sync::LazyLock<MappedStoreConfig> =
        std::sync::LazyLock::new(MappedStoreConfig::from_env);
    &CONFIG
}

/// An immutable, file-backed `[T]`.
///
/// Cheap to clone: clones share one mapping.
pub struct MappedVec<T: MappableElement> {
    /// Safety invariant: the mapping is live for as long as this value, is never written through
    /// any alias, and `map[byte_offset .. byte_offset + len * size_of::<T>()]` lies in bounds.
    map: Arc<Mmap>,
    /// Offset of this view's first element within the mapping.
    ///
    /// Exists so several views can share one mapping. [`MappedVecBuilder`] gives each vector its
    /// own file and so always passes `0`; the non-zero case is for a single file holding many
    /// polynomials, which is how saved proving parameters will be mapped directly instead of
    /// being deserialized onto the heap. Until then the only coverage is
    /// `out_of_range_view_is_rejected`.
    ///
    /// Safety invariant: a multiple of `align_of::<T>()`, and `map.as_ptr()` is page-aligned, so
    /// `map.as_ptr() + byte_offset` is aligned for `T`.
    byte_offset: usize,
    /// Safety invariant: `byte_offset + len * size_of::<T>() <= map.len()`.
    len: usize,
    _element: PhantomData<T>,
}

impl<T: MappableElement> Clone for MappedVec<T> {
    fn clone(&self) -> Self {
        Self {
            map: Arc::clone(&self.map),
            byte_offset: self.byte_offset,
            len: self.len,
            _element: PhantomData,
        }
    }
}

impl<T: MappableElement> MappedVec<T> {
    /// Build a view of `len` elements starting `byte_offset` bytes into `map`.
    ///
    /// The alignment and bounds conditions are checked here rather than assumed, so the struct's
    /// safety invariants hold for every value that exists. That is what makes this the seam for
    /// carving several views out of one shared mapping: a caller cannot produce an unsound view
    /// by miscalculating an offset, only an error.
    pub(crate) fn new(map: Arc<Mmap>, byte_offset: usize, len: usize) -> Result<Self> {
        let size = mem::size_of::<T>();
        let span = len
            .checked_mul(size)
            .context("element count overflows a byte length")?;
        let end = byte_offset
            .checked_add(span)
            .context("mapped range overflows a byte offset")?;
        ensure!(
            end <= map.len(),
            "mapped range {byte_offset}..{end} exceeds the {}-byte mapping",
            map.len()
        );
        // `Mmap` derefs to the whole mapping, which the OS places on a page boundary, so the base
        // is aligned for any `T` of interest; only the offset can break alignment.
        ensure!(
            byte_offset.is_multiple_of(mem::align_of::<T>()),
            "byte offset {byte_offset} is not a multiple of align_of::<T>() = {}",
            mem::align_of::<T>()
        );
        ensure!(
            (map.as_ptr() as usize).is_multiple_of(mem::align_of::<T>()),
            "mapping base is not aligned for this element type"
        );
        Ok(Self {
            map,
            byte_offset,
            len,
            _element: PhantomData,
        })
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the view is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Advise the kernel that this range will be read front to back.
    ///
    /// Best-effort: a failure only costs readahead, so it is reported rather than raised.
    pub fn advise_sequential(&self) {
        if let Err(e) = self.map.advise(memmap2::Advice::Sequential) {
            tracing::debug!("madvise(SEQUENTIAL) failed, continuing without it: {e}");
        }
    }
}

impl<T: MappableElement> Deref for MappedVec<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        // SAFETY:
        // Operation: `core::slice::from_raw_parts(base.add(self.byte_offset).cast::<T>(),
        // self.len)`, covering both the pointer arithmetic and the slice construction.
        //
        // Contract for `ptr::add`: the offset in bytes must fit in an `isize` and, if non-zero,
        // the whole range from the original pointer to the result must stay inside one allocation
        // without wrapping the address space.
        //
        // Contract for `from_raw_parts`: the pointer must be non-null, aligned for `T`, valid for
        // reads of `self.len * size_of::<T>()` bytes, confined to a single allocation, and point
        // to `self.len` valid `T` values, which must not be mutated through any other alias for
        // the returned lifetime.
        //
        // Evidence:
        // - INVARIANT (checked in `MappedVec::new`, which is the only constructor):
        //   `byte_offset + len * size_of::<T>() <= map.len()`. Both the multiplication and the
        //   addition were done with `checked_*`, so the sum is exact rather than wrapped. The
        //   whole range therefore lies inside the mapping, which is a single allocation, and the
        //   offset is bounded by `map.len()` and so fits in an `isize`.
        // - INVARIANT (checked in `new`): `byte_offset % align_of::<T>() == 0` and
        //   `map.as_ptr() % align_of::<T>() == 0`, hence `base + byte_offset` is aligned for `T`.
        // - DEPENDENCY LEMMA (`memmap2`): a successfully created `Mmap` derefs to a live byte
        //   slice for as long as the `Mmap` is alive; its pointer is non-null. The `Arc<Mmap>`
        //   field keeps it alive for at least the lifetime of `&self`, which bounds the returned
        //   slice.
        // - PRECONDITION (`MappableElement` obligation 1): every `size_of::<T>()`-byte sequence
        //   is a valid `T`. The mapped bytes are initialized because they are backed by a file
        //   of at least `map.len()` bytes, so every byte in range reads as an initialized `u8`;
        //   combined with obligation 1, each `size_of::<T>()`-aligned group is a valid `T`
        //   regardless of what was written. This is what keeps a truncated or damaged file from
        //   being undefined behaviour instead of merely incorrect.
        // - INVARIANT: the mapping is opened read-only and this type exposes no mutable access,
        //   so no alias can write the bytes. `MappableElement` obligation 3 excludes interior
        //   mutability, so the shared reference cannot be mutated through either.
        // - PRECONDITION (`MappableElement` obligation 3): `T` carries no provenance, so
        //   reinterpreting these bytes cannot forge a pointer, and carries no `Drop`, so handing
        //   out `&[T]` creates no ownership or drop obligation.
        //
        // Therefore both contracts are discharged. No state changes: the operation only creates a
        // shared view.
        unsafe {
            let base = self.map.as_ptr().add(self.byte_offset).cast::<T>();
            std::slice::from_raw_parts(base, self.len)
        }
    }
}

impl<T: MappableElement> std::fmt::Debug for MappedVec<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MappedVec")
            .field("len", &self.len)
            .field("byte_offset", &self.byte_offset)
            .field("mapping_bytes", &self.map.len())
            .finish()
    }
}

/// Appends elements to a file, then freezes it into a [`MappedVec`].
///
/// Elements are streamed out as they arrive, so building a view never requires the whole sequence
/// to be resident. That matters for the case this exists to serve: the alternative materializes a
/// multi-GiB `Vec<Fr>` purely to hand it to a commitment.
pub struct MappedVecBuilder<T: MappableElement> {
    file: std::fs::File,
    len: usize,
    _element: PhantomData<T>,
}

impl<T: MappableElement> MappedVecBuilder<T> {
    /// Start a builder backed by a new file in `dir`.
    ///
    /// The file is unlinked immediately, so the bytes are reclaimed when the last handle closes
    /// even if the process dies; nothing is left behind to leak gigabytes or to be read back by a
    /// later run.
    pub fn new_in(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir)
            .with_context(|| format!("creating mapped-vec directory {}", dir.display()))?;
        let file = tempfile::tempfile_in(dir)
            .with_context(|| format!("creating mapped-vec file in {}", dir.display()))?;
        Ok(Self {
            file,
            len: 0,
            _element: PhantomData,
        })
    }

    /// Append `values`.
    pub fn extend_from_slice(&mut self, values: &[T]) -> Result<()> {
        use std::io::Write;
        self.file
            .write_all(as_bytes(values))
            .context("writing elements to the mapped-vec file")?;
        self.len += values.len();
        Ok(())
    }

    /// Append the elements produced by `values`, buffering a bounded number at a time.
    pub fn extend(&mut self, values: impl IntoIterator<Item = T>) -> Result<()> {
        // Bounded so that a large input never forces a large allocation; the point of this type
        // is to avoid exactly that.
        const BATCH: usize = 8 * 1024;
        let mut batch = Vec::with_capacity(BATCH);
        for value in values {
            batch.push(value);
            if batch.len() == BATCH {
                self.extend_from_slice(&batch)?;
                batch.clear();
            }
        }
        if !batch.is_empty() {
            self.extend_from_slice(&batch)?;
        }
        Ok(())
    }

    /// Number of elements appended so far.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether nothing has been appended.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Flush and map the file read-only.
    pub fn freeze(mut self) -> Result<MappedVec<T>> {
        use std::io::Write;
        self.file.flush().context("flushing the mapped-vec file")?;

        // An empty mapping is not meaningful to `memmap2`, so represent an empty view with an
        // empty mapping over a one-byte file rather than special-casing the whole type.
        if self.len == 0 {
            self.file
                .write_all(&[0u8])
                .context("padding an empty mapped-vec file")?;
            self.file.flush()?;
        }

        // SAFETY:
        // Operation: `MmapOptions::map`, which `memmap2` marks unsafe because the mapped bytes
        // may change if another process writes the underlying file; observing such a change
        // through `&[u8]` would be a data race.
        //
        // Evidence:
        // - LOCAL FACT: the file was created by `tempfile::tempfile_in` in this process and
        //   unlinked on creation, so it has no path by which any other process could open it.
        // - LOCAL FACT: `self.file` is the only handle, it is moved into this call and not
        //   retained afterwards, and nothing writes through it once the mapping exists -- the
        //   builder is consumed here, so no further `extend_from_slice` can run.
        // - DEPENDENCY LEMMA (`memmap2`): a successful `map` yields a read-only mapping of the
        //   file's current contents, valid while the `Mmap` lives.
        //
        // Therefore no other writer exists and the mapped bytes are stable for the mapping's
        // lifetime.
        let map = unsafe { MmapOptions::new().map(&self.file) }
            .context("memory-mapping the mapped-vec file")?;

        MappedVec::new(Arc::new(map), 0, self.len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng_from_env_or_random;
    use ark_std::UniformRand;

    type Fr = crate::curve::F;

    fn scratch() -> std::path::PathBuf {
        std::env::temp_dir().join("zkml-mapped-vec-tests")
    }

    #[test]
    fn roundtrips_i64() {
        let values: Vec<i64> = (-1000..1000).collect();
        let mut builder = MappedVecBuilder::<i64>::new_in(scratch()).unwrap();
        builder.extend_from_slice(&values).unwrap();
        let mapped = builder.freeze().unwrap();

        assert_eq!(mapped.len(), values.len());
        assert_eq!(&*mapped, values.as_slice());
    }

    /// The case the type exists for: field elements must survive the byte round trip exactly,
    /// since the committed polynomials are compared against commitments computed from them.
    #[test]
    fn roundtrips_field_elements() {
        let mut rng = rng_from_env_or_random();
        let values: Vec<Fr> = (0..4096).map(|_| Fr::rand(&mut rng)).collect();

        let mut builder = MappedVecBuilder::<Fr>::new_in(scratch()).unwrap();
        builder.extend_from_slice(&values).unwrap();
        let mapped = builder.freeze().unwrap();

        assert_eq!(mapped.len(), values.len());
        assert_eq!(&*mapped, values.as_slice());
    }

    #[test]
    fn roundtrips_in_batches_via_extend() {
        let mut rng = rng_from_env_or_random();
        // deliberately not a multiple of the builder's batch size
        let values: Vec<Fr> = (0..8 * 1024 + 7).map(|_| Fr::rand(&mut rng)).collect();

        let mut builder = MappedVecBuilder::<Fr>::new_in(scratch()).unwrap();
        builder.extend(values.iter().copied()).unwrap();
        let mapped = builder.freeze().unwrap();

        assert_eq!(mapped.len(), values.len());
        assert_eq!(&*mapped, values.as_slice());
    }

    #[test]
    fn empty_is_representable() {
        let builder = MappedVecBuilder::<Fr>::new_in(scratch()).unwrap();
        let mapped = builder.freeze().unwrap();
        assert!(mapped.is_empty());
        assert_eq!(&*mapped, &[] as &[Fr]);
    }

    #[test]
    fn clones_share_one_mapping() {
        let values: Vec<i64> = (0..128).collect();
        let mut builder = MappedVecBuilder::<i64>::new_in(scratch()).unwrap();
        builder.extend_from_slice(&values).unwrap();
        let mapped = builder.freeze().unwrap();

        let cloned = mapped.clone();
        assert_eq!(&*cloned, &*mapped);
        assert!(std::ptr::eq(cloned.as_ptr(), mapped.as_ptr()));
    }

    /// The struct's safety invariants are checked in the constructor, not assumed, so an
    /// out-of-range view is an error rather than a latent unsoundness.
    #[test]
    fn out_of_range_view_is_rejected() {
        let mut builder = MappedVecBuilder::<i64>::new_in(scratch()).unwrap();
        builder.extend_from_slice(&[1i64, 2, 3]).unwrap();
        let mapped = builder.freeze().unwrap();
        let map = Arc::clone(&mapped.map);

        assert!(
            MappedVec::<i64>::new(Arc::clone(&map), 0, 1_000_000).is_err(),
            "a length past the end of the mapping must be rejected"
        );
        assert!(
            MappedVec::<i64>::new(map, 1, 1).is_err(),
            "a misaligned offset must be rejected"
        );
    }

    fn rss_kib(field: &str) -> usize {
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        status
            .lines()
            .find(|l| l.starts_with(field))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    }

    /// Diagnostic, not a gate: shows that a `MappedVec`'s bytes are accounted outside anonymous
    /// memory, which is the entire point of the type. Ignored by default because it depends on
    /// the host's filesystem and on `/proc`.
    ///
    /// On a host whose scratch directory is a real filesystem the bytes land in `RssFile`; on a
    /// `tmpfs` host they land in `RssShmem` instead and are only reclaimable to swap, which is
    /// why the backing location has to be configurable.
    #[test]
    #[ignore = "diagnostic: prints RSS accounting for a large MappedVec"]
    fn reports_rss_accounting() {
        const COUNT: usize = 4 * 1024 * 1024; // 4Mi field elements = 128 MiB
        let mut rng = rng_from_env_or_random();

        let before = (
            rss_kib("RssAnon:"),
            rss_kib("RssFile:"),
            rss_kib("RssShmem:"),
        );

        let mut builder = MappedVecBuilder::<Fr>::new_in(scratch()).unwrap();
        builder
            .extend((0..COUNT).map(|_| Fr::rand(&mut rng)))
            .unwrap();
        let mapped = builder.freeze().unwrap();
        // Touch one element per 4 KiB page so the whole mapping becomes resident. `black_box` on
        // the copied value is what forces the load to actually happen; discarding the element
        // lets the optimiser delete the reads entirely.
        let per_page = 4096 / mem::size_of::<Fr>();
        let mut checksum = 0u64;
        for value in mapped.iter().step_by(per_page) {
            checksum = checksum.wrapping_add(std::hint::black_box(*value).0.0[0]);
        }

        let after = (
            rss_kib("RssAnon:"),
            rss_kib("RssFile:"),
            rss_kib("RssShmem:"),
        );
        println!(
            "{} MiB of Fr -> RssAnon {:+} MiB, RssFile {:+} MiB, RssShmem {:+} MiB (touched {checksum})",
            COUNT * mem::size_of::<Fr>() / (1 << 20),
            (after.0 as isize - before.0 as isize) / 1024,
            (after.1 as isize - before.1 as isize) / 1024,
            (after.2 as isize - before.2 as isize) / 1024,
        );
        assert_eq!(mapped.len(), COUNT);
    }

    /// `Heap` must never resolve to a directory, whatever else is configured.
    #[test]
    fn heap_never_resolves_a_directory() {
        let dir = tempfile::tempdir().unwrap();
        assert!(MappedStoreConfig::resolve(MappedStoreKind::Heap, Some(dir.path())).is_none());
        assert!(MappedStoreConfig::resolve(MappedStoreKind::Heap, None).is_none());
    }

    /// `Auto` declines shared memory, because mapping there costs a write and buys nothing: those
    /// pages are reclaimable only to swap. `/dev/shm` is tmpfs by definition on Linux.
    #[test]
    #[cfg(target_os = "linux")]
    fn auto_declines_shared_memory_but_always_accepts_it() {
        let shm = std::path::Path::new("/dev/shm");
        if !shm.exists() || is_shared_memory(shm) != Some(true) {
            // Nothing to assert against on a host without a tmpfs /dev/shm.
            return;
        }
        let probe = shm.join("zkml-poly-store-test");
        assert!(
            MappedStoreConfig::resolve(MappedStoreKind::Auto, Some(&probe)).is_none(),
            "auto must fall back to the heap on shared memory"
        );
        assert_eq!(
            MappedStoreConfig::resolve(MappedStoreKind::Always, Some(&probe)).as_deref(),
            Some(probe.as_path()),
            "always must map even on shared memory"
        );
        let _ = std::fs::remove_dir_all(&probe);
    }

    /// An unusable directory falls back rather than failing, including under `Always`: there is
    /// nothing else to do if no backing file can be created.
    #[test]
    fn an_unwritable_directory_falls_back() {
        // `/proc` rejects directory creation, so this cannot be created on any Linux host.
        let bad = std::path::Path::new("/proc/zkml-poly-store-cannot-exist");
        assert!(MappedStoreConfig::resolve(MappedStoreKind::Auto, Some(bad)).is_none());
        assert!(MappedStoreConfig::resolve(MappedStoreKind::Always, Some(bad)).is_none());
    }

    /// A writable directory on a real filesystem is accepted, and the probe leaves nothing behind.
    #[test]
    fn a_writable_directory_is_accepted() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("store");
        let resolved = MappedStoreConfig::resolve(MappedStoreKind::Always, Some(&target));
        assert_eq!(resolved.as_deref(), Some(target.as_path()));
        assert_eq!(
            std::fs::read_dir(&target).unwrap().count(),
            0,
            "the writability probe must not leave a file behind"
        );
    }

    /// Guards the no-padding obligation of the `MappableElement` impl for `Fr`.
    #[test]
    fn field_element_layout_matches_its_limbs() {
        assert_eq!(mem::size_of::<Fr>(), mem::size_of::<[u64; 4]>());
        assert_eq!(mem::align_of::<Fr>(), mem::align_of::<[u64; 4]>());
    }
}
