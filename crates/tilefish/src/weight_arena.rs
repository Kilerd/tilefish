//! Immutable, 256-byte aligned device weight arena for launch plans.
//!
//! A [`WeightArena`] packs named model weights into one contiguous device allocation (`Arc<CudaSlice<u8>>`), uploaded in a single
//! synchronized host-to-device copy, and hands out read-only [`TensorArg<'static>`] views backed by that shared allocation. Because every
//! tensor holds a clone of the `Arc<CudaSlice<u8>>`, callers can bind a plan into a [`WeightedRun<'static>`] and capture
//! [`CapturedPlan<'static>`] graphs inside one struct without self-referential lifetimes or `unsafe`.
//!
//! # Zero-copy sharing across [`crate::GreenContext`]s
//!
//! On CUDA 12.4+, a device's primary context and every [`crate::GreenContext`] on the same physical GPU share the primary device virtual
//! address space. Because [`WeightArena`] synchronizes its upload stream on construction and exposes read-only tensors, a single arena
//! uploaded on the primary context can be zero-copy bound to plans running on the primary context **and** on any number of
//! [`crate::GreenContext`] SM partitions on the same device — eliminating duplicate VRAM copies.

use std::collections::HashMap;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use sha2::{Digest as _, Sha256};

use crate::error::{Error, Result};
use crate::ffi;
use crate::launch_plan::{ARENA_ALIGNMENT, BufferRole};
use crate::manifest::ShapeDim;
use crate::plan_run::{PlanRun, SharedArena, WeightedRun};
use crate::plan_set::SetRun;
use crate::quant::{
    BlockScaledFormat, BlockScaledTensors, ScaleLayout, global_scale_buffer_name, scale_buffer_name,
    swizzle_scales_128x4,
};
use crate::tensor::{DType, TensorArg};

/// Byte alignment of every weight stored in a [`WeightArena`] (256 bytes, matching [`ARENA_ALIGNMENT`]).
pub const WEIGHT_ALIGNMENT: usize = ARENA_ALIGNMENT as usize;

/// Metadata of one weight packed into a [`WeightArena`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightEntry {
    /// Name of the weight buffer (as declared in `@tilefish.graph(weights=...)`).
    pub name: String,
    /// Element dtype.
    pub dtype: DType,
    /// Dense row-major tensor shape.
    pub shape: Vec<usize>,
    /// 256-byte aligned byte offset from the start of the arena.
    pub offset: u64,
    /// Exact byte length of the tensor (`elements * dtype.size()`).
    pub bytes: u64,
}

/// Host-side builder that packs named weights into a 256-byte aligned byte buffer before uploading a [`WeightArena`].
#[derive(Debug, Default, Clone)]
pub struct WeightArenaBuilder {
    bytes: Vec<u8>,
    entries: Vec<WeightEntry>,
    by_name: HashMap<String, usize>,
}

impl WeightArenaBuilder {
    /// An empty builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty builder with pre-reserved host byte capacity and entry count.
    pub fn with_capacity(bytes: usize, count: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(bytes),
            entries: Vec::with_capacity(count),
            by_name: HashMap::with_capacity(count),
        }
    }

    /// Append one contiguous row-major weight tensor to the arena, zero-padding to [`WEIGHT_ALIGNMENT`] first.
    ///
    /// Refused when `name` was already pushed or when `data.len()` does not match `elements(shape) * dtype.size()`.
    pub fn push(&mut self, name: impl Into<String>, dtype: DType, shape: Vec<usize>, data: &[u8]) -> Result<&mut Self> {
        let name = name.into();
        if self.by_name.contains_key(&name) {
            return Err(Error::Launch(format!("weight '{name}' was added to the weight arena twice")));
        }
        let expected = expected_bytes(&name, dtype, &shape)?;
        if data.len() as u64 != expected {
            return Err(Error::Launch(format!(
                "weight '{name}' of shape {shape:?} and dtype {} needs {expected} bytes, got {}",
                dtype.name(),
                data.len()
            )));
        }
        let aligned = align_up(self.bytes.len(), WEIGHT_ALIGNMENT)?;
        self.bytes.resize(aligned, 0);
        let offset = self.bytes.len() as u64;
        self.bytes.extend_from_slice(data);
        let idx = self.entries.len();
        self.by_name.insert(name.clone(), idx);
        self.entries.push(WeightEntry { name, dtype, shape, offset, bytes: expected });
        Ok(self)
    }

    /// Like [`WeightArenaBuilder::push`], additionally verifying the raw bytes of the tensor against `expected_sha256` (64 lowercase hex
    /// digits) before appending them.
    pub fn push_checked(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Vec<usize>,
        data: &[u8],
        expected_sha256: &str,
    ) -> Result<&mut Self> {
        let name = name.into();
        if expected_sha256.len() != 64 || !expected_sha256.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return Err(Error::BadPin(expected_sha256.to_owned()));
        }
        let found = sha256_hex(data);
        if found != expected_sha256 {
            return Err(Error::Launch(format!("weight '{name}' has sha256 {found}, expected {expected_sha256}")));
        }
        self.push(name, dtype, shape, data)
    }

    /// Append one block-scaled quantized weight (`MXFP8`, `MXFP4`, `NVFP4`, etc.) from logical row-major scales as paired 256-byte aligned entries:
    ///
    /// * `name`: packed element buffer (`e4m3` / `e5m2` / packed `u8` for `e2m1`) with physical shape `format.data_storage_shape(logical_shape)`;
    /// * `"{name}__scale"`: block scale tensor (`u8` for `ue8m0`, `e4m3` for `NVFP4`). `scales` must always be in logical row-major
    ///   `[rows, k_blocks]` order; when `format.scale_layout` is [`ScaleLayout::CublasLt128x4`], this method always swizzles & pads them via
    ///   [`swizzle_scales_128x4`] (even when `rows % 128 == 0 && k_blocks % 4 == 0`, where raw and swizzled byte lengths coincide). Use
    ///   [`WeightArenaBuilder::push_block_scaled_preswizzled`] if your scales are already in `cublaslt_128x4` layout;
    /// * `"{name}__global_scale"`: scalar `f32` tensor (`shape = [1]`) when `format.global_scale` is `Some` (e.g. `NVFP4`).
    pub fn push_block_scaled(
        &mut self,
        name: impl Into<String>,
        format: BlockScaledFormat,
        logical_shape: &[usize],
        data: &[u8],
        scales: &[u8],
        global_scale: Option<f32>,
    ) -> Result<&mut Self> {
        let name = name.into();
        let (rows, k_blocks) = format.logical_scale_dims(logical_shape)?;
        let logical_bytes = rows.checked_mul(k_blocks).ok_or_else(|| Error::Launch("scale length overflow".to_owned()))?;
        if scales.len() != logical_bytes {
            return Err(Error::Launch(format!(
                "block-scaled weight '{name}' logical row-major scales expected {logical_bytes} bytes ({rows}x{k_blocks}), got {}",
                scales.len()
            )));
        }
        let scale_bytes: std::borrow::Cow<'_, [u8]> = match format.scale_layout {
            ScaleLayout::RowMajor => std::borrow::Cow::Borrowed(scales),
            ScaleLayout::CublasLt128x4 => std::borrow::Cow::Owned(swizzle_scales_128x4(scales, rows, k_blocks)?),
        };
        self.push_block_scaled_inner(name, format, logical_shape, data, &scale_bytes, global_scale)
    }

    /// Like [`WeightArenaBuilder::push_block_scaled`], except `scales` are already stored in `format`'s physical storage layout
    /// (for example, pre-swizzled `cublaslt_128x4` tiles loaded from disk) and are copied verbatim without re-swizzling.
    pub fn push_block_scaled_preswizzled(
        &mut self,
        name: impl Into<String>,
        format: BlockScaledFormat,
        logical_shape: &[usize],
        data: &[u8],
        scales: &[u8],
        global_scale: Option<f32>,
    ) -> Result<&mut Self> {
        self.push_block_scaled_inner(name.into(), format, logical_shape, data, scales, global_scale)
    }

    fn push_block_scaled_inner(
        &mut self,
        name: String,
        format: BlockScaledFormat,
        logical_shape: &[usize],
        data: &[u8],
        scale_bytes: &[u8],
        global_scale: Option<f32>,
    ) -> Result<&mut Self> {
        let data_shape = format.data_storage_shape(logical_shape)?;
        let scale_shape = format.scale_storage_shape(logical_shape)?;
        let scale_expected = expected_bytes(&scale_buffer_name(&name), format.scale_storage_dtype(), &scale_shape)?;
        if scale_bytes.len() as u64 != scale_expected {
            return Err(Error::Launch(format!(
                "block-scaled weight '{name}' scales expected {scale_expected} bytes for shape {scale_shape:?}, got {}",
                scale_bytes.len()
            )));
        }

        match (format.global_scale, global_scale) {
            (Some(gs_fmt), Some(gs)) => {
                if gs_fmt.storage_dtype != DType::F32 {
                    return Err(Error::Launch(format!(
                        "block-scaled weight '{name}' has global_scale format '{}' (storage {}), but push_block_scaled expects f32 global_scale",
                        gs_fmt.name,
                        gs_fmt.storage_dtype.name()
                    )));
                }
                self.push(name.clone(), format.data_storage_dtype(), data_shape, data)?;
                self.push(scale_buffer_name(&name), format.scale_storage_dtype(), scale_shape, scale_bytes)?;
                self.push(global_scale_buffer_name(&name), gs_fmt.storage_dtype, vec![1], &gs.to_le_bytes())?;
            }
            (Some(_), None) => {
                return Err(Error::Launch(format!(
                    "block-scaled weight '{name}' uses a format with global_scale (e.g. NVFP4), but global_scale was None"
                )));
            }
            (None, Some(_)) => {
                return Err(Error::Launch(format!(
                    "block-scaled weight '{name}' uses a format without global_scale, but global_scale was Some"
                )));
            }
            (None, None) => {
                self.push(name.clone(), format.data_storage_dtype(), data_shape, data)?;
                self.push(scale_buffer_name(&name), format.scale_storage_dtype(), scale_shape, scale_bytes)?;
            }
        }
        Ok(self)
    }

    /// Number of weights packed so far.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no weights have been pushed yet.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total host byte length of the packed arena so far.
    pub fn total_bytes(&self) -> usize {
        self.bytes.len()
    }

    /// Metadata of the weights packed so far, in insertion order.
    pub fn entries(&self) -> &[WeightEntry] {
        &self.entries
    }

    /// Look up an entry by name.
    pub fn entry(&self, name: &str) -> Option<&WeightEntry> {
        self.by_name.get(name).map(|&i| &self.entries[i])
    }

    /// SHA-256 digest (lowercase hex) of the packed host byte buffer.
    pub fn sha256(&self) -> String {
        sha256_hex(&self.bytes)
    }

    /// Consume the builder and return its packed bytes and entry table without uploading to a GPU.
    pub fn finish_packed(self) -> (Vec<u8>, Vec<WeightEntry>) {
        (self.bytes, self.entries)
    }

    /// Upload the packed arena onto `stream` in a single host-to-device copy.
    ///
    /// Refuses the per-thread default stream (`ctx.per_thread_stream()`), as every safe launch does.
    pub fn upload(self, stream: &Arc<CudaStream>) -> Result<WeightArena> {
        ffi::refuse_per_thread(stream, std::iter::empty())?;
        let total_bytes = self.bytes.len() as u64;
        let device = upload_bytes(stream, &self.bytes)?;
        Ok(WeightArena {
            device: Arc::new(device),
            entries: Arc::from(self.entries),
            by_name: Arc::new(self.by_name),
            total_bytes,
        })
    }
}

/// An immutable, 256-byte aligned device weight arena (`Send + Sync`, cheap `Clone`).
///
/// Every tensor returned by [`WeightArena::tensor`] or [`WeightArena::tensor_prefix`] is a [`TensorArg<'static>`] holding a clone of the
/// underlying `Arc<CudaSlice<u8>>`, so [`WeightedRun<'static>`] and [`crate::CapturedPlan<'static>`] keep the weight memory alive safely
/// without borrowing the `WeightArena`.
#[derive(Debug, Clone)]
pub struct WeightArena {
    device: Arc<CudaSlice<u8>>,
    entries: Arc<[WeightEntry]>,
    by_name: Arc<HashMap<String, usize>>,
    total_bytes: u64,
}

impl WeightArena {
    /// Validate a pre-packed byte buffer and entry table and upload them onto `stream` in one host-to-device copy.
    ///
    /// Every entry must have a unique name, a [`WEIGHT_ALIGNMENT`]-aligned offset, a byte length matching `elements(shape) * dtype.size()`,
    /// lie within `packed.len()`, and not overlap any other entry.
    pub fn from_packed(stream: &Arc<CudaStream>, packed: &[u8], entries: Vec<WeightEntry>) -> Result<Self> {
        ffi::refuse_per_thread(stream, std::iter::empty())?;
        let by_name = validate_packed(packed.len() as u64, &entries)?;
        let total_bytes = packed.len() as u64;
        let device = upload_bytes(stream, packed)?;
        Ok(Self { device: Arc::new(device), entries: Arc::from(entries), by_name: Arc::new(by_name), total_bytes })
    }

    /// Number of weights in the arena.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the arena holds no weights.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total packed byte length of the arena.
    pub fn bytes(&self) -> u64 {
        self.total_bytes
    }

    /// CUDA device ordinal the arena resides on.
    pub fn device_ordinal(&self) -> i32 {
        self.device.ordinal() as i32
    }

    /// CUDA context the arena was allocated in.
    pub fn context(&self) -> &Arc<CudaContext> {
        self.device.context()
    }

    /// All weight entries in the arena.
    pub fn entries(&self) -> &[WeightEntry] {
        &self.entries
    }

    /// Metadata for weight `name`, if present.
    pub fn entry(&self, name: &str) -> Option<&WeightEntry> {
        self.by_name.get(name).map(|&i| &self.entries[i])
    }

    /// A read-only [`TensorArg<'static>`] for weight `name` with its stored shape and dtype.
    pub fn tensor(&self, name: &str) -> Result<TensorArg<'static>> {
        let entry = self.require_entry(name)?;
        TensorArg::from_shared(Arc::clone(&self.device), entry.offset, entry.shape.clone(), entry.dtype)
    }

    /// Paired read-only [`BlockScaledTensors<'static>`] (`data`, `scale`, optional `global_scale`) for a block-scaled weight packed via
    /// [`WeightArenaBuilder::push_block_scaled`].
    pub fn block_scaled(&self, name: &str) -> Result<BlockScaledTensors<'static>> {
        let data = self.tensor(name)?;
        let scale = self.tensor(&scale_buffer_name(name))?;
        let gs_name = global_scale_buffer_name(name);
        let global_scale = if self.entry(&gs_name).is_some() { Some(self.tensor(&gs_name)?) } else { None };
        Ok(BlockScaledTensors { data, scale, global_scale })
    }

    /// A read-only [`TensorArg<'static>`] viewing a leading-axis prefix of weight `name`.
    ///
    /// `shape` must have the same rank and trailing dimensions (`shape[1..] == entry.shape[1..]`) as the stored weight, with
    /// `shape[0] <= entry.shape[0]`. Useful for static prefix-sliced tables (such as positional encodings).
    pub fn tensor_prefix(&self, name: &str, shape: &[usize]) -> Result<TensorArg<'static>> {
        let entry = self.require_entry(name)?;
        check_prefix(entry, shape)?;
        TensorArg::from_shared(Arc::clone(&self.device), entry.offset, shape.to_vec(), entry.dtype)
    }

    /// Bind all `BufferRole::Weight` buffers of `run` from this arena by exact shape, returning a `'static`, `Send + Sync`
    /// [`WeightedRun<'static>`].
    pub fn bind(&self, run: &PlanRun) -> Result<WeightedRun<'static>> {
        self.bind_with_prefixes(run, &[])
    }

    /// Like [`WeightArena::bind`], allowing leading-axis prefix slicing ([`WeightArena::tensor_prefix`]) for weight names listed in
    /// `allow_prefix` whenever the plan's buffer has a static shape.
    pub fn bind_with_prefixes(&self, run: &PlanRun, allow_prefix: &[&str]) -> Result<WeightedRun<'static>> {
        let plan = run.plan();
        if !plan.roles_declared() {
            // Delegate to `bind_weights` so the caller gets the canonical error message.
            return run.bind_weights(Vec::new());
        }
        let mut weights = Vec::new();
        for buf in plan.buffers() {
            if buf.role != BufferRole::Weight {
                continue;
            }
            let arg = if allow_prefix.contains(&buf.name.as_str())
                && let Some(want) = static_shape(&buf.shape)
            {
                self.tensor_prefix(&buf.name, &want)?
            } else {
                self.tensor(&buf.name)?
            };
            weights.push((buf.name.as_str(), arg));
        }
        run.bind_weights(weights)
    }

    /// Bind the weights of every plan in a [`SetRun`] (sharing one [`SharedArena`]) from this arena, returning a `'static`, `Send + Sync`
    /// [`WeightedSetRun<'static>`].
    pub fn bind_set(&self, set: &SetRun, allow_prefix: &[&str]) -> Result<WeightedSetRun<'static>> {
        let mut runs = Vec::new();
        for name in set.names() {
            let weighted = self.bind_with_prefixes(set.run(name)?, allow_prefix)?;
            runs.push((name.to_owned(), weighted));
        }
        Ok(WeightedSetRun { arena: set.arena().clone(), runs })
    }

    fn require_entry(&self, name: &str) -> Result<&WeightEntry> {
        self.entry(name).ok_or_else(|| Error::Launch(format!("weight '{name}' is not in the weight arena")))
    }
}

/// Plans of a [`SetRun`] on one [`SharedArena`] with their weights bound once ([`WeightArena::bind_set`]): `Send + Sync`.
#[derive(Debug)]
pub struct WeightedSetRun<'w> {
    arena: SharedArena,
    runs: Vec<(String, WeightedRun<'w>)>,
}

impl<'w> WeightedSetRun<'w> {
    /// The weighted instantiation of graph `graph` on the shared arena.
    pub fn run(&self, graph: &str) -> Result<&WeightedRun<'w>> {
        self.runs.iter().find(|(g, _)| g == graph).map(|(_, r)| r).ok_or_else(|| {
            let names: Vec<&str> = self.names().collect();
            Error::Launch(format!(
                "the plan of graph '{graph}' is not one of this weighted set run; its plans are {names:?}"
            ))
        })
    }

    /// The graphs of the weighted set run, in the order of the [`SetRun`].
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.runs.iter().map(|(g, _)| g.as_str())
    }

    /// The shared arena underlying all plans in this set.
    pub fn arena(&self) -> &SharedArena {
        &self.arena
    }
}

fn static_shape(dims: &[ShapeDim]) -> Option<Vec<usize>> {
    let mut out = Vec::with_capacity(dims.len());
    for dim in dims {
        match dim {
            ShapeDim::Static(n) => out.push(usize::try_from(*n).ok()?),
            ShapeDim::Expr(_) => return None,
        }
    }
    Some(out)
}

fn expected_bytes(name: &str, dtype: DType, shape: &[usize]) -> Result<u64> {
    let elements = shape
        .iter()
        .try_fold(1u128, |acc, &d| acc.checked_mul(d as u128))
        .ok_or_else(|| Error::Launch(format!("weight '{name}' of shape {shape:?} overflows element count")))?;
    let bytes = elements.checked_mul(dtype.size() as u128).ok_or_else(|| {
        Error::Launch(format!("weight '{name}' of shape {shape:?} and dtype {} overflows byte size", dtype.name()))
    })?;
    u64::try_from(bytes).map_err(|_| {
        Error::Launch(format!(
            "weight '{name}' of shape {shape:?} and dtype {} does not fit in u64 bytes",
            dtype.name()
        ))
    })
}

fn align_up(len: usize, align: usize) -> Result<usize> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    len.checked_add(mask)
        .map(|n| n & !mask)
        .ok_or_else(|| Error::Launch("weight arena size overflows address space".to_owned()))
}

fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn check_prefix(entry: &WeightEntry, shape: &[usize]) -> Result<()> {
    if entry.shape.is_empty() {
        return Err(Error::Launch(format!(
            "weight '{}' is a scalar (shape []) and cannot be prefix-sliced to {shape:?}",
            entry.name
        )));
    }
    if shape.len() != entry.shape.len() {
        return Err(Error::Launch(format!(
            "weight '{}' has shape {:?} (rank {}), cannot prefix-slice to {shape:?} (rank {})",
            entry.name,
            entry.shape,
            entry.shape.len(),
            shape.len()
        )));
    }
    if shape[1..] != entry.shape[1..] {
        return Err(Error::Launch(format!(
            "weight '{}' has trailing dimensions {:?}, cannot prefix-slice to {shape:?}",
            entry.name,
            &entry.shape[1..]
        )));
    }
    if shape[0] > entry.shape[0] {
        return Err(Error::Launch(format!(
            "weight '{}' has leading dimension {}, cannot prefix-slice to {}",
            entry.name, entry.shape[0], shape[0]
        )));
    }
    Ok(())
}

fn validate_packed(total_bytes: u64, entries: &[WeightEntry]) -> Result<HashMap<String, usize>> {
    let mut by_name = HashMap::with_capacity(entries.len());
    let mut spans: Vec<(u64, u64, &str)> = Vec::with_capacity(entries.len());
    for (idx, entry) in entries.iter().enumerate() {
        if by_name.insert(entry.name.clone(), idx).is_some() {
            return Err(Error::Launch(format!("weight '{}' appears twice in the packed weight arena", entry.name)));
        }
        if !entry.offset.is_multiple_of(WEIGHT_ALIGNMENT as u64) {
            return Err(Error::Launch(format!(
                "weight '{}' offset {} is not aligned to {WEIGHT_ALIGNMENT} bytes",
                entry.name, entry.offset
            )));
        }
        let expected = expected_bytes(&entry.name, entry.dtype, &entry.shape)?;
        if entry.bytes != expected {
            return Err(Error::Launch(format!(
                "weight '{}' of shape {:?} and dtype {} declares {} bytes, expected {expected}",
                entry.name,
                entry.shape,
                entry.dtype.name(),
                entry.bytes
            )));
        }
        let end = entry
            .offset
            .checked_add(entry.bytes)
            .ok_or_else(|| Error::Launch(format!("weight '{}' range overflows u64", entry.name)))?;
        if end > total_bytes {
            return Err(Error::Launch(format!(
                "weight '{}' range [{}..{end}) exceeds packed buffer length {total_bytes}",
                entry.name, entry.offset
            )));
        }
        spans.push((entry.offset, end, entry.name.as_str()));
    }
    spans.sort_by_key(|(start, end, _)| (*start, *end));
    for pair in spans.windows(2) {
        let (a_start, a_end, a_name) = pair[0];
        let (b_start, _b_end, b_name) = pair[1];
        if a_end > b_start && a_end > a_start {
            return Err(Error::Launch(format!(
                "weights '{a_name}' ([{a_start}..{a_end})) and '{b_name}' (starting at {b_start}) overlap in the packed weight arena"
            )));
        }
    }
    Ok(by_name)
}

fn upload_bytes(stream: &Arc<CudaStream>, bytes: &[u8]) -> Result<CudaSlice<u8>> {
    let slice = if bytes.is_empty() {
        // Keep a valid non-null device allocation even for an empty arena.
        stream.alloc_zeros::<u8>(1).map_err(Error::driver("cuMemAllocAsync"))?
    } else {
        stream.clone_htod(bytes).map_err(Error::driver("cuMemcpyHtoDAsync"))?
    };
    // Synchronize the upload stream once at arena creation so immutable weights are immediately visible to every stream and GreenContext
    // sharing this device's primary virtual address space without cross-stream H2D races.
    stream.synchronize().map_err(Error::driver("cuStreamSynchronize"))?;
    Ok(slice)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_packs_256_byte_aligned_entries_and_verifies_sha256() {
        let mut b = WeightArenaBuilder::new();
        let w0 = vec![1u8; 6]; // [3] bf16 -> 6 bytes
        let w1 = vec![2u8; 16]; // [4] f32 -> 16 bytes
        let w2 = vec![3u8; 4]; // [] f32 scalar -> 4 bytes
        let w0_sha = sha256_hex(&w0);
        b.push_checked("w0", DType::Bf16, vec![3], &w0, &w0_sha).unwrap();
        b.push("w1", DType::F32, vec![4], &w1).unwrap();
        b.push("w2", DType::F32, vec![], &w2).unwrap();

        assert_eq!(b.len(), 3);
        assert!(!b.is_empty());
        assert_eq!(b.entry("w0").unwrap().offset, 0);
        assert_eq!(b.entry("w0").unwrap().bytes, 6);
        assert_eq!(b.entry("w1").unwrap().offset, 256);
        assert_eq!(b.entry("w1").unwrap().bytes, 16);
        assert_eq!(b.entry("w2").unwrap().offset, 512);
        assert_eq!(b.entry("w2").unwrap().bytes, 4);
        assert_eq!(b.total_bytes(), 516);

        let (packed, entries) = b.finish_packed();
        assert_eq!(packed.len(), 516);
        assert_eq!(&packed[0..6], &w0[..]);
        assert!(packed[6..256].iter().all(|&x| x == 0));
        assert_eq!(&packed[256..272], &w1[..]);
        assert_eq!(&packed[512..516], &w2[..]);
        validate_packed(packed.len() as u64, &entries).unwrap();
    }

    #[test]
    fn builder_refuses_duplicate_size_mismatch_and_bad_sha256() {
        let mut b = WeightArenaBuilder::new();
        b.push("a", DType::F32, vec![2], &[0u8; 8]).unwrap();
        assert!(b.push("a", DType::F32, vec![2], &[0u8; 8]).is_err());
        assert!(b.push("bad_size", DType::F32, vec![2], &[0u8; 4]).is_err());
        assert!(matches!(b.push_checked("bad_pin", DType::U8, vec![1], &[1], "not-hex"), Err(Error::BadPin(_))));
        let wrong_sha = "0".repeat(64);
        assert!(b.push_checked("mismatch", DType::U8, vec![1], &[1], &wrong_sha).is_err());
    }

    #[test]
    fn validate_packed_refuses_unaligned_oob_and_overlap() {
        let unaligned = vec![WeightEntry { name: "u".into(), dtype: DType::U8, shape: vec![4], offset: 16, bytes: 4 }];
        assert!(validate_packed(512, &unaligned).is_err());

        let oob = vec![WeightEntry { name: "o".into(), dtype: DType::U8, shape: vec![16], offset: 256, bytes: 16 }];
        assert!(validate_packed(260, &oob).is_err());

        let overlap = vec![
            WeightEntry { name: "a".into(), dtype: DType::U8, shape: vec![300], offset: 0, bytes: 300 },
            WeightEntry { name: "b".into(), dtype: DType::U8, shape: vec![16], offset: 256, bytes: 16 },
        ];
        assert!(validate_packed(512, &overlap).is_err());
    }

    #[test]
    fn prefix_validation_accepts_leading_slice_and_refuses_mismatches() {
        let entry = WeightEntry {
            name: "pe".into(),
            dtype: DType::Bf16,
            shape: vec![4096, 512],
            offset: 0,
            bytes: 4096 * 512 * 2,
        };
        check_prefix(&entry, &[128, 512]).unwrap();
        check_prefix(&entry, &[4096, 512]).unwrap();
        assert!(check_prefix(&entry, &[4097, 512]).is_err());
        assert!(check_prefix(&entry, &[128, 256]).is_err());
        assert!(check_prefix(&entry, &[128]).is_err());

        let scalar = WeightEntry { name: "s".into(), dtype: DType::F32, shape: vec![], offset: 0, bytes: 4 };
        assert!(check_prefix(&scalar, &[]).is_err());
    }

    #[test]
    fn builder_packs_nvfp4_and_mxfp8_with_auto_128x4_swizzle() {
        let mut b = WeightArenaBuilder::new();
        // NVFP4 [135, 64] -> packed data [135, 32] u8, raw scales [135, 4] e4m3 -> auto-swizzled [256, 4] e4m3 + f32 global_scale
        let nvfp4 = BlockScaledFormat::NVFP4.with_layout(ScaleLayout::CublasLt128x4);
        let data = vec![0x5Au8; 135 * 32];
        let raw_scales: Vec<u8> = (0..135 * 4).map(|i| (i % 127) as u8).collect();
        b.push_block_scaled("w_nvfp4", nvfp4, &[135, 64], &data, &raw_scales, Some(0.25)).unwrap();

        let e_data = b.entry("w_nvfp4").unwrap();
        let e_scale = b.entry("w_nvfp4__scale").unwrap().clone();
        let e_gs = b.entry("w_nvfp4__global_scale").unwrap();
        assert_eq!(e_data.dtype, DType::U8);
        assert_eq!(e_data.shape, vec![135, 32]);
        assert_eq!(e_scale.dtype, DType::E4m3);
        assert_eq!(e_scale.shape, vec![256, 4]);
        assert_eq!(e_gs.dtype, DType::F32);
        assert_eq!(e_gs.shape, vec![1]);

        let (packed, entries) = b.finish_packed();
        validate_packed(packed.len() as u64, &entries).unwrap();
        // Verify stored swizzled scales roundtrip back to raw_scales!
        let stored_scales = &packed[e_scale.offset as usize..(e_scale.offset + e_scale.bytes) as usize];
        assert_eq!(crate::quant::unswizzle_scales_128x4(stored_scales, 135, 4).unwrap(), raw_scales);

        // Exact multiple of 128x4 (rows=256, k_blocks=8): push_block_scaled MUST still swizzle, while
        // push_block_scaled_preswizzled stores verbatim.
        let mxfp8 = BlockScaledFormat::MXFP8.with_layout(ScaleLayout::CublasLt128x4);
        let mx_data = vec![0x3Cu8; 256 * 256];
        let mx_raw: Vec<u8> = (0..256 * 8).map(|i| ((i * 7 + 3) % 251) as u8).collect();
        let mx_swiz = swizzle_scales_128x4(&mx_raw, 256, 8).unwrap();
        assert_ne!(mx_swiz, mx_raw);
        let mut b2 = WeightArenaBuilder::new();
        b2.push_block_scaled("w_mx", mxfp8, &[256, 256], &mx_data, &mx_raw, None).unwrap();
        b2.push_block_scaled_preswizzled("w_mx_pre", mxfp8, &[256, 256], &mx_data, &mx_swiz, None).unwrap();
        let e1 = b2.entry("w_mx__scale").unwrap().clone();
        let e2 = b2.entry("w_mx_pre__scale").unwrap().clone();
        let (p2, _) = b2.finish_packed();
        let s1 = &p2[e1.offset as usize..(e1.offset + e1.bytes) as usize];
        let s2 = &p2[e2.offset as usize..(e2.offset + e2.bytes) as usize];
        assert_eq!(s1, mx_swiz.as_slice());
        assert_eq!(s2, mx_swiz.as_slice());

        // Missing global_scale on NVFP4 is refused.
        let mut bad = WeightArenaBuilder::new();
        assert!(bad.push_block_scaled("w_bad", nvfp4, &[135, 64], &data, &raw_scales, None).is_err());
    }
}
