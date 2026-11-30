//! The canary of a pinned library entry: operands made of a seed, and the digest of the result the pin computes from them, both made on the device
//! by the two kernels of `canary.ptx` (`docs/en/manifest-schema-3.md`, section 9.4; a cuDNN convolution's canary, `crate::conv`, and a cuBLASLt
//! matmul's, section 9.5, `crate::gemm`).
//!
//! The PTX is the same text as Python's `tilefish._canary.CANARY_PTX`, which the driver compiles for the device it is loaded on, once per context
//! while a load holds it ([`kernels`]). [`canary_bytes`] and [`canary_digest`] are the same computations on the host: references, for the tests.

use std::sync::{Arc, Mutex, Weak};

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtrMut, LaunchConfig, PushKernelArg};

use crate::error::{Error, Result};
use crate::tensor::DType;

/// The PTX of the canary's kernels (the operands and the digest), the same text as Python's `tilefish._canary.CANARY_PTX`: the driver compiles
/// it for the device it is loaded on.
const CANARY_PTX: &str = include_str!("canary.ptx");
/// The largest seed of a canary (a `u32`).
pub(crate) const MAX_CANARY_SEED: u64 = (1 << 32) - 1;
const CANARY_BLOCK: u32 = 256;
const CANARY_FILL_BLOCKS: u64 = 65535;
const CANARY_DIGEST_BLOCKS: u64 = 1024;
const MIX_GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
const DIGEST_K1: u64 = 0x243F_6A88_85A3_08D3;
const DIGEST_K2: u64 = 0x1319_8A2E_0370_7344;

/// splitmix64's finalizer of `v + 0x9E3779B97F4A7C15` (wrapping), the mix of the canary's kernels.
fn mix64(v: u64) -> u64 {
    let mut z = v.wrapping_add(MIX_GOLDEN);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The base of a canary operand's elements: `mix(2 * seed + tag)`.
fn canary_base(seed: u64, tag: u8) -> u64 {
    mix64(2 * seed + u64::from(tag))
}

/// The most significant byte of a canary element: f16 an exponent field of 7 to 14, bf16 and f32 exponents 110 to 125; the sign and the low bits stay.
fn canary_top_byte(dtype: DType, b: u32) -> u32 {
    match dtype {
        DType::F16 => (b & 0x80) | ((7 + ((b >> 2) & 7)) << 2) | (b & 3),
        _ => (b & 0x80) | (55 + (b & 7)),
    }
}

/// The first `elements` elements of a canary operand of `dtype` (f16, bf16 or f32; tag 0 for a convolution's `x` and a GEMM's `a`, 1 for `w` and
/// `b`, 2 for a GEMM's `bias`, 3 for its `c`), little-endian, made on the host: what the fill kernel of `canary.ptx` makes on the device (Python's
/// `tilefish._canary.canary_bytes`). Element `i` is made of `h = mix(base + i)`, `base = mix(2 * seed + tag)`: its low 16 bits (f16, bf16) or 32
/// bits (f32), the most significant byte put in a range of exponents (finite, normal, many orders of magnitude: sums whose rounding depends on their
/// order). A reference, for the tests.
pub fn canary_bytes(dtype: DType, seed: u64, tag: u8, elements: u64) -> Vec<u8> {
    let first = canary_base(seed, tag);
    let mut out = Vec::with_capacity(elements as usize * dtype.size());
    for i in 0..elements {
        let h = mix64(first.wrapping_add(i));
        if dtype == DType::F32 {
            let r = h as u32;
            out.extend_from_slice(&((canary_top_byte(dtype, r >> 24) << 24) | (r & 0x00FF_FFFF)).to_le_bytes());
        } else {
            let r = (h & 0xFFFF) as u32;
            out.extend_from_slice(&(((canary_top_byte(dtype, r >> 8) << 8) | (r & 0xFF)) as u16).to_le_bytes());
        }
    }
    out
}

/// The canary's digest of a result's bytes, on the host: what the digest kernel of `canary.ptx` adds on the device (Python's
/// `tilefish._canary.digest_of`). The bytes as 32-bit little-endian words `w_j` (zero-padded to a whole word), `s1 = sum w_j * (mix(j ^ K1) | 1)` and
/// `s2 = sum w_j * (mix(j ^ K2) | 1)` modulo 2^64, written as 16 lowercase hex digits each: a sum that does not depend on its order, which one changed
/// word always changes.
pub fn canary_digest(bytes: &[u8]) -> String {
    let (mut s1, mut s2) = (0u64, 0u64);
    for (j, chunk) in bytes.chunks(4).enumerate() {
        let mut word = [0u8; 4];
        word[..chunk.len()].copy_from_slice(chunk);
        let w = u64::from(u32::from_le_bytes(word));
        s1 = s1.wrapping_add(w.wrapping_mul(mix64(j as u64 ^ DIGEST_K1) | 1));
        s2 = s2.wrapping_add(w.wrapping_mul(mix64(j as u64 ^ DIGEST_K2) | 1));
    }
    format!("{s1:016x}{s2:016x}")
}

/// Whether `h` is 32 lowercase hex digits (a canary's digest).
pub(crate) fn is_digest32(h: &str) -> bool {
    h.len() == 32 && h.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// The kernels of `canary.ptx` in one context: one module per context, shared by every canary run there while a load holds it.
#[derive(Debug)]
pub(crate) struct Kernels {
    fill: CudaFunction,
    digest: CudaFunction,
}

/// The canary kernels of each context that has them alive, by the address of its `CUcontext` (an entry whose kernels are gone is replaced; one that
/// is alive keeps its module, and the module its context, so no other context has that address meanwhile).
static KERNELS: Mutex<Vec<(usize, Weak<Kernels>)>> = Mutex::new(Vec::new());

/// The canary's kernels in `ctx`, loaded (the driver compiles `canary.ptx`) when the context has none alive.
pub(crate) fn kernels(ctx: &Arc<CudaContext>) -> Result<Arc<Kernels>> {
    let key = ctx.cu_ctx() as usize;
    let mut all = KERNELS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    all.retain(|(_, weak)| weak.strong_count() > 0);
    if let Some(found) = all.iter().find(|(k, _)| *k == key).and_then(|(_, weak)| weak.upgrade()) {
        return Ok(found);
    }
    let module = ctx
        .load_module(cudarc::nvrtc::Ptx::from_src(CANARY_PTX))
        .map_err(Error::driver("cuModuleLoadData(canary.ptx)"))?;
    let fill = module.load_function("tilefish_canary_fill").map_err(Error::driver("cuModuleGetFunction"))?;
    let digest = module.load_function("tilefish_canary_digest").map_err(Error::driver("cuModuleGetFunction"))?;
    let kernels = Arc::new(Kernels { fill, digest });
    all.push((key, Arc::downgrade(&kernels)));
    Ok(kernels)
}

/// The grid of a canary kernel over `count` items, at most `most` blocks (the kernels loop over what one grid does not cover).
fn blocks(count: u64, most: u64) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (count.div_ceil(u64::from(CANARY_BLOCK)).clamp(1, most) as u32, 1, 1),
        block_dim: (CANARY_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl Kernels {
    /// Enqueue the fill of `elements` elements of `dtype` at `ptr` with the canary operand of `seed` and `tag` ([`canary_bytes`]) on `stream`.
    ///
    /// # Safety
    ///
    /// `stream` must be a stream of the context the kernels were loaded in, and `ptr` the address of device memory of that context that holds at
    /// least `elements` elements of `dtype` and stays allocated until the work has completed on `stream`.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn fill(
        &self,
        stream: &CudaStream,
        ptr: u64,
        elements: u64,
        dtype: DType,
        seed: u64,
        tag: u8,
    ) -> Result<()> {
        let kind: u32 = match dtype {
            DType::F16 => 0,
            DType::Bf16 => 1,
            _ => 2,
        };
        let base = canary_base(seed, tag);
        let mut launch = stream.launch_builder(&self.fill);
        launch.arg(&ptr).arg(&elements).arg(&base).arg(&kind);
        // SAFETY: the kernel's parameters are (u64 address, u64 count, u64 base, u32 kind), as pushed; the memory is the caller's contract.
        unsafe { launch.launch(blocks(elements, CANARY_FILL_BLOCKS)) }
            .map_err(Error::driver("cuLaunchKernel(tilefish_canary_fill)"))?;
        Ok(())
    }

    /// Enqueue the digest of the `words` 32-bit words at `ptr` on `stream`: its two sums are added into the two `u64` at `sums` (zeroed first).
    ///
    /// # Safety
    ///
    /// `stream` must be a stream of the context the kernels were loaded in; `ptr` the address of at least `words` words and `sums` of two `u64` of
    /// device memory of that context, allocated until the work has completed on `stream`.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn digest(&self, stream: &CudaStream, ptr: u64, words: u64, sums: u64) -> Result<()> {
        let mut launch = stream.launch_builder(&self.digest);
        launch.arg(&ptr).arg(&words).arg(&sums);
        // SAFETY: the kernel's parameters are (u64 address, u64 count, u64 address), as pushed; the memory is the caller's contract.
        unsafe { launch.launch(blocks(words, CANARY_DIGEST_BLOCKS)) }
            .map_err(Error::driver("cuLaunchKernel(tilefish_canary_digest)"))?;
        Ok(())
    }
}

/// Buffer byte sizes required by one canary invocation (GEMM or convolution).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CanarySizes {
    /// First operand (`a` for GEMM, `x` for convolution).
    pub op0_bytes: u64,
    /// Second operand (`b` for GEMM, `w` for convolution).
    pub op1_bytes: u64,
    /// Optional third operand (`bias` for GEMM, 0 for convolution).
    pub op2_bytes: u64,
    /// Optional fourth operand (`c` for GEMM with beta=1, 0 for convolution).
    pub op3_bytes: u64,
    /// Output buffer padded up to a multiple of 4 bytes (`out` for GEMM, `y` for convolution).
    pub out_bytes: u64,
    /// Workspace bytes passed to the library call (`required` for GEMM / convolution).
    pub workspace_bytes: u64,
}

impl CanarySizes {
    /// Grow each buffer requirement to cover `other` as well.
    pub(crate) fn merge(&mut self, other: Self) {
        self.op0_bytes = self.op0_bytes.max(other.op0_bytes);
        self.op1_bytes = self.op1_bytes.max(other.op1_bytes);
        self.op2_bytes = self.op2_bytes.max(other.op2_bytes);
        self.op3_bytes = self.op3_bytes.max(other.op3_bytes);
        self.out_bytes = self.out_bytes.max(other.out_bytes);
        self.workspace_bytes = self.workspace_bytes.max(other.workspace_bytes);
    }
}

/// Device addresses of the batch-scoped scratch buffers owned by [`run_batch`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct CanaryScratchPtrs {
    pub op0: u64,
    pub op1: u64,
    pub op2: Option<u64>,
    pub op3: Option<u64>,
    pub out: u64,
    pub workspace: Option<u64>,
}

/// Live batch execution context passed to each canary enqueue callback inside [`run_batch`].
///
/// The scratch buffers and `sums` array are owned by [`run_batch`], live on `stream`, and remain allocated until
/// [`run_batch`] synchronizes `stream` via `clone_dtoh(&sums)` and drops them all immediately on return.
pub(crate) struct CanaryBatchContext<'a> {
    stream: &'a CudaStream,
    kernels: &'a Kernels,
    ptrs: CanaryScratchPtrs,
    sizes: CanarySizes,
    sums_ptr: u64,
    count: usize,
}

impl<'a> CanaryBatchContext<'a> {
    pub(crate) fn stream(&self) -> &'a CudaStream {
        self.stream
    }

    pub(crate) fn kernels(&self) -> &'a Kernels {
        self.kernels
    }

    pub(crate) fn ptrs(&self) -> CanaryScratchPtrs {
        self.ptrs
    }

    /// Check that the batch's scratch buffers are large enough for `need` and return the device address of slot `slot`'s
    /// 16-byte (`[u64; 2]`) digest accumulator.
    pub(crate) fn slot_sums_ptr(&self, need: CanarySizes, slot: usize) -> Result<u64> {
        if slot >= self.count {
            return Err(Error::Launch("canary batch slot out of bounds".to_owned()));
        }
        if need.op0_bytes > self.sizes.op0_bytes
            || need.op1_bytes > self.sizes.op1_bytes
            || need.op2_bytes > self.sizes.op2_bytes
            || need.op3_bytes > self.sizes.op3_bytes
            || need.out_bytes > self.sizes.out_bytes
            || need.workspace_bytes > self.sizes.workspace_bytes
        {
            return Err(Error::Launch("canary scratch buffer smaller than required".to_owned()));
        }
        Ok(self.sums_ptr + (slot as u64) * 16)
    }
}

/// Zero `bytes` of device memory at `ptr` asynchronously on `stream`.
///
/// # Safety
///
/// `stream` must be a live stream of the context current on this thread, and `ptr` must address at least `bytes`
/// bytes of device memory of that context that stay allocated until the memset completes on `stream`.
#[allow(unsafe_code)]
pub(crate) unsafe fn memset_zero(stream: &CudaStream, ptr: u64, bytes: usize) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    // SAFETY: caller upholds the contract above.
    unsafe { cudarc::driver::result::memset_d8_async(ptr, 0, bytes, stream.cu_stream()) }
        .map_err(Error::driver("cuMemsetD8Async"))
}

/// Run `count` uncached canaries asynchronously on ONE non-blocking stream with ONE reusable set of max-sized scratch
/// buffers, perform ONE `clone_dtoh` sync to retrieve every 16-byte digest, and drop all GPU scratch immediately.
pub(crate) fn run_batch<F>(
    ctx: &Arc<CudaContext>,
    sizes: CanarySizes,
    count: usize,
    enqueue_all: F,
) -> Result<Vec<String>>
where
    F: FnOnce(&CanaryBatchContext<'_>) -> Result<()>,
{
    if count == 0 {
        return Ok(Vec::new());
    }
    let kernels = kernels(ctx)?;
    let stream = ctx.new_stream().map_err(Error::driver("cuStreamCreate"))?;
    let alloc = |bytes: u64| -> Result<CudaSlice<u8>> {
        let len = usize::try_from(bytes)
            .map_err(|_| Error::Launch("a canary buffer does not fit the address space".to_owned()))?;
        stream.alloc_zeros::<u8>(len).map_err(Error::driver("cuMemAllocAsync"))
    };
    let mut op0 = alloc(sizes.op0_bytes.max(1))?;
    let mut op1 = alloc(sizes.op1_bytes.max(1))?;
    let mut op2 = if sizes.op2_bytes > 0 { Some(alloc(sizes.op2_bytes)?) } else { None };
    let mut op3 = if sizes.op3_bytes > 0 { Some(alloc(sizes.op3_bytes)?) } else { None };
    let mut out = alloc(sizes.out_bytes.max(4))?;
    let mut workspace = if sizes.workspace_bytes > 0 { Some(alloc(sizes.workspace_bytes)?) } else { None };
    let mut sums = stream.alloc_zeros::<u64>(count * 2).map_err(Error::driver("cuMemAllocAsync"))?;
    ctx.bind_to_thread().map_err(Error::driver("cuCtxSetCurrent"))?;
    {
        let (op0_ptr, _g0) = op0.device_ptr_mut(&stream);
        let (op1_ptr, _g1) = op1.device_ptr_mut(&stream);
        let g2 = op2.as_mut().map(|s| s.device_ptr_mut(&stream));
        let g3 = op3.as_mut().map(|s| s.device_ptr_mut(&stream));
        let (out_ptr, _go) = out.device_ptr_mut(&stream);
        let gws = workspace.as_mut().map(|s| s.device_ptr_mut(&stream));
        let (sums_ptr, _gs) = sums.device_ptr_mut(&stream);
        let batch_ctx = CanaryBatchContext {
            stream: &stream,
            kernels: &kernels,
            ptrs: CanaryScratchPtrs {
                op0: op0_ptr,
                op1: op1_ptr,
                op2: g2.as_ref().map(|(p, _)| *p),
                op3: g3.as_ref().map(|(p, _)| *p),
                out: out_ptr,
                workspace: gws.as_ref().map(|(p, _)| *p),
            },
            sizes,
            sums_ptr,
            count,
        };
        enqueue_all(&batch_ctx)?;
    }
    let host = stream.clone_dtoh(&sums).map_err(Error::driver("cuMemcpyDtoHAsync"))?;
    // Drop all scratch buffers and the temporary stream immediately so no VRAM lingers after verification.
    drop((op0, op1, op2, op3, out, workspace, sums, stream));
    Ok((0..count).map(|i| format!("{:016x}{:016x}", host[2 * i], host[2 * i + 1])).collect())
}
