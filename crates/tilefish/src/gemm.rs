//! A pinned cuBLASLt GEMM of a manifest's `library` section, loaded and launched with the checks of a kernel.
//!
//! `out[M, N] = a[M, K] @ b[N, K]^T (+ bias[N])` in tilefish's row-major terms (`b[K, N]` and no transpose for the layout NN): bf16, f16
//! or f32 operands (f32 ones multiplied as f32, TF32 off), an f32 accumulator, one rounding to the result's type (theirs, or f32) at the end,
//! the bias (of the result's type) added in f32 before it (`docs/en/manifest-schema-3.md`, section 9). The entry pins the 64 bytes of the algorithm that
//! cuBLASLt's heuristic ranked first under a workspace limit, with the cuBLASLt version that chose it and the SM count of the device it
//! was chosen on; [`Manifest::gemm`] refuses a device of another SM count (an algorithm is chosen for the multiprocessors it runs on: a MIG
//! slice has fewer than the whole GPU), another version (an algorithm id names other kernels in another version), vets the 64 bytes the way Python's binding does (a weak check by the
//! library itself would accept several corruptions and crash the process on some), and has the library approve the algorithm for the
//! problem. A launch is then [`Gemm::launch`] on a cudarc stream, which checks everything [`Kernel::launch`](crate::Kernel::launch)
//! does of its tensors (shapes bound to the entry's dimensions, the exact bucket, dtypes, contiguity, 16-byte alignment, the device and
//! context, aliasing) and orders the slices with the same events and the same refusal of a capture; or `unsafe` [`Gemm::launch_raw`], with
//! regions, which is how it is captured in a CUDA graph.
//!
//! **The workspace is the caller's.** cuBLASLt needs scratch memory the algorithm names (`workspace_required`, never more than the entry's
//! `workspace_bytes`, which is what Python provides), and an allocation inside a launch is an allocation inside a graph capture. So the
//! last of a launch's tensors is the workspace, a `TensorMut<U8>` of at least [`Gemm::workspace_required`] bytes (a cudarc slice, or a
//! region), 256-byte aligned, which the call writes: it must not overlap an operand, and two launches that share one are ordered by
//! cudarc's write tracking and the crate's writer-waits-for-readers rule like any other written tensor (on one stream, by stream order).
//! [`Gemm::alloc_workspace`] allocates [`Gemm::workspace_bytes`], the entry's size.
//!
//! **A GEMM with an epilogue** (`impl: "cublaslt.matmul"`, section 9.5) is the same with the entry's [`GemmEpilogue`] set on every check and run
//! (`none`, `bias`, `relu`, `relu_bias`) and, for `beta` 1, `c [M, N]` (the layout and the type of `out`) added to the accumulator before it: a
//! call is `a`, `b`, [`bias`], [`c`], `out` and the workspace. Every epilogue but `none` gets no split-K unless the entry opts in
//! ([`reduction_problem`]). Its entry may have a canary ([`crate::MatmulCanary`]): the load runs the pin on operands made of the canary's seed on
//! the device and refuses another digest of `out` than the one export recorded (cuBLASLt exposes no build number, and two builds of one version
//! could run other kernels for the pin), on a stream of its own, never the NULL stream, as a convolution's canary ([`Gemm::check_canary`] runs it
//! again).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock, Mutex, Weak};

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};

use crate::canary::{CanaryBatchContext, CanarySizes};
use crate::error::{Error, PreconditionKind, Result};
use crate::ffi::cublaslt::{self, Algo, AlgoConfig, Handle, Problem, ScalePointers};
use crate::ffi::green::PartitionCacheDomain;
use crate::kernel::Arch;
use crate::library::{
    GemmEpilogue, GemmForm, GemmLayout, LibraryEntry, LibraryImpl, MatmulCanary, MatmulContract, ScaleMode,
};
use crate::manifest::{Access, Manifest};
use crate::plan::{DeviceInfo, Plan};
use crate::quant::ScalarFormat;
use crate::tensor::{DType, TensorArg};

/// The alignment of the workspace pointer (cuBLASLt asks for 16 bytes at least, and recommends 256: cudarc's allocations are).
const WORKSPACE_ALIGNMENT: u64 = 256;
// cublasLt.h, cublasLtNumericalImplFlags_t (the same values in the headers of cuBLAS 12.8.4 and 13.1.0)
const ACCUMULATOR_TYPE_MASK: u64 = 0xFF << 8;
const ACCUMULATOR_32F: u64 = 0x02 << 8;
const INPUT_TYPE_MASK: u64 = 0xFF << 16;
const INPUT_32F: u64 = 0x08 << 16;
/// `CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_*`, as a message names them.
const INPUT_NAMES: [(u64, &str); 8] = [
    (0x01 << 16, "f16"),
    (0x02 << 16, "bf16"),
    (0x04 << 16, "tf32"),
    (0x08 << 16, "f32"),
    (0x10 << 16, "f64"),
    (0x20 << 16, "i8"),
    (0x40 << 16, "e4m3"),
    (0x80 << 16, "e5m2"),
];
/// cublas_api.h, `cublasComputeType_t`: the f32 compute types (`_EMULATED_16BFX9` is new in cuBLAS 12.9, read from the 13.1.0 header).
const COMPUTE_32F: u32 = 68;
const COMPUTE_TYPE_NAMES: [(u32, &str); 6] = [
    (68, "CUBLAS_COMPUTE_32F"),
    (69, "CUBLAS_COMPUTE_32F_PEDANTIC"),
    (74, "CUBLAS_COMPUTE_32F_FAST_16F"),
    (75, "CUBLAS_COMPUTE_32F_FAST_16BF"),
    (77, "CUBLAS_COMPUTE_32F_FAST_TF32"),
    (78, "CUBLAS_COMPUTE_32F_EMULATED_16BFX9"),
];
/// Where `cublasLtMatmulAlgoInit` writes the compute type in the 64 bytes of an algorithm (a little-endian `int32`; measured with cuBLASLt 12.8.4
/// and 13.1.0, as Python's `ALGO_COMPUTE_TYPE_OFFSET`).
const ALGO_COMPUTE_TYPE_OFFSET: usize = 52;
const REDUCTION_NONE: u32 = 0;
const REDUCTION_INPLACE: u32 = 1;
const REDUCTION_COMPUTE_TYPE: u32 = 2;
const REDUCTION_OUTPUT_TYPE: u32 = 4;
/// The alignment of every operand tilefish guarantees (and the library is told: `MIN_ALIGNMENT_{A,B,C,D}_BYTES = 16`).
const OPERAND_ALIGNMENT: u32 = 16;

/// The cuBLASLt handle of a CUDA context, shared by every GEMM loaded in that context (from any manifest, alone or in a plan)
/// and alive as long as the last of them: one `cublasLtCreate` per context instead of one per GEMM stem.
#[derive(Debug)]
struct SharedCublasLtHandle {
    // handle first so `cublasLtDestroy` runs before `_context` is dropped
    handle: Handle,
    _context: Arc<CudaContext>,
}

/// Shared stateless `cublasLtHandle_t` per raw `CUcontext` address (weakly held; a live handle keeps its `CudaContext`
/// alive, so no other context can take the same address meanwhile).
static SHARED_HANDLES: LazyLock<Mutex<HashMap<usize, Weak<SharedCublasLtHandle>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// The cuBLASLt handle of a CUDA context: holding one keeps the handle the context's GEMMs share alive after the last of
/// them is dropped. `cublasLtDestroy` waits for the whole device (`cudaDeviceSynchronize`), which fails while any stream of
/// the context is being captured into a CUDA graph and invalidates that capture: a host that drops its GEMMs while
/// another thread may be capturing holds one.
#[derive(Debug, Clone)]
pub struct CublasLtHandle {
    _shared: Arc<SharedCublasLtHandle>,
}

impl CublasLtHandle {
    /// The handle the GEMMs of `ctx` share, when one is alive (`None` otherwise: this never makes one).
    pub fn existing(ctx: &Arc<CudaContext>) -> Option<Self> {
        let handles = SHARED_HANDLES.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        handles.get(&(ctx.cu_ctx() as usize)).and_then(Weak::upgrade).map(|shared| Self { _shared: shared })
    }
}

fn shared_handle(ctx: &Arc<CudaContext>) -> Result<Arc<SharedCublasLtHandle>> {
    let key = ctx.cu_ctx() as usize;
    let mut handles = SHARED_HANDLES.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    handles.retain(|_, weak| weak.strong_count() > 0);
    if let Some(found) = handles.get(&key).and_then(Weak::upgrade) {
        return Ok(found);
    }
    let shared = Arc::new(SharedCublasLtHandle { handle: Handle::new(ctx)?, _context: Arc::clone(ctx) });
    handles.insert(key, Arc::downgrade(&shared));
    Ok(shared)
}

/// Semantic key for caching `vet()` + `cublasLtMatmulAlgoCheck()` workspace results across isomorphic GEMM stems
/// and same-partition primary/green contexts.
/// Intentionally omits `stem` and `workspace_bytes` (each entry independently checks `required <= entry.workspace_bytes`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct VetKey {
    pub domain: PartitionCacheDomain,
    pub sm_count: u64,
    pub cublaslt_version: u64,
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub form: GemmForm,
    pub epilogue: GemmEpilogue,
    pub has_c: bool,
    pub allow_output_reduction: bool,
    pub sm_count_target: Option<u64>,
    pub algo: [u8; 64],
}

impl VetKey {
    pub(crate) fn from_entry(domain: PartitionCacheDomain, entry: &LibraryEntry) -> Self {
        Self {
            domain,
            sm_count: entry.sm_count,
            cublaslt_version: entry.cublaslt_version,
            m: entry.m,
            n: entry.n,
            k: entry.k,
            form: entry.form(),
            epilogue: entry.epilogue,
            has_c: entry.has_c(),
            allow_output_reduction: entry.allows_output_type_reduction(),
            sm_count_target: entry.sm_count_target,
            algo: entry.algo,
        }
    }
}

/// Process-global cache of vetted & checked cuBLASLt algorithms -> required workspace size in bytes.
static VETTED_ALGOS: LazyLock<Mutex<HashMap<VetKey, usize>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// Key for sharing immutable `cublaslt::Problem` descriptors (only for GEMMs with no per-call pointers in `MatmulDesc`:
/// `!epilogue.has_bias() && form.scale_mode.is_none()`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct StaticProblemKey {
    cublaslt_version: u64,
    m: u64,
    n: u64,
    k: u64,
    epilogue: GemmEpilogue,
    form: GemmForm,
    sm_count_target: Option<u64>,
}

static STATIC_PROBLEMS: LazyLock<Mutex<HashMap<StaticProblemKey, Weak<Problem>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn intern_static_problem(key: StaticProblemKey, created: Option<Problem>) -> Result<Arc<Problem>> {
    {
        let mut cache = STATIC_PROBLEMS.lock().unwrap_or_else(|p| p.into_inner());
        cache.retain(|_, w| w.strong_count() > 0);
        if let Some(existing) = cache.get(&key).and_then(Weak::upgrade) {
            return Ok(existing);
        }
    }
    let problem = match created {
        Some(p) => p,
        None => Problem::new(key.m, key.n, key.k, key.epilogue, None, &key.form, key.sm_count_target, None)?,
    };
    let arc = Arc::new(problem);
    let mut cache = STATIC_PROBLEMS.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(existing) = cache.get(&key).and_then(Weak::upgrade) {
        return Ok(existing);
    }
    cache.insert(key, Arc::downgrade(&arc));
    Ok(arc)
}

/// Semantic key for deduplicating verified cuBLASLt matmul canaries across isomorphic stems and same-partition contexts.
/// Intentionally omits `stem`; includes the expected `digest` so a tampered digest always misses and fails.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct GemmCanaryKey {
    pub domain: PartitionCacheDomain,
    pub sm_count: u64,
    pub cublaslt_version: u64,
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub form: GemmForm,
    pub epilogue: GemmEpilogue,
    pub has_c: bool,
    pub sm_count_target: Option<u64>,
    pub algo: [u8; 64],
    pub seed: u64,
    pub digest: String,
}

impl GemmCanaryKey {
    #[cfg(test)]
    pub(crate) fn from_entry(domain: PartitionCacheDomain, entry: &LibraryEntry, canary: &MatmulCanary) -> Self {
        Self {
            domain,
            sm_count: entry.sm_count,
            cublaslt_version: entry.cublaslt_version,
            m: entry.m,
            n: entry.n,
            k: entry.k,
            form: entry.form(),
            epilogue: entry.epilogue,
            has_c: entry.has_c(),
            sm_count_target: entry.sm_count_target,
            algo: entry.algo,
            seed: canary.seed,
            digest: canary.out_digest.clone(),
        }
    }
}

/// Process-global set of GEMM canary keys that have already passed verification in this process.
static PASSED_GEMM_CANARIES: LazyLock<Mutex<HashSet<GemmCanaryKey>>> = LazyLock::new(|| Mutex::new(HashSet::new()));

pub(crate) fn is_canary_passed(key: &GemmCanaryKey) -> bool {
    PASSED_GEMM_CANARIES.lock().unwrap_or_else(|p| p.into_inner()).contains(key)
}

pub(crate) fn mark_canaries_passed(keys: impl IntoIterator<Item = GemmCanaryKey>) {
    PASSED_GEMM_CANARIES.lock().unwrap_or_else(|p| p.into_inner()).extend(keys);
}

/// What a manifest remembers of a GEMM it loaded: the handle and the checked algorithm are shared by the GEMMs of the same context while
/// any of them is alive.
#[derive(Debug)]
pub(crate) struct CachedGemm {
    loaded: Weak<LoadedGemm>,
    plan: Arc<Plan>,
}

impl CachedGemm {
    pub(crate) fn of(gemm: &Gemm) -> Self {
        Self { loaded: Arc::downgrade(&gemm.loaded), plan: Arc::clone(&gemm.plan) }
    }

    pub(crate) fn upgrade(&self) -> Option<Gemm> {
        self.loaded.upgrade().map(|loaded| Gemm { loaded, plan: Arc::clone(&self.plan) })
    }
}

#[derive(Debug)]
pub(crate) struct LoadedGemm {
    // descriptor and handle first: destroyed before this struct's own handle on the context
    static_problem: Option<Arc<Problem>>,
    handle: Arc<SharedCublasLtHandle>,
    context: Arc<CudaContext>,
    partition_domain: PartitionCacheDomain,
    device: DeviceInfo,
    algo: Algo,
    /// What the library says the algorithm needs for the problem.
    required: usize,
    stem: String,
    arch: String,
    m: u64,
    n: u64,
    k: u64,
    implementation: LibraryImpl,
    epilogue: GemmEpilogue,
    /// Whether a call has `c` (`beta` 1).
    has_c: bool,
    form: GemmForm,
    workspace_bytes: u64,
    sm_count: u64,
    sm_count_target: Option<u64>,
    cublaslt_version: u64,
    contract: Option<MatmulContract>,
    canary: Option<MatmulCanary>,
}

/// A pinned GEMM of a manifest, loaded in a context and ready to launch. Cheap to clone; it can be shared between threads. It keeps its
/// context and its cuBLASLt handle alive.
#[derive(Debug, Clone)]
pub struct Gemm {
    loaded: Arc<LoadedGemm>,
    plan: Arc<Plan>,
}

impl Gemm {
    pub(crate) fn from_parts(loaded: Arc<LoadedGemm>, plan: Arc<Plan>) -> Self {
        Self { loaded, plan }
    }
}

/// The addresses of a checked call.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Call {
    pub a: u64,
    pub b: u64,
    pub a_scale: Option<u64>,
    pub b_scale: Option<u64>,
    pub bias: Option<u64>,
    /// `c` of a `cublaslt.matmul` with `beta` 1.
    pub c: Option<u64>,
    pub out: u64,
    /// The workspace, or 0 when the algorithm needs none.
    pub workspace: u64,
}

fn refuse(who: &str, why: impl std::fmt::Display) -> Error {
    Error::Manifest(format!("{who}: {why}"))
}

/// Refuse an algorithm that cuBLASLt itself would not have produced, before `cublasLtMatmulAlgoCheck` sees it.
///
/// Measured by Python's binding (cuBLASLt 12.8.4 on a B300): `cublasLtMatmulAlgoCheck` accepts an algorithm with a changed version field,
/// changed padding, a reserved CTA swizzling or an out-of-range custom option, and it crashes the process on a tile id of 2^31 or more. So
/// the bytes are held to what the library encodes for the configuration they read back as: the algorithm is rebuilt with
/// `cublasLtMatmulAlgoInit` (which also writes the data types, the compute type and the version) and the configuration attributes, and must
/// be byte for byte the same; the configuration must be one that the capabilities of its id list (tile, stages, swizzling, custom option);
/// it must accumulate in f32 (and, for f32 operands, multiply them as f32, not as TF32 nor in a bf16 emulation: [`numerics_problems`]) and need
/// no more than 16-byte alignment, and its split-K must go with a reduction scheme that does not round in the output type (none, or f32
/// partial sums), and a GEMM with an epilogue (a bias, a ReLU) has no split-K, or, for an entry that opts in (`allow_bf16_reduction`,
/// `allow_f16_reduction` or `allow_f32_reduction`, by the operands' type), any scheme cuBLASLt defines ([`reduction_problem`]). The algorithm is
/// rebuilt with the types of the entry (`form`): a pin of other types has other bytes and is refused. What this cannot see is a flip to another
/// valid configuration (another tile, say): that is a different, legitimate algorithm, and only the digest of the manifest vouches for the file.
fn vet(
    handle: &Handle,
    algo: &Algo,
    who: &str,
    allow_reduction: bool,
    epilogue: GemmEpilogue,
    form: &GemmForm,
) -> Result<AlgoConfig> {
    let bytes = algo.to_bytes();
    let hex: String = bytes[..8].iter().map(|b| format!("{b:02x}")).collect();
    let head = format!(
        "{who}: the pinned cuBLASLt algorithm {hex}... is not one cuBLASLt produces for {} with f32 accumulation",
        form.what()
    );
    let library = |e: Error| refuse(&head, e);
    let config = algo.config().map_err(library)?;
    let fresh = Algo::init(handle, config.id, form)
        .map_err(|e| Error::Manifest(format!("{head}: algorithm id {} is unknown ({e})", config.id)))?;
    let caps = fresh.caps().map_err(library)?;
    let mut problems: Vec<String> = Vec::new();
    // an algorithm that has no tile (or stages) ids lists none and uses the _UNDEFINED value (0)
    let listed = |ids: &[u32], id: u32| if ids.is_empty() { id == 0 } else { ids.contains(&id) };
    if !listed(&caps.tile_ids, config.tile_id) {
        problems.push(format!(
            "tile id {} is not one of the {} that algorithm {} has",
            config.tile_id,
            caps.tile_ids.len(),
            config.id
        ));
    }
    // cuBLASLt 13.4 FP8 kernels on sm_120 (id 67) return stages_id (16/17) and cta_swizzling=1 from GetHeuristic that
    // AlgoCapGetAttribute omits, yet AlgoConfigSetAttribute round-trips the exact 64 bytes and AlgoCheck approves them.
    if form.scale_mode.is_none() && !listed(&caps.stages_ids, config.stages_id) {
        problems.push(format!(
            "stages id {} is not one of the {} that algorithm {} has",
            config.stages_id,
            caps.stages_ids.len(),
            config.id
        ));
    }
    let swizzling_limit = if form.scale_mode.is_some() { caps.cta_swizzling.max(1) } else { caps.cta_swizzling };
    if config.cta_swizzling > swizzling_limit {
        problems.push(format!(
            "CTA swizzling {} is not supported (algorithm {} takes up to {})",
            config.cta_swizzling, config.id, swizzling_limit
        ));
    }
    if i64::from(config.custom_option) > i64::from(caps.custom_option_max) {
        problems.push(format!(
            "custom option {} is above the maximum {} of algorithm {}",
            config.custom_option, caps.custom_option_max, config.id
        ));
    }
    if let Some(problem) =
        reduction_problem(config.splitk_num, config.reduction_scheme, allow_reduction, epilogue, form)
    {
        problems.push(problem);
    }
    problems.extend(numerics_problems(caps.numerical_impl_flags, compute_type_of(&fresh.to_bytes()), form));
    for (name, needed) in ["A", "B", "C", "D"].into_iter().zip(caps.min_alignment) {
        if needed > OPERAND_ALIGNMENT {
            problems.push(format!(
                "it needs {needed}-byte alignment of {name}, more than the {OPERAND_ALIGNMENT} bytes tilefish guarantees"
            ));
        }
    }
    if problems.is_empty() {
        let mut rebuilt = fresh;
        match rebuilt.set_config(&config) {
            Ok(()) if rebuilt.to_bytes() != bytes => problems
                .push("its bytes are not those cuBLASLt encodes for its configuration (version, data types or padding differ)".to_owned()),
            Ok(()) => {}
            Err(e) => problems.push(format!("its configuration cannot be set on a fresh algorithm ({e})")),
        }
    }
    if problems.is_empty() { Ok(config) } else { Err(Error::Manifest(format!("{head}: {}", problems.join("; ")))) }
}

/// The compute type an encoded algorithm is for: the little-endian `int32` at [`ALGO_COMPUTE_TYPE_OFFSET`] of its 64 bytes (Python's
/// `compute_type_of`).
fn compute_type_of(bytes: &[u8; 64]) -> u32 {
    let mut word = [0u8; 4];
    word.copy_from_slice(&bytes[ALGO_COMPUTE_TYPE_OFFSET..ALGO_COMPUTE_TYPE_OFFSET + 4]);
    u32::from_le_bytes(word)
}

/// What is wrong with how an algorithm of `form` computes, by its numerical-implementation flags (`CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS`) and
/// the compute type cuBLASLt encodes `CUBLAS_COMPUTE_32F` as in this process ([`compute_type_of`] a fresh algorithm); empty: nothing. The rule of
/// Python's `tilefish._cublaslt.numerics_problems`, word for word: every algorithm accumulates in f32; for f32 operands cuBLASLt must encode
/// `CUBLAS_COMPUTE_32F` as itself (`NVIDIA_TF32_OVERRIDE=1` makes it TF32 and `CUBLAS_EMULATE_SINGLE_PRECISION=1` a bf16x9 emulation, and the
/// encoding shows it: measured with 12.8.4 and 13.1.0), and the flags, when the library reports them, say f32 inputs (`INPUT_32F` alone); an
/// algorithm that reports none (flags 0: id 76, a CUTLASS 3 SIMT sgemm, on sm_103) is held to its compute type alone.
pub(crate) fn numerics_problems(flags: u64, compute_type: u32, form: &GemmForm) -> Vec<String> {
    let mut problems = Vec::new();
    let f32_operands = form.dtype == DType::F32;
    if f32_operands {
        if compute_type != COMPUTE_32F {
            let name = match COMPUTE_TYPE_NAMES.iter().find(|(value, _)| *value == compute_type) {
                Some((_, name)) => format!("{name} ({compute_type})"),
                None => format!("compute type {compute_type}"),
            };
            problems.push(format!(
                "cuBLASLt encodes CUBLAS_COMPUTE_32F as {name} in this process, which does not multiply f32 operands as f32 \
                 (NVIDIA_TF32_OVERRIDE=1 turns on TF32, CUBLAS_EMULATE_SINGLE_PRECISION=1 a bf16x9 emulation): an f32 GEMM is not run here"
            ));
        }
        if flags == 0 {
            return problems;
        }
    }
    if form.scale_mode.is_some() && flags == 0 {
        // CUTLASS 3 Blackwell block-scaled algorithms (e.g. id 70 for MXFP8/NVFP4 on sm_120, cuBLASLt 13.4) report
        // NUMERICAL_IMPL_FLAGS == 0, just like id 76 for f32; hold them to their encoded compute type.
        if compute_type != COMPUTE_32F {
            problems.push("it does not accumulate in f32".to_owned());
        }
        return problems;
    }
    if flags & ACCUMULATOR_TYPE_MASK != ACCUMULATOR_32F {
        problems.push("it does not accumulate in f32".to_owned());
    }
    let inputs = flags & INPUT_TYPE_MASK;
    if f32_operands && inputs != INPUT_32F {
        let names: Vec<&str> = INPUT_NAMES.iter().filter(|(bit, _)| inputs & bit != 0).map(|(_, name)| *name).collect();
        let names = if names.is_empty() { "no input type".to_owned() } else { names.join(" and ") };
        problems.push(format!(
            "its products read the f32 operands as {names}, not as f32 (CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS {flags:#x})"
        ));
    }
    problems
}

/// What is wrong with a split-K count and a reduction scheme for a pinned algorithm of a GEMM of `form` with `epilogue` (`None`: nothing): the
/// rule of Python's `tilefish._cublaslt.reduction_problem`, word for word. No split-K has no reduction scheme and split-K has one; without the
/// entry's opt-in (`allow_bf16_reduction`, `allow_f16_reduction` or `allow_f32_reduction`, named by the operands' type) the scheme keeps the one
/// rounding (f32 partial sums, `COMPUTE_TYPE`) and a GEMM with any epilogue but [`GemmEpilogue::None`] has no split-K at all (with the bias
/// epilogue a split-K was measured to round twice, f32 partial sums included: cuBLASLt 12.8.4 on sm_120; the rule extends to every epilogue of a
/// `cublaslt.matmul`); with it the two that add the partial sums in the output type (`INPLACE`, `OUTPUT_TYPE`) are allowed too. `epilogue` is
/// Python's `bias` (any epilogue but `DEFAULT`) and its `epilogue` (the name a refusal says, in the words of `gemm_bias` for the bias epilogue)
/// in one.
pub(crate) fn reduction_problem(
    splitk_num: i32,
    reduction_scheme: u32,
    allow_reduction: bool,
    epilogue: GemmEpilogue,
    form: &GemmForm,
) -> Option<String> {
    let (out, opt_in) = (form.out.name(), form.opt_in());
    if splitk_num < 1 {
        return Some(format!("split-K count {splitk_num} is below 1"));
    }
    if (splitk_num > 1) != (reduction_scheme != REDUCTION_NONE) {
        return Some(format!(
            "split-K count {splitk_num} does not go with reduction scheme {reduction_scheme} (split-K needs one, no split-K has none)"
        ));
    }
    let in_output_type = [REDUCTION_INPLACE, REDUCTION_OUTPUT_TYPE].contains(&reduction_scheme);
    if in_output_type && !allow_reduction {
        if form.out == crate::tensor::DType::F32 {
            return Some(format!(
                "reduction scheme {reduction_scheme} adds the split-K partial sums in the output (f32), not in a workspace of the compute \
                 type (only no split-K, 0, and f32 partial sums in the workspace, 2, are taken without the opt-in); a declaration may opt in \
                 with {opt_in}=True"
            ));
        }
        return Some(format!(
            "reduction scheme {reduction_scheme} adds the split-K partial sums in {out}, which rounds more than once (only no split-K, 0, and \
             f32 partial sums, 2, keep the one rounding); a declaration may opt in with {opt_in}=True"
        ));
    }
    if !in_output_type && ![REDUCTION_NONE, REDUCTION_COMPUTE_TYPE].contains(&reduction_scheme) {
        return Some(format!("reduction scheme {reduction_scheme} is not one cuBLASLt defines (0, 1, 2 or 4)"));
    }
    if epilogue != GemmEpilogue::None && splitk_num > 1 && !allow_reduction {
        if epilogue != GemmEpilogue::Bias {
            return Some(format!(
                "split-K count {splitk_num} with the {epilogue} epilogue may apply it to a sum already rounded to {out} (as the bias epilogue was \
                 measured to, with f32 partial sums too), which rounds twice; a GEMM with an epilogue has no split-K unless its declaration opts \
                 in with {opt_in}=True"
            ));
        }
        return Some(format!(
            "split-K count {splitk_num} with the bias epilogue may add the bias to a sum already rounded to {out} (measured with f32 partial \
             sums too), which rounds twice; a GEMM with a bias has no split-K unless its declaration opts in with {opt_in}=True"
        ));
    }
    None
}

impl Manifest {
    /// The pinned GEMM for `name` (a stem such as `gemm.M64`, or an operator) with exactly these bucket values, for `arch`, loaded in `ctx`.
    ///
    /// As [`Manifest::kernel`]: bucket semantics are exact, `arch` is the compute capability of the device of `ctx` (a pin belongs to one
    /// architecture), and the GEMM is loaded once per context and shared while any clone of it is alive. It is refused when cuBLASLt is not
    /// on this machine, when its version is not the one that chose the entry's algorithm, when the algorithm is not one cuBLASLt would
    /// have produced (see the module docs), when the library does not approve it for the problem (with the entry's epilogue), when it needs
    /// more workspace than the entry's `workspace_bytes`, or when the entry's canary (a `cublaslt.matmul` that has one) gives another digest
    /// here than the one export recorded.
    pub fn gemm(&self, ctx: &Arc<CudaContext>, name: &str, buckets: &[(&str, u64)], arch: Arch) -> Result<Gemm> {
        let index = self.select_library(name, buckets, &arch.to_string())?;
        let entry = &self.library[index];
        if let Some(partition) = self.sm_partition {
            partition_matches(entry, partition)?;
        }
        let device_arch = Arch::of_context(ctx)?;
        if device_arch != arch {
            return Err(Error::Unsupported(format!(
                "'{}' is asked for {arch}, but the CUDA device {} of the context is {device_arch}",
                entry.stem,
                ctx.ordinal()
            )));
        }
        let key = (index, ctx.cu_ctx() as usize);
        {
            let cache = self.gemms.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(gemm) = cache.get(&key).and_then(CachedGemm::upgrade) {
                return Ok(gemm);
            }
        }
        let plan = Plan::for_library(entry)?;
        let _current = crate::ffi::Current::make(ctx)?;
        let loaded = load(entry, ctx)?;
        let gemm = Gemm { loaded: Arc::new(loaded), plan: Arc::new(plan) };
        let mut cache = self.gemms.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = cache.get(&key).and_then(CachedGemm::upgrade) {
            return Ok(existing);
        }
        cache.insert(key, CachedGemm::of(&gemm));
        Ok(gemm)
    }
}

impl Manifest {
    /// The plan of a library operation without loading it: what [`Manifest::gemm`] checks the operands of a call with (`a`, `b`, `bias`, `c` and
    /// `out`; the workspace is checked on its own), for a machine with no GPU (tests, a dry run in CI).
    pub fn library_plan(&self, name: &str, buckets: &[(&str, u64)], arch: Arch) -> Result<Plan> {
        let index = self.select_library(name, buckets, &arch.to_string())?;
        Plan::for_library(&self.library[index])
    }
}

impl Manifest {
    /// This manifest for a host that runs its GEMMs on a partition of `sms` SMs of the device (a green context): [`Manifest::gemm`] (and a plan
    /// made over it) then refuses an entry whose algorithm was chosen for another count ([`LibraryEntry::sm_count_chosen_for`]: its
    /// `sm_count_target`, or the device's count when it has none). `None` (the default) refuses none for this reason. What a pinned algorithm
    /// computes does not depend on the partition (measured with cuBLASLt 12.8.4: `docs/en/manifest-schema-3.md`, section 9.3); the check is
    /// that the pin was chosen for the SMs the host gives it. The clone shares the modules and GEMMs this manifest loaded.
    pub fn with_sm_partition(&self, sms: Option<u64>) -> Manifest {
        Manifest { sm_partition: sms, ..self.clone() }
    }

    /// The partition [`Manifest::with_sm_partition`] set.
    pub fn sm_partition(&self) -> Option<u64> {
        self.sm_partition
    }
}

/// Refuse an entry whose algorithm was chosen for another SM count than the partition the host runs it on.
pub(crate) fn partition_matches(entry: &LibraryEntry, partition: u64) -> Result<()> {
    let chosen_for = entry.sm_count_chosen_for();
    if chosen_for != partition {
        let what = match entry.sm_count_target {
            Some(t) => format!("{t} SMs (its sm_count_target)"),
            None => format!("the whole device ({} SMs)", entry.sm_count),
        };
        return Err(Error::Manifest(format!(
            "the cuBLASLt algorithm of '{}' ({}) was chosen for {what}, but this host runs it on a partition of {partition} SMs: declare the GEMM \
             with sm_count_target={partition} and export it again, or give the host the partition the pin is for",
            entry.stem, entry.arch
        )));
    }
    Ok(())
}

/// Refuse an entry pinned on a device of another multiprocessor count than this one (`device`), before any other field of the entry is
/// compared (as Python does): an entry is found by its stem and its architecture, and two devices of one architecture may differ in their
/// SM count (a MIG slice and the whole GPU), for which another algorithm is chosen.
fn require_sm_count(entry: &LibraryEntry, device: u64) -> Result<()> {
    sm_count_matches(&entry.stem, &entry.arch, entry.sm_count, device)
}

fn sm_count_matches(stem: &str, arch: &str, pinned: u64, device: u64) -> Result<()> {
    if pinned != device {
        return Err(Error::Manifest(format!(
            "the manifest pinned the cuBLASLt algorithm of '{}' ({}) on a device with {} SMs, but this device has {device}: an algorithm is \
             chosen for the multiprocessors it runs on, so the pin is refused (re-export the manifest on this device)",
            stem, arch, pinned
        )));
    }
    Ok(())
}

pub(crate) fn load_without_canary(entry: &LibraryEntry, ctx: &Arc<CudaContext>) -> Result<LoadedGemm> {
    let partition_domain = crate::ffi::green::partition_cache_domain(ctx)?;
    load_without_canary_in_domain(entry, ctx, partition_domain)
}

pub(crate) fn load_without_canary_in_domain(
    entry: &LibraryEntry,
    ctx: &Arc<CudaContext>,
    partition_domain: PartitionCacheDomain,
) -> Result<LoadedGemm> {
    let who = format!("'{}' ({})", entry.stem, entry.arch);
    let sm_count = ctx
        .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        .map_err(Error::driver("cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)"))?;
    require_sm_count(entry, u64::try_from(sm_count).unwrap_or(0))?;
    if !cublaslt::available() {
        return Err(Error::Unsupported(format!(
            "{who} is a cuBLASLt GEMM, and libcublasLt cannot be loaded on this machine (with LD_LIBRARY_PATH or the like, give the process the \
             cuBLASLt of version {}, the one that chose its algorithm)",
            entry.cublaslt_version
        )));
    }
    let here = cublaslt::version();
    if here != entry.cublaslt_version {
        return Err(Error::Manifest(format!(
            "the manifest pinned the cuBLASLt algorithm of '{}' ({}) with cuBLASLt {}, but this process has cuBLASLt {here}: an algorithm id names \
             other kernels in another version, so the pin is refused (export the manifest again with this cuBLASLt, or run with the version that made it)",
            entry.stem, entry.arch, entry.cublaslt_version
        )));
    }
    let handle = shared_handle(ctx)?;
    let algo = Algo::from_bytes(&entry.algo);
    let form = entry.form();
    let cu_ctx = ctx.cu_ctx() as usize;
    let is_static_problem = !entry.has_bias() && entry.scale_mode.is_none();
    let vet_key = VetKey::from_entry(partition_domain, entry);
    let cached_workspace = VETTED_ALGOS.lock().unwrap_or_else(|p| p.into_inner()).get(&vet_key).copied();
    let (required, created_static_problem) = if let Some(ws) = cached_workspace {
        (ws, None)
    } else {
        vet(&handle.handle, &algo, &who, entry.allows_output_type_reduction(), entry.epilogue, &form)?;
        // the bias pointer the check is given: a 16-byte aligned dummy (what Python's check gives), never read
        let scales = entry.scale_mode.map(|_| ScalePointers { a_scale: 16, b_scale: 16 });
        let problem = Problem::new(
            entry.m,
            entry.n,
            entry.k,
            entry.epilogue,
            entry.has_bias().then_some(16),
            &form,
            entry.sm_count_target,
            scales,
        )?;
        let what = problem_words(entry);
        let checked = cublaslt::check(&handle.handle, &problem, &algo)
            .map_err(|e| Error::Manifest(format!("{who}: the pinned cuBLASLt algorithm is not valid for {what}: {e}")))?;
        VETTED_ALGOS.lock().unwrap_or_else(|p| p.into_inner()).insert(vet_key, checked.workspace);
        (checked.workspace, is_static_problem.then_some(problem))
    };
    if required as u64 > entry.workspace_bytes {
        let what = problem_words(entry);
        return Err(Error::Manifest(format!(
            "{who}: the pinned cuBLASLt algorithm needs {required} bytes of workspace for {what}, more than the {} recorded",
            entry.workspace_bytes
        )));
    }
    let static_problem = if is_static_problem {
        let pkey = StaticProblemKey {
            cublaslt_version: entry.cublaslt_version,
            m: entry.m,
            n: entry.n,
            k: entry.k,
            epilogue: entry.epilogue,
            form,
            sm_count_target: entry.sm_count_target,
        };
        Some(intern_static_problem(pkey, created_static_problem)?)
    } else {
        None
    };
    Ok(LoadedGemm {
        static_problem,
        handle,
        context: Arc::clone(ctx),
        partition_domain,
        device: DeviceInfo {
            ordinal: ctx.ordinal() as i32,
            context: Some(cu_ctx),
            max_grid: [i64::MAX; 3],
        },
        algo,
        required,
        stem: entry.stem.clone(),
        arch: entry.arch.clone(),
        m: entry.m,
        n: entry.n,
        k: entry.k,
        implementation: entry.implementation,
        epilogue: entry.epilogue,
        has_c: entry.has_c(),
        form,
        workspace_bytes: entry.workspace_bytes,
        sm_count: entry.sm_count,
        sm_count_target: entry.sm_count_target,
        cublaslt_version: entry.cublaslt_version,
        contract: entry.contract,
        canary: entry.canary.clone(),
    })
}

fn load(entry: &LibraryEntry, ctx: &Arc<CudaContext>) -> Result<LoadedGemm> {
    let loaded = load_without_canary(entry, ctx)?;
    // the canary, before the pin is used (an entry without one loads as before; isomorphic verified pins are cached)
    if let Some(canary) = &loaded.canary {
        let key = loaded.canary_key(canary);
        if !is_canary_passed(&key) {
            loaded.check_canary()?;
            mark_canaries_passed([key]);
        }
    }
    Ok(loaded)
}

/// The problem of an entry as a message names it: `the matmul m=32 n=1024 k=1024`, with the epilogue and `beta` of a `cublaslt.matmul`
/// (`the matmul m=32 n=1024 k=1024 epilogue=relu beta=1`, Python's `_what`).
fn problem_words(entry: &LibraryEntry) -> String {
    let what = format!("the matmul m={} n={} k={}", entry.m, entry.n, entry.k);
    if entry.implementation != LibraryImpl::Matmul {
        return what;
    }
    format!("{what} epilogue={}{}", entry.epilogue, if entry.has_c() { " beta=1" } else { "" })
}

impl LoadedGemm {
    pub(crate) fn canary(&self) -> Option<&MatmulCanary> {
        self.canary.as_ref()
    }

    pub(crate) fn canary_key(&self, canary: &MatmulCanary) -> GemmCanaryKey {
        GemmCanaryKey {
            domain: self.partition_domain,
            sm_count: self.sm_count,
            cublaslt_version: self.cublaslt_version,
            m: self.m,
            n: self.n,
            k: self.k,
            form: self.form,
            epilogue: self.epilogue,
            has_c: self.has_c,
            sm_count_target: self.sm_count_target,
            algo: self.algo.to_bytes(),
            seed: canary.seed,
            digest: canary.out_digest.clone(),
        }
    }

    pub(crate) fn canary_sizes(&self) -> CanarySizes {
        let size = self.form.dtype.size() as u64;
        let (m, n, k) = (self.m, self.n, self.k);
        CanarySizes {
            op0_bytes: m * k * size,
            op1_bytes: n * k * size,
            op2_bytes: if self.epilogue.has_bias() { n * size } else { 0 },
            op3_bytes: if self.has_c { m * n * size } else { 0 },
            out_bytes: (m * n * self.form.out.size() as u64).div_ceil(4) * 4,
            workspace_bytes: self.required as u64,
        }
    }

    pub(crate) fn verify_canary_digest(&self, got: &str) -> Result<()> {
        let Some(canary) = &self.canary else {
            return Ok(());
        };
        if got != canary.out_digest {
            let config = self.algo.config().ok();
            let algo = self.algo.to_bytes();
            let head: String = algo[..8].iter().map(|b| format!("{b:02x}")).collect();
            let algorithm = match config {
                Some(c) => format!("id {} ({head}...)", c.id),
                None => format!("{head}..."),
            };
            return Err(Error::Manifest(format!(
                "the canary of the cuBLASLt matmul '{}' ({}, algorithm {algorithm}, epilogue {}) gives out with digest {got} here, and the manifest \
                 recorded {} (seed {}): this process's cuBLASLt (version {} too) or this device runs other kernels for the pin, so it is refused; \
                 export the manifest again with this cuBLASLt build, or run with the build that made it",
                self.stem, self.arch, self.epilogue, canary.out_digest, canary.seed, self.cublaslt_version
            )));
        }
        Ok(())
    }

    /// Enqueue this GEMM's canary into a batch stream context (`slot` in `0..batch.count`).
    #[allow(unsafe_code)]
    pub(crate) fn enqueue_canary_in_batch(
        &self,
        batch: &CanaryBatchContext<'_>,
        slot: usize,
        seed: u64,
        need_zero: bool,
    ) -> Result<()> {
        let need = self.canary_sizes();
        let sums_ptr = batch.slot_sums_ptr(need, slot)?;
        let ptrs = batch.ptrs();
        let stream = batch.stream();
        let kernels = batch.kernels();
        let (m, n, k) = (self.m, self.n, self.k);
        // SAFETY: `batch` guarantees `stream` is of this context (current on this thread) and every scratch buffer
        // addresses at least `need` bytes alive until `run_batch` synchronizes `stream`.
        unsafe {
            kernels.fill(stream, ptrs.op0, m * k, self.form.dtype, seed, 0)?;
            kernels.fill(stream, ptrs.op1, n * k, self.form.dtype, seed, 1)?;
            if self.epilogue.has_bias() {
                kernels.fill(stream, ptrs.op2.expect("bias scratch"), n, self.form.dtype, seed, 2)?;
            }
            if self.has_c {
                kernels.fill(stream, ptrs.op3.expect("c scratch"), m * n, self.form.dtype, seed, 3)?;
            }
            if need_zero {
                crate::canary::memset_zero(stream, ptrs.out, need.out_bytes as usize)?;
                if self.required > 0 {
                    crate::canary::memset_zero(stream, ptrs.workspace.expect("ws scratch"), self.required)?;
                }
            }
        }
        let bias = self.epilogue.has_bias().then(|| ptrs.op2.expect("bias scratch"));
        let c = self.has_c.then(|| ptrs.op3.expect("c scratch"));
        let addresses = cublaslt::Addresses {
            a: ptrs.op0,
            b: ptrs.op1,
            c,
            out: ptrs.out,
            workspace: if self.required == 0 { 0 } else { ptrs.workspace.expect("ws scratch") },
        };
        self.context.bind_to_thread().map_err(Error::driver("cuCtxSetCurrent"))?;
        if let Some(problem) = &self.static_problem {
            // SAFETY: as above; `static_problem` holds no dynamic per-call pointers.
            unsafe {
                cublaslt::matmul(&self.handle.handle, problem, &self.algo, &addresses, self.required, stream.cu_stream())
            }?;
        } else {
            let problem = Problem::new(m, n, k, self.epilogue, bias, &self.form, self.sm_count_target, None)?;
            // SAFETY: as above; `problem` lives through the synchronous enqueue of `cublaslt::matmul`.
            unsafe {
                cublaslt::matmul(&self.handle.handle, &problem, &self.algo, &addresses, self.required, stream.cu_stream())
            }?;
        }
        // SAFETY: `ptrs.out` holds `need.out_bytes / 4` zero-padded words and `sums_ptr` holds two zeroed `u64`s.
        unsafe { kernels.digest(stream, ptrs.out, need.out_bytes / 4, sums_ptr) }?;
        Ok(())
    }

    /// Run the canary ([`LoadedGemm::run_canary`]) and refuse another digest than the entry's, in the words of Python's `check_canary`.
    fn check_canary(&self) -> Result<()> {
        let Some(canary) = &self.canary else {
            return Ok(());
        };
        let got = self.run_canary(canary.seed)?;
        self.verify_canary_digest(&got)
    }

    /// The digest of the `out` the pin computes from the canary's operands of `seed` (Python's `tilefish._matmul.canary_digest`): on a stream made
    /// for it (`ctx.new_stream()`: non-blocking, ordered with no other stream, the NULL stream included), the operands made by the fill kernel of
    /// `canary.ptx` (`a` tag 0, `b` tag 1, `bias` tag 2, `c` tag 3, of the entry's type, dense in their layouts), `out` (zero-padded to a whole
    /// word) and a workspace of the algorithm's required bytes zeroed, the GEMM with the entry's descriptor, the digest kernel over the words of
    /// `out`, and the copy of its 16 bytes back, which waits for that stream alone.
    fn run_canary(&self, seed: u64) -> Result<String> {
        let mut digests = crate::canary::run_batch(&self.context, self.canary_sizes(), 1, |batch| {
            self.enqueue_canary_in_batch(batch, 0, seed, false)
        })?;
        Ok(digests.pop().expect("one digest"))
    }
}

impl Gemm {
    /// The stem of the library entry (`gemm.M64`).
    pub fn stem(&self) -> &str {
        &self.loaded.stem
    }

    /// The architecture the algorithm was pinned for.
    pub fn arch(&self) -> &str {
        &self.loaded.arch
    }

    /// The ordinal of the device it is loaded on.
    pub fn device(&self) -> i32 {
        self.loaded.device.ordinal
    }

    /// The context the GEMM was loaded in: a launch is on a stream of this context.
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.loaded.context
    }

    /// What the operands of a call are checked against: the entry's operands `a`, `b`, `bias` (for `gemm_bias` and an epilogue with a bias), `c`
    /// (for `beta` 1) and `out` (the workspace is checked on its own).
    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    /// Which routine runs it (`cublaslt.gemm`, `cublaslt.gemm_bias` or `cublaslt.matmul`).
    pub fn implementation(&self) -> LibraryImpl {
        self.loaded.implementation
    }

    /// What cuBLASLt does to the accumulator, which every check and launch sets on the matmul descriptor ([`GemmEpilogue::None`] for
    /// `cublaslt.gemm`, [`GemmEpilogue::Bias`] for `cublaslt.gemm_bias`, the entry's for a `cublaslt.matmul`).
    pub fn epilogue(&self) -> GemmEpilogue {
        self.loaded.epilogue
    }

    /// `beta` of the GEMM: 1 when a call has `c` (`out = epilogue(acc + c)`), 0 otherwise.
    pub fn beta(&self) -> u8 {
        u8::from(self.loaded.has_c)
    }

    /// Whether a call has `c [m, n]` (a `cublaslt.matmul` with `beta` 1), the tensor before `out`.
    pub fn has_c(&self) -> bool {
        self.loaded.has_c
    }

    /// What the verification of the pin found (a `cublaslt.matmul`'s `contract`; `None` for `gemm` and `gemm_bias`).
    pub fn contract(&self) -> Option<MatmulContract> {
        self.loaded.contract
    }

    /// The canary of the entry, which the load ran (`None`: it has none).
    pub fn canary(&self) -> Option<&MatmulCanary> {
        self.loaded.canary.as_ref()
    }

    /// Run the entry's canary again, as the load did: on a stream of its own (never the NULL stream), refused ([`Error::Manifest`]) when the bytes
    /// differ; nothing when the entry has none.
    pub fn check_canary(&self) -> Result<()> {
        self.loaded.check_canary()
    }

    /// The sizes of the problem in tilefish's row-major terms: `a` is `[m, k]` (`[k, m]` for [`GemmLayout::Tt`] and [`GemmLayout::Nt`]), `b` is
    /// `[n, k]` (`[k, n]` for [`GemmLayout::Nn`] and [`GemmLayout::Nt`]), `out` is `[m, n]`.
    pub fn sizes(&self) -> (u64, u64, u64) {
        (self.loaded.m, self.loaded.n, self.loaded.k)
    }

    /// Whether the operation has a `bias` operand (`cublaslt.gemm_bias`, and a `cublaslt.matmul` whose epilogue has one).
    pub fn has_bias(&self) -> bool {
        self.loaded.epilogue.has_bias()
    }

    /// The type of `a` and `b` (bf16, f16 or f32).
    pub fn dtype(&self) -> crate::tensor::DType {
        self.loaded.form.dtype
    }

    /// The type of the result and of a bias (the operands' type, or f32).
    pub fn out_dtype(&self) -> crate::tensor::DType {
        self.loaded.form.out
    }

    /// How `b` and `a` are stored: `b` `[n, k]` ([`GemmLayout::Tn`], [`GemmLayout::Tt`]) or `[k, n]` ([`GemmLayout::Nn`], [`GemmLayout::Nt`]),
    /// `a` `[m, k]` (TN, NN) or `[k, m]` (TT, NT).
    pub fn layout(&self) -> GemmLayout {
        self.loaded.form.layout
    }

    /// The multiprocessor count of the device the algorithm was pinned on (the device it is loaded on has it: [`Manifest::gemm`] refuses another).
    pub fn sm_count(&self) -> u64 {
        self.loaded.sm_count
    }

    /// The SM count the algorithm was chosen for when it is not the device's (`sm_count_target` of the entry: a partition of the device), which
    /// every launch sets too (`CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET`).
    pub fn sm_count_target(&self) -> Option<u64> {
        self.loaded.sm_count_target
    }

    /// The workspace limit of the entry: the limit the heuristic was asked under, and the size of the workspace Python provides. The size
    /// [`Gemm::alloc_workspace`] allocates.
    pub fn workspace_bytes(&self) -> u64 {
        self.loaded.workspace_bytes
    }

    /// The bytes of workspace the pinned algorithm needs for this problem (`cublasLtMatmulAlgoCheck`'s answer): at most
    /// [`Gemm::workspace_bytes`]. The workspace of a launch has at least this many.
    pub fn workspace_required(&self) -> u64 {
        self.loaded.required as u64
    }

    /// A workspace of [`Gemm::workspace_bytes`] bytes (zeroed), allocated on `stream`: a `CudaSlice<u8>` to make the last tensor of a launch of
    /// (`TensorMut::<U8>::from_cuda`). Allocate it once, outside any graph capture, and keep it as long as launches use it.
    pub fn alloc_workspace(&self, stream: &Arc<CudaStream>) -> Result<CudaSlice<u8>> {
        let bytes = usize::try_from(self.loaded.workspace_bytes)
            .map_err(|_| Error::Launch("the workspace of the entry does not fit the address space".to_owned()))?;
        stream.alloc_zeros::<u8>(bytes).map_err(Error::driver("cuMemAllocAsync"))
    }

    /// Everything a launch checks, with nothing launched. `tensors` are `a`, `b`, `bias` (when the GEMM has one), `c` (when it has one), `out` and
    /// the workspace.
    pub fn check(&self, tensors: &[TensorArg<'_>]) -> Result<()> {
        self.check_call(tensors).map(drop)
    }

    /// Whether this GEMM and `other` share one cuBLASLt handle: every GEMM loaded in one CUDA context does, from any manifest.
    pub fn shares_cublaslt_handle(&self, other: &Gemm) -> bool {
        Arc::ptr_eq(&self.loaded.handle, &other.loaded.handle)
    }

    /// The engine of a launch: what `ffi` calls cuBLASLt with.
    pub(crate) fn engine(&self) -> Engine<'_> {
        let loaded = &*self.loaded;
        Engine {
            handle: &loaded.handle.handle,
            static_problem: loaded.static_problem.as_deref(),
            algo: &loaded.algo,
            required: loaded.required,
            sizes: [loaded.m, loaded.n, loaded.k],
            epilogue: loaded.epilogue,
            form: loaded.form,
            sm_count_target: loaded.sm_count_target,
        }
    }

    /// Check a call (see [`Gemm::launch`]) and return the addresses to run it with.
    pub(crate) fn check_call(&self, tensors: &[TensorArg<'_>]) -> Result<Call> {
        self.checks().check_call(tensors)
    }

    /// What the checks of a call are made of.
    fn checks(&self) -> Checks<'_> {
        let loaded = &*self.loaded;
        Checks {
            stem: &loaded.stem,
            plan: &self.plan,
            device: &loaded.device,
            m: loaded.m,
            n: loaded.n,
            k: loaded.k,
            bias: loaded.epilogue.has_bias(),
            has_c: loaded.has_c,
            layout: loaded.form.layout,
            elem_format: loaded.form.elem,
            scale_mode: loaded.form.scale_mode,
            required: loaded.required,
            workspace_bytes: loaded.workspace_bytes,
        }
    }

    /// Check the call and run the GEMM on `stream`.
    ///
    /// `tensors` are `a` `[m, k]` (`[k, m]` for TT and NT), `b` `[n, k]` (`[k, n]` for NN and NT), `bias` `[n]` (for `gemm_bias` and an epilogue with
    /// a bias), `c` `[m, n]` (for `beta` 1), `out` `[m, n]` (written)
    /// and the workspace (written), in this order: tensors of the entry's dtypes but the workspace, which is bytes, contiguous, 16-byte aligned
    /// (the workspace 256), with the entry's static sizes and bucket exactly. The stream must be a stream of the context the GEMM was loaded in (checked); that context is made current on
    /// this thread, as cudarc does for its own calls. The launch is asynchronous: `stream` orders it with the host's other work.
    ///
    /// The slices are ordered exactly as for [`Kernel::launch`](crate::Kernel::launch): cudarc's launch tracking on `stream`, the slices'
    /// own streams waiting for the end of the GEMM (and a written slice waiting for everything before it), a refusal while a stream is
    /// capturing (`launch_raw` and regions capture a GEMM), and an `Err` that is not a promise that nothing was enqueued.
    pub fn launch(&self, stream: &CudaStream, tensors: &mut [TensorArg<'_>]) -> Result<()> {
        if **stream.context() != *self.loaded.context {
            return Err(Error::Launch(format!(
                "the stream is in another CUDA context than the one '{}' was loaded in: launch it on a stream of that context",
                self.loaded.stem
            )));
        }
        let call = self.check_call(tensors)?;
        crate::ffi::enqueue_gemm(self, stream, &call, tensors)
    }
}

/// What a launch calls cuBLASLt with: the handle, optional pre-built immutable problem descriptors, the checked algorithm, and the workspace it needs.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Engine<'a> {
    pub handle: &'a Handle,
    pub static_problem: Option<&'a Problem>,
    pub algo: &'a Algo,
    pub required: usize,
    pub sizes: [u64; 3],
    pub epilogue: GemmEpilogue,
    pub form: GemmForm,
    pub sm_count_target: Option<u64>,
}

/// What the checks of a call need of a loaded GEMM: the facts of its entry, the device it is loaded on and what the library said the
/// algorithm needs, without the library itself (no handle, no algorithm), so that the checks run without a GPU.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Checks<'a> {
    stem: &'a str,
    plan: &'a Plan,
    device: &'a DeviceInfo,
    m: u64,
    n: u64,
    k: u64,
    bias: bool,
    /// Whether the call has `c` (`beta` 1).
    has_c: bool,
    layout: GemmLayout,
    elem_format: ScalarFormat,
    scale_mode: Option<ScaleMode>,
    /// What the library says the algorithm needs for the problem.
    required: usize,
    workspace_bytes: u64,
}

impl Checks<'_> {
    /// Check a call (see [`Gemm::launch`]) and return the addresses to run it with.
    pub(crate) fn check_call(&self, tensors: &[TensorArg<'_>]) -> Result<Call> {
        let stem = self.stem;
        let operands = self.plan.tensor_names().count();
        if tensors.len() != operands + 1 {
            return Err(Error::Launch(format!(
                "'{stem}' takes {} tensors ({}, workspace), got {}",
                operands + 1,
                self.plan.tensor_names().collect::<Vec<_>>().join(", "),
                tensors.len()
            )));
        }
        let (operand_args, workspace) = tensors.split_at(operands);
        let workspace = &workspace[0];
        // the operands: shapes bound to the entry's dimensions, the exact bucket, dtype, contiguity, alignment, device and context, aliasing
        self.plan.prepare(operand_args, Some(self.device))?;
        // (the entry's shapes agree with m, n, k, and its dimensions are bucketed to them: a defense for the memory the library reads)
        let (m, n) = (self.m as usize, self.n as usize);
        let mut a_shape = self.layout.a_shape(self.m, self.k).map(|d| d as usize).to_vec();
        let mut b_shape = self.layout.b_shape(self.n, self.k).map(|d| d as usize).to_vec();
        let epb = self.elem_format.elems_per_byte();
        if epb > 1 {
            *a_shape.last_mut().unwrap() /= epb;
            *b_shape.last_mut().unwrap() /= epb;
        }
        let wanted: Vec<Vec<usize>> = if let Some(mode) = self.scale_mode {
            let a_scale_shape = mode.scale_shape(self.m, self.k).into_iter().map(|d| d as usize).collect();
            let b_scale_shape = mode.scale_shape(self.n, self.k).into_iter().map(|d| d as usize).collect();
            vec![a_shape.clone(), a_scale_shape, b_shape.clone(), b_scale_shape, vec![m, n]]
        } else {
            let mut w: Vec<Vec<usize>> = vec![a_shape.clone(), b_shape.clone()];
            if self.bias {
                w.push(vec![n]);
            }
            if self.has_c {
                w.push(vec![m, n]);
            }
            w.push(vec![m, n]);
            w
        };
        for (arg, want) in operand_args.iter().zip(&wanted) {
            if arg.shape() != want.as_slice() {
                return Err(Error::precondition(
                    PreconditionKind::Shape,
                    None,
                    format!(
                        "'{stem}': an operand has shape {:?}, but the problem is a [{}, {}] by [{}, {}] GEMM",
                        arg.shape(),
                        a_shape[0],
                        a_shape[1],
                        b_shape[0],
                        b_shape[1]
                    ),
                ));
            }
        }
        check_workspace(
            stem,
            self.device,
            workspace,
            operand_args,
            self.plan,
            self.required as u64,
            self.workspace_bytes,
            &format!("the pinned algorithm of '{stem}'"),
        )?;
        let address = |i: usize| operand_args[i].ptr;
        let ws = if self.required == 0 { 0 } else { workspace.ptr };
        if self.scale_mode.is_some() {
            // a, a__scale, b, b__scale, out
            Ok(Call {
                a: address(0),
                a_scale: Some(address(1)),
                b: address(2),
                b_scale: Some(address(3)),
                bias: None,
                c: None,
                out: address(4),
                workspace: ws,
            })
        } else {
            // a, b, [bias], [c], out
            let (a, b) = (address(0), address(1));
            let bias = self.bias.then(|| address(2));
            let c = self.has_c.then(|| address(2 + usize::from(self.bias)));
            let out = address(operands - 1);
            Ok(Call { a, b, a_scale: None, b_scale: None, bias, c, out, workspace: ws })
        }
    }
}

/// The workspace of a library call (a GEMM's, a convolution's) is a tensor that is written: bytes, at least `required` of them, aligned, in the
/// context of `device`, overlapping no operand. `who` names what needs it in a message (`the pinned algorithm of 'gemm.M32'`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_workspace(
    stem: &str,
    device: &DeviceInfo,
    workspace: &TensorArg<'_>,
    operands: &[TensorArg<'_>],
    plan: &Plan,
    required: u64,
    workspace_bytes: u64,
    who: &str,
) -> Result<()> {
    {
        let name = Some("workspace");
        if workspace.device != device.ordinal {
            return Err(Error::precondition(
                PreconditionKind::Device,
                name,
                format!(
                    "the workspace is on device {}, but '{stem}' is loaded on device {}",
                    workspace.device, device.ordinal
                ),
            ));
        }
        if workspace.context.is_some_and(|c| Some(c) != device.context) {
            return Err(Error::precondition(
                PreconditionKind::Device,
                name,
                format!("the workspace is memory of another CUDA context than the one '{stem}' is loaded in"),
            ));
        }
        if workspace.access == Access::In {
            return Err(Error::precondition(
                PreconditionKind::Access,
                name,
                format!(
                    "the workspace is a read-only tensor, but '{stem}' writes it: give it a tensor that may be written"
                ),
            ));
        }
        if workspace.dtype != DType::U8 {
            return Err(Error::precondition(
                PreconditionKind::Dtype,
                name,
                format!("the workspace has dtype {}, but it is bytes (u8)", workspace.dtype.name()),
            ));
        }
        let contiguous = workspace.strides().is_none_or(|s| s == [1] || workspace.shape() == [1]);
        if workspace.shape().len() != 1 || !contiguous {
            return Err(Error::precondition(
                PreconditionKind::Rank,
                name,
                format!(
                    "the workspace is a contiguous tensor of rank 1 (shape [bytes]), got shape {:?} and strides {:?}",
                    workspace.shape(),
                    workspace.strides()
                ),
            ));
        }
        if (workspace.shape()[0] as u64) < required {
            return Err(Error::precondition(
                PreconditionKind::Shape,
                name,
                format!(
                    "the workspace has {} bytes, but {who} needs {required} (the entry's limit is {workspace_bytes})",
                    workspace.shape()[0]
                ),
            ));
        }
        if !workspace.ptr.is_multiple_of(WORKSPACE_ALIGNMENT) {
            return Err(Error::precondition(
                PreconditionKind::PointerAlignment,
                name,
                format!(
                    "the workspace is at address {:#x}, which is not aligned to {WORKSPACE_ALIGNMENT} bytes",
                    workspace.ptr
                ),
            ));
        }
        let (start, end) = (u128::from(workspace.ptr), u128::from(workspace.ptr) + workspace.shape()[0] as u128);
        for (arg, plan_name) in operands.iter().zip(plan.tensor_names()) {
            let bytes = crate::tensor::reach(arg.shape(), arg.strides()).saturating_mul(arg.dtype.size() as u128);
            let (a_start, a_end) = (u128::from(arg.ptr), u128::from(arg.ptr).saturating_add(bytes));
            if start < a_end && a_start < end {
                return Err(Error::precondition(
                    PreconditionKind::Alias,
                    name,
                    format!(
                        "the workspace is written in place but overlaps argument '{plan_name}': it cannot alias an operand"
                    ),
                ));
            }
        }
        Ok(())
    }
}

/// The version of cuBLASLt this process has (`120804` for 12.8.4), or `None` when it cannot be loaded: what a pinned algorithm is compared with.
pub fn cublaslt_version() -> Option<u64> {
    cublaslt::available().then(cublaslt::version)
}

#[cfg(test)]
mod tests {
    //! The checks of a GEMM call (`Gemm::check_call`), run on the library entries of the `sm_103` fixture with no GPU and no cuBLASLt:
    //! `Checks` is what a loaded `Gemm` checks a call with, made here of the entry, its plan, a made-up device and a made-up answer of the
    //! library for the workspace the algorithm needs. Nothing is dereferenced: the checks only look at the numbers.

    use super::*;
    use crate::manifest::Pin;
    use crate::region::DevicePtr;
    use crate::tensor::{DType, TensorMut, TensorRef, U8};

    /// The context the made-up device has (a GEMM is always loaded in one).
    const CONTEXT: usize = 0xC0_0000;
    /// What `load` makes of the device: its ordinal, its context, and no limit on the grid (a GEMM has none of its own).
    const DEVICE: DeviceInfo = DeviceInfo { ordinal: 0, context: Some(CONTEXT), max_grid: [i64::MAX; 3] };
    /// The workspace the made-up library says the algorithm needs (the entries' limit is 8519680 bytes).
    const REQUIRED: usize = 4096;

    const A: u64 = 0x7000_0000_0000;
    const B: u64 = 0x7000_1000_0000;
    const BIAS: u64 = 0x7000_2000_0000;
    const OUT: u64 = 0x7000_3000_0000;
    const WS: u64 = 0x7000_4000_0000;

    static A_SHAPE: [usize; 2] = [32, 1024];
    static B_SHAPE: [usize; 2] = [1024, 1024];
    static BIAS_SHAPE: [usize; 1] = [1024];
    static OUT_SHAPE: [usize; 2] = [32, 1024];
    static WS_SHAPE: [usize; 1] = [REQUIRED];

    const BIASED: &str = "gemm_1024_1024_bias.M32";
    const PLAIN: &str = "gemm_1024_1024.M32";

    /// A library entry of the fixture and its plan, as `Manifest::gemm` makes them.
    fn library(stem: &str) -> (LibraryEntry, Plan) {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join("sm_103");
        let manifest = Manifest::load(dir, Pin::TrustDirectory).unwrap();
        let entry = manifest.library_entry(stem, "sm_103").unwrap().clone();
        let plan = manifest.library_plan(stem, &[], Arch::sm(103)).unwrap();
        (entry, plan)
    }

    /// What a `Gemm` loaded from `entry` checks a call with, when the library says the algorithm needs `required` bytes of workspace.
    fn checks<'a>(entry: &'a LibraryEntry, plan: &'a Plan, required: usize) -> Checks<'a> {
        Checks {
            stem: &entry.stem,
            plan,
            device: &DEVICE,
            m: entry.m,
            n: entry.n,
            k: entry.k,
            bias: entry.has_bias(),
            has_c: entry.has_c(),
            layout: entry.layout,
            elem_format: entry.elem_format,
            scale_mode: entry.scale_mode,
            required,
            workspace_bytes: entry.workspace_bytes,
        }
    }

    fn region(addr: u64, bytes: u64, device: i32) -> DevicePtr<'static> {
        // SAFETY: the address is never dereferenced: the checks only look at the number.
        #[allow(unsafe_code)]
        unsafe {
            DevicePtr::from_raw(addr, bytes, device)
        }
    }

    /// A bf16 operand at `addr`, over a region that holds exactly it.
    fn operand(addr: u64, shape: &[usize], access: Access) -> TensorArg<'_> {
        let bytes = shape.iter().product::<usize>() as u64 * 2;
        TensorArg::new(region(addr, bytes, 0), shape, DType::Bf16, access).unwrap()
    }

    /// A workspace of `shape` bytes at `addr` (a `TensorMut<U8>`), in the device's context.
    fn workspace(addr: u64, shape: &[usize]) -> TensorArg<'_> {
        let bytes = shape.iter().product::<usize>() as u64;
        let mut arg = TensorMut::<U8>::new(region(addr, bytes, 0), shape).unwrap().into_arg();
        arg.context = Some(CONTEXT);
        arg
    }

    /// The operands of a call of the biased entry, at the made-up addresses, and `ws` last.
    fn call(ws: TensorArg<'_>) -> Vec<TensorArg<'_>> {
        vec![
            operand(A, &A_SHAPE, Access::In),
            operand(B, &B_SHAPE, Access::In),
            operand(BIAS, &BIAS_SHAPE, Access::In),
            operand(OUT, &OUT_SHAPE, Access::Out),
            ws,
        ]
    }

    /// The operands of a call of the entry without a bias, and `ws` last.
    fn plain_call(ws: TensorArg<'_>) -> Vec<TensorArg<'_>> {
        vec![
            operand(A, &A_SHAPE, Access::In),
            operand(B, &B_SHAPE, Access::In),
            operand(OUT, &OUT_SHAPE, Access::Out),
            ws,
        ]
    }

    fn kind(e: &Error) -> PreconditionKind {
        e.precondition_kind().unwrap_or_else(|| panic!("not a precondition error: {e:?}"))
    }

    /// A call that passes every check gives the addresses of its operands and of its workspace (none when the algorithm needs none).
    #[test]
    fn a_call_of_a_pinned_gemm_is_checked_without_a_gpu_and_gives_the_addresses_to_run_it_with() {
        let (entry, plan) = library(BIASED);
        let checked = checks(&entry, &plan, REQUIRED).check_call(&call(workspace(WS, &WS_SHAPE))).unwrap();
        assert_eq!((checked.a, checked.b, checked.bias, checked.out, checked.workspace), (A, B, Some(BIAS), OUT, WS));
        // an algorithm that needs no workspace is given none (a null pointer), whatever workspace the call has
        let checked = checks(&entry, &plan, 0).check_call(&call(workspace(WS, &WS_SHAPE))).unwrap();
        assert_eq!((checked.bias, checked.workspace), (Some(BIAS), 0));
        // without a bias, the third operand is the result
        let (plain, plain_plan) = library(PLAIN);
        let checked = checks(&plain, &plain_plan, REQUIRED).check_call(&plain_call(workspace(WS, &WS_SHAPE))).unwrap();
        assert_eq!((checked.a, checked.b, checked.bias, checked.out, checked.workspace), (A, B, None, OUT, WS));
    }

    /// A call is the entry's operands and then the workspace: one tensor fewer or more is refused, and the message names them.
    #[test]
    fn a_call_has_the_operands_and_then_the_workspace() {
        let (entry, plan) = library(BIASED);
        let checks = checks(&entry, &plan, REQUIRED);
        let mut tensors = call(workspace(WS, &WS_SHAPE));
        tensors.pop();
        let e = checks.check_call(&tensors).unwrap_err();
        assert!(
            matches!(&e, Error::Launch(m) if m == "'gemm_1024_1024_bias.M32' takes 5 tensors (a, b, bias, out, workspace), got 4"),
            "{e}"
        );
        let mut tensors = call(workspace(WS, &WS_SHAPE));
        tensors.push(workspace(WS + 0x1000_0000, &WS_SHAPE));
        assert!(matches!(checks.check_call(&tensors).unwrap_err(), Error::Launch(m) if m.contains("got 6")));
    }

    /// The operands are checked by the entry's plan on the GEMM's device (dtype, access, aliasing, device, alignment), and before the
    /// workspace is.
    #[test]
    fn the_operands_are_checked_by_the_plan_of_the_entry_before_the_workspace() {
        let (entry, plan) = library(BIASED);
        let checks = checks(&entry, &plan, REQUIRED);
        let mut tensors = call(workspace(WS, &WS_SHAPE));
        tensors[0] = TensorArg::new(region(A, 1 << 16, 0), &A_SHAPE, DType::F16, Access::In).unwrap();
        assert_eq!(kind(&checks.check_call(&tensors).unwrap_err()), PreconditionKind::Dtype);
        // the result is written: a read-only one is refused, and one that overlaps `a` is
        let mut tensors = call(workspace(WS, &WS_SHAPE));
        tensors[3] = operand(OUT, &OUT_SHAPE, Access::In);
        assert_eq!(kind(&checks.check_call(&tensors).unwrap_err()), PreconditionKind::Access);
        let mut tensors = call(workspace(WS, &WS_SHAPE));
        tensors[3] = operand(A + 64, &OUT_SHAPE, Access::Out);
        assert_eq!(kind(&checks.check_call(&tensors).unwrap_err()), PreconditionKind::Alias);
        // an operand on another device than the GEMM's, and one that is not 16-byte aligned
        let mut tensors = call(workspace(WS, &WS_SHAPE));
        tensors[1] = TensorArg::new(region(B, 1 << 21, 1), &B_SHAPE, DType::Bf16, Access::In).unwrap();
        assert_eq!(kind(&checks.check_call(&tensors).unwrap_err()), PreconditionKind::Device);
        let mut tensors = call(workspace(WS, &WS_SHAPE));
        tensors[2] = operand(BIAS + 8, &BIAS_SHAPE, Access::In);
        let e = checks.check_call(&tensors).unwrap_err();
        assert_eq!(kind(&e), PreconditionKind::PointerAlignment);
        assert!(e.to_string().contains("argument 'bias'"), "{e}");
        // an operand that is refused is refused before a workspace that is refused too (here, one too small)
        let small = [REQUIRED - 1];
        let mut tensors = call(workspace(WS, &small));
        tensors[2] = operand(BIAS + 8, &BIAS_SHAPE, Access::In);
        assert_eq!(kind(&checks.check_call(&tensors).unwrap_err()), PreconditionKind::PointerAlignment);
    }

    /// The operands must be the shapes of the problem (`a [m, k]`, `b [n, k]`, `bias [n]`, `out [m, n]`), whatever the plan bound: a GEMM
    /// whose facts disagree with its plan is refused before the library reads memory the tensors do not have.
    #[test]
    fn the_operands_must_have_the_shapes_of_the_problem_the_algorithm_was_pinned_for() {
        // (made-up disagreements: the plan of M32 with the m, n or k of another problem)
        let (entry, plan) = library(BIASED);
        let tensors = call(workspace(WS, &WS_SHAPE));
        for (m, n, k, shape, problem) in [
            (64, 1024, 1024, "[32, 1024]", "[64, 1024] by [1024, 1024]"),
            (32, 512, 1024, "[1024, 1024]", "[32, 1024] by [512, 1024]"),
            (32, 1024, 2048, "[32, 1024]", "[32, 2048] by [1024, 2048]"),
        ] {
            let checks = Checks { m, n, k, ..checks(&entry, &plan, REQUIRED) };
            let e = checks.check_call(&tensors).unwrap_err();
            assert_eq!(kind(&e), PreconditionKind::Shape, "{e}");
            assert_eq!(
                e.to_string(),
                format!("'gemm_1024_1024_bias.M32': an operand has shape {shape}, but the problem is a {problem} GEMM")
            );
        }
        // the bias is `[n]` and comes before the result: checks that say there is no bias look for the result where the bias is
        let without_bias = Checks { bias: false, ..checks(&entry, &plan, REQUIRED) };
        let e = without_bias.check_call(&tensors).unwrap_err();
        assert!(e.to_string().contains("an operand has shape [1024], but"), "{e}");
        // and checks that say there is one look for `[n]` where the result of an entry without one is
        let (plain, plain_plan) = library(PLAIN);
        let tensors = plain_call(workspace(WS, &WS_SHAPE));
        let with_bias = Checks { bias: true, ..checks(&plain, &plain_plan, REQUIRED) };
        let e = with_bias.check_call(&tensors).unwrap_err();
        assert!(e.to_string().contains("an operand has shape [32, 1024], but"), "{e}");
        assert!(checks(&plain, &plain_plan, REQUIRED).check_call(&tensors).is_ok());
    }

    /// The call writes its workspace: a read-only one (a `TensorRef`, or `Access::In`) is refused, one that may be written is not.
    #[test]
    fn a_read_only_workspace_is_refused() {
        let (entry, plan) = library(BIASED);
        let checks = checks(&entry, &plan, REQUIRED);
        let read_only = TensorRef::<U8>::new(region(WS, REQUIRED as u64, 0), &WS_SHAPE).unwrap().into_arg();
        let e = checks.check_call(&call(read_only)).unwrap_err();
        assert_eq!(kind(&e), PreconditionKind::Access);
        assert_eq!(
            e.to_string(),
            "the workspace is a read-only tensor, but 'gemm_1024_1024_bias.M32' writes it: give it a tensor that may be written"
        );
        for (access, ok) in [(Access::In, false), (Access::Out, true), (Access::InOut, true)] {
            let ws = TensorArg::new(region(WS, REQUIRED as u64, 0), &WS_SHAPE, DType::U8, access).unwrap();
            assert_eq!(checks.check_call(&call(ws)).is_ok(), ok, "{access:?}");
        }
    }

    /// The workspace is memory of the GEMM's device, and of its context when the memory has one (a region has none).
    #[test]
    fn the_workspace_is_on_the_device_and_in_the_context_of_the_gemm() {
        let (entry, plan) = library(BIASED);
        let checks = checks(&entry, &plan, REQUIRED);
        let ws = TensorMut::<U8>::new(region(WS, REQUIRED as u64, 1), &WS_SHAPE).unwrap().into_arg();
        let e = checks.check_call(&call(ws)).unwrap_err();
        assert_eq!(kind(&e), PreconditionKind::Device);
        assert_eq!(e.to_string(), "the workspace is on device 1, but 'gemm_1024_1024_bias.M32' is loaded on device 0");
        let mut ws = workspace(WS, &WS_SHAPE);
        ws.context = Some(CONTEXT + 1);
        let e = checks.check_call(&call(ws)).unwrap_err();
        assert_eq!(kind(&e), PreconditionKind::Device);
        assert!(e.to_string().contains("another CUDA context"), "{e}");
        let mut ws = workspace(WS, &WS_SHAPE);
        ws.context = None;
        assert!(checks.check_call(&call(ws)).is_ok());
    }

    /// The workspace is bytes (`u8`, not another type of one byte), of rank 1, and contiguous (the stride of a single byte is not
    /// looked at).
    #[test]
    fn the_workspace_is_a_contiguous_vector_of_bytes() {
        let (entry, plan) = library(BIASED);
        let checks = checks(&entry, &plan, REQUIRED);
        for dtype in [DType::F32, DType::E4m3, DType::I32] {
            let ws = TensorArg::new(region(WS, 1 << 20, 0), &WS_SHAPE, dtype, Access::InOut).unwrap();
            let e = checks.check_call(&call(ws)).unwrap_err();
            assert_eq!(kind(&e), PreconditionKind::Dtype, "{dtype:?}");
            assert_eq!(e.to_string(), format!("the workspace has dtype {}, but it is bytes (u8)", dtype.name()));
        }
        for shape in [&[2usize, REQUIRED][..], &[][..]] {
            let ws = TensorArg::new(region(WS, 1 << 20, 0), shape, DType::U8, Access::InOut).unwrap();
            let e = checks.check_call(&call(ws)).unwrap_err();
            assert_eq!(kind(&e), PreconditionKind::Rank, "{shape:?}");
            assert!(e.to_string().contains("contiguous tensor of rank 1"), "{e}");
        }
        let strided = |shape: &'static [usize], strides: &'static [usize]| {
            TensorArg::new_strided(region(WS, 1 << 20, 0), shape, strides, 0, DType::U8, Access::InOut).unwrap()
        };
        let e = checks.check_call(&call(strided(&WS_SHAPE, &[2]))).unwrap_err();
        assert_eq!(kind(&e), PreconditionKind::Rank);
        assert!(e.to_string().contains("got shape [4096] and strides Some([2])"), "{e}");
        assert_eq!(kind(&checks.check_call(&call(strided(&WS_SHAPE, &[0]))).unwrap_err()), PreconditionKind::Rank);
        assert!(checks.check_call(&call(strided(&WS_SHAPE, &[1]))).is_ok());
        let one_byte = Checks { required: 1, ..checks };
        assert!(one_byte.check_call(&call(strided(&[1], &[7]))).is_ok());
        assert_eq!(kind(&one_byte.check_call(&call(strided(&[2], &[7]))).unwrap_err()), PreconditionKind::Rank);
    }

    /// The workspace has at least the bytes the library said the algorithm needs (exactly that many is enough, one fewer is not), and
    /// may have more, even more than the entry's limit.
    #[test]
    fn the_workspace_has_at_least_the_bytes_the_algorithm_needs_and_may_have_more() {
        let (entry, plan) = library(BIASED);
        let checks = checks(&entry, &plan, REQUIRED);
        assert!(checks.check_call(&call(workspace(WS, &[REQUIRED]))).is_ok());
        let e = checks.check_call(&call(workspace(WS, &[REQUIRED - 1]))).unwrap_err();
        assert_eq!(kind(&e), PreconditionKind::Shape);
        assert_eq!(
            e.to_string(),
            "the workspace has 4095 bytes, but the pinned algorithm of 'gemm_1024_1024_bias.M32' needs 4096 (the entry's limit is 8519680)"
        );
        assert!(checks.check_call(&call(workspace(WS, &[8519680 * 2]))).is_ok());
        // an algorithm that needs none takes an empty workspace
        let none = Checks { required: 0, ..checks };
        assert!(none.check_call(&call(workspace(WS, &[0]))).is_ok());
    }

    /// The workspace is 256-byte aligned: 16 bytes, enough for an operand, is not enough for it.
    #[test]
    fn the_workspace_is_256_byte_aligned() {
        let (entry, plan) = library(BIASED);
        let checks = checks(&entry, &plan, REQUIRED);
        for (offset, ok) in
            [(0u64, true), (256, true), (4096, true), (16, false), (128, false), (255, false), (1, false)]
        {
            match (ok, checks.check_call(&call(workspace(WS + offset, &WS_SHAPE)))) {
                (true, Ok(_)) => {}
                (false, Err(e)) => {
                    assert_eq!(kind(&e), PreconditionKind::PointerAlignment, "{offset}");
                    assert_eq!(
                        e.to_string(),
                        format!("the workspace is at address {:#x}, which is not aligned to 256 bytes", WS + offset)
                    );
                }
                (_, other) => panic!("{offset}: {other:?}"),
            }
        }
    }

    /// The workspace overlaps no operand, whether it starts before one, inside one or where one does; one that ends where an operand
    /// starts, or starts where it ends, touches it and is not refused.
    #[test]
    fn the_workspace_overlaps_no_operand_and_may_touch_one() {
        let (entry, plan) = library(BIASED);
        let checks = checks(&entry, &plan, REQUIRED);
        let ws_bytes = REQUIRED as u64;
        let (b_bytes, bias_bytes, out_bytes) = (1024 * 1024 * 2, 1024 * 2, 32 * 1024 * 2);
        for (addr, overlapped, what) in [
            (OUT - 256, Some("out"), "starts before out and runs into it"),
            (OUT + out_bytes - 256, Some("out"), "starts inside out and runs past its end"),
            (OUT, Some("out"), "starts where out does"),
            (BIAS - ws_bytes + 256, Some("bias"), "ends inside bias"),
            (B + b_bytes - 256, Some("b"), "starts in the last bytes of b"),
            (A, Some("a"), "is the first bytes of a"),
            (OUT - ws_bytes, None, "ends where out starts"),
            (OUT + out_bytes, None, "starts where out ends"),
            (BIAS + bias_bytes, None, "starts where bias ends"),
            (BIAS - ws_bytes, None, "ends where bias starts"),
        ] {
            match (overlapped, checks.check_call(&call(workspace(addr, &WS_SHAPE)))) {
                (None, Ok(_)) => {}
                (Some(name), Err(e)) => {
                    assert_eq!(kind(&e), PreconditionKind::Alias, "{what}");
                    assert_eq!(
                        e.to_string(),
                        format!(
                            "the workspace is written in place but overlaps argument '{name}': it cannot alias an operand"
                        ),
                        "{what}"
                    );
                }
                (_, other) => panic!("a workspace that {what}: {other:?}"),
            }
        }
    }

    /// The checks of the workspace are made in their order (device, context, access, dtype, rank, size, alignment, overlap): each
    /// workspace below fails two of them and is refused by the first.
    #[test]
    fn the_checks_of_the_workspace_come_in_their_order() {
        let (entry, plan) = library(BIASED);
        let checks = checks(&entry, &plan, REQUIRED);
        let made = |device: i32, context: Option<usize>, shape: &'static [usize], dtype: DType, access: Access| {
            let mut ws = TensorArg::new(region(WS, 1 << 22, device), shape, dtype, access).unwrap();
            ws.context = context;
            ws
        };
        let other = Some(CONTEXT + 1);
        let small_misaligned = TensorArg::new(region(WS + 16, 16, 0), &[16], DType::U8, Access::Out).unwrap();
        for (ws, want) in [
            (made(1, other, &WS_SHAPE, DType::U8, Access::Out), "is on device 1"),
            (made(0, other, &WS_SHAPE, DType::U8, Access::In), "another CUDA context"),
            (made(0, None, &WS_SHAPE, DType::F32, Access::In), "read-only"),
            (made(0, None, &[2, REQUIRED], DType::F32, Access::Out), "has dtype f32"),
            (made(0, None, &[1, 1], DType::U8, Access::Out), "rank 1"),
            (small_misaligned, "has 16 bytes"),
            (workspace(OUT + 16, &WS_SHAPE), "not aligned to 256 bytes"),
        ] {
            let e = checks.check_call(&call(ws)).unwrap_err();
            assert!(e.to_string().contains(want), "{want}: {e}");
        }
    }

    /// The rule a pinned algorithm's split-K count and reduction scheme are held to: Python's `reduction_problem`, word for word.
    #[test]
    fn split_k_reduces_in_f32_unless_the_entry_opts_in_to_bf16_partial_sums() {
        for allow in [false, true] {
            // no split-K and f32 partial sums: always (without a bias)
            assert_eq!(reduction_problem(1, REDUCTION_NONE, allow, GemmEpilogue::None, &GemmForm::DEFAULT), None);
            assert_eq!(reduction_problem(1, REDUCTION_NONE, allow, GemmEpilogue::Bias, &GemmForm::DEFAULT), None);
            assert_eq!(
                reduction_problem(4, REDUCTION_COMPUTE_TYPE, allow, GemmEpilogue::None, &GemmForm::DEFAULT),
                None
            );
            // split-K without a scheme, a scheme without split-K, a count below 1, a scheme cuBLASLt does not define: never
            assert_eq!(
                reduction_problem(4, REDUCTION_NONE, allow, GemmEpilogue::None, &GemmForm::DEFAULT).unwrap(),
                "split-K count 4 does not go with reduction scheme 0 (split-K needs one, no split-K has none)"
            );
            assert!(
                reduction_problem(1, REDUCTION_COMPUTE_TYPE, allow, GemmEpilogue::None, &GemmForm::DEFAULT)
                    .unwrap()
                    .contains("does not go with")
            );
            assert_eq!(
                reduction_problem(0, REDUCTION_NONE, allow, GemmEpilogue::None, &GemmForm::DEFAULT).unwrap(),
                "split-K count 0 is below 1"
            );
            assert_eq!(
                reduction_problem(2, 8, allow, GemmEpilogue::None, &GemmForm::DEFAULT).unwrap(),
                "reduction scheme 8 is not one cuBLASLt defines (0, 1, 2 or 4)"
            );
        }
        // a GEMM with a bias: no split-K without the opt-in, f32 partial sums included
        assert_eq!(reduction_problem(4, REDUCTION_COMPUTE_TYPE, true, GemmEpilogue::Bias, &GemmForm::DEFAULT), None);
        assert_eq!(
            reduction_problem(4, REDUCTION_COMPUTE_TYPE, false, GemmEpilogue::Bias, &GemmForm::DEFAULT).unwrap(),
            "split-K count 4 with the bias epilogue may add the bias to a sum already rounded to bf16 (measured with f32 partial sums too), \
             which rounds twice; a GEMM with a bias has no split-K unless its declaration opts in with allow_bf16_reduction=True"
        );
        assert!(
            reduction_problem(4, REDUCTION_OUTPUT_TYPE, false, GemmEpilogue::Bias, &GemmForm::DEFAULT)
                .unwrap()
                .contains("adds the split-K partial sums in bf16")
        );
        // bf16 partial sums (in the output, or in a workspace of the output type): only with the opt-in
        for scheme in [REDUCTION_INPLACE, REDUCTION_OUTPUT_TYPE] {
            assert_eq!(reduction_problem(43, scheme, true, GemmEpilogue::None, &GemmForm::DEFAULT), None);
            assert_eq!(reduction_problem(43, scheme, true, GemmEpilogue::Bias, &GemmForm::DEFAULT), None);
            assert_eq!(
                reduction_problem(43, scheme, false, GemmEpilogue::None, &GemmForm::DEFAULT).unwrap(),
                format!(
                    "reduction scheme {scheme} adds the split-K partial sums in bf16, which rounds more than once (only no split-K, 0, and \
                     f32 partial sums, 2, keep the one rounding); a declaration may opt in with allow_bf16_reduction=True"
                )
            );
        }
    }

    /// The rule of a GEMM with a bias holds for every epilogue of a `cublaslt.matmul` but `none` (section 9.5), in the words of Python's
    /// `reduction_problem` with its `epilogue=`: no split-K without the opt-in, f32 partial sums included; `none` (with `beta` 1 too) takes split-K
    /// with f32 partial sums, as `cublaslt.gemm` does.
    #[test]
    fn every_epilogue_but_none_has_no_split_k_unless_the_entry_opts_in() {
        let f16 = GemmForm::plain(DType::F16, DType::F16, GemmLayout::Tn);
        for (epilogue, form, out, opt_in) in [
            (GemmEpilogue::Relu, GemmForm::DEFAULT, "bf16", "allow_bf16_reduction"),
            (GemmEpilogue::ReluBias, f16, "f16", "allow_f16_reduction"),
        ] {
            assert_eq!(
                reduction_problem(3, REDUCTION_COMPUTE_TYPE, false, epilogue, &form).unwrap(),
                format!(
                    "split-K count 3 with the {epilogue} epilogue may apply it to a sum already rounded to {out} (as the bias epilogue was \
                     measured to, with f32 partial sums too), which rounds twice; a GEMM with an epilogue has no split-K unless its declaration \
                     opts in with {opt_in}=True"
                )
            );
            assert_eq!(
                reduction_problem(3, REDUCTION_COMPUTE_TYPE, true, epilogue, &form),
                None,
                "{epilogue}: opted in"
            );
            assert_eq!(reduction_problem(1, REDUCTION_NONE, false, epilogue, &form), None, "{epilogue}: no split-K");
            // the scheme is judged first, as for a bias
            assert!(
                reduction_problem(3, REDUCTION_OUTPUT_TYPE, false, epilogue, &form)
                    .unwrap()
                    .starts_with("reduction scheme 4 adds")
            );
        }
        // the bias epilogue keeps the words of gemm_bias, and none takes f32 partial sums
        assert!(
            reduction_problem(3, REDUCTION_COMPUTE_TYPE, false, GemmEpilogue::Bias, &f16)
                .unwrap()
                .contains("with the bias epilogue may add the bias to a sum already rounded to f16")
        );
        assert_eq!(reduction_problem(4, REDUCTION_COMPUTE_TYPE, false, GemmEpilogue::None, &f16), None);
    }

    /// A manifest of one `cublaslt.matmul` entry of bf16 operands, `[32, 128] x [64, 128]`, with `epilogue` and `beta` (the fields a reader takes,
    /// with a made-up algorithm), read from memory.
    fn matmul_manifest(epilogue: GemmEpilogue, beta: u8) -> Manifest {
        use serde_json::json;
        let (m, n, k) = (32u64, 64u64, 128u64);
        let mut tensors = vec![("a", vec![m, k]), ("b", vec![n, k])];
        if epilogue.has_bias() {
            tensors.push(("bias", vec![n]));
        }
        if beta == 1 {
            tensors.push(("c", vec![m, n]));
        }
        tensors.push(("out", vec![m, n]));
        let last = tensors.len() - 1;
        let params: Vec<_> = tensors
            .iter()
            .enumerate()
            .map(|(i, (name, shape))| {
                json!({"index": i, "name": name, "kind": "pointer", "dtype": "bf16", "access": if i == last { "out" } else { "in" }, "shape": shape})
            })
            .collect();
        let preconditions: Vec<_> = tensors
            .iter()
            .enumerate()
            .map(|(i, (name, _))| json!({"kind": "pointer_alignment", "arg": name, "index": i, "bytes": 16}))
            .collect();
        let dtypes: serde_json::Map<String, serde_json::Value> =
            tensors.iter().map(|(name, _)| ((*name).to_owned(), json!("bf16"))).collect();
        let entry = json!({
            "stem": "mm", "op": "mm", "arch": "sm_103", "impl": "cublaslt.matmul", "abi": {"params": params}, "buckets": {}, "dims": {},
            "preconditions": preconditions, "dtypes": dtypes, "compute_type": "CUBLAS_COMPUTE_32F", "scale_type": "CUDA_R_32F",
            "transa": "T", "transb": "N", "m": m, "n": n, "k": k, "lda": k, "ldb": k, "ldc": n, "ldd": n, "epilogue": epilogue.as_str(),
            "beta": beta, "workspace_bytes": 8519680, "algo": "0123456789abcdef".repeat(8), "cublaslt_version": 120804, "sm_count": 30,
            "declaration_digest": "ab".repeat(32), "contract": "measured-exact",
            "verification": {"formula": epilogue.formula(beta), "accumulator": "f32-form", "operand_sets": 2, "elements": 2 * m * n, "differ": 0,
                             "max_ulp": 0},
            "canary": {"seed": 1, "out_digest": "0123456789abcdef".repeat(2)},
        });
        let doc = json!({"schema": 3, "tilefish": "0.0.12", "kernels": [], "library": [entry]});
        Manifest::from_embedded(doc.to_string().as_bytes(), &[], Pin::TrustDirectory).unwrap()
    }

    /// A call of a `cublaslt.matmul` is `a`, `b`, `bias` (an epilogue with one), `c` (`beta` 1), `out` and the workspace: the addresses are
    /// each tensor's, `c` the one before `out`, for every epilogue and `beta`; one tensor fewer is refused with the names the call takes.
    #[test]
    fn a_call_of_a_matmul_has_its_bias_and_c_before_out() {
        static A2: [usize; 2] = [32, 128];
        static B2: [usize; 2] = [64, 128];
        static BIAS1: [usize; 1] = [64];
        static MN: [usize; 2] = [32, 64];
        const C: u64 = 0x7000_5000_0000;
        for epilogue in GemmEpilogue::ALL {
            for beta in [0u8, 1] {
                let manifest = matmul_manifest(epilogue, beta);
                let entry = manifest.library_entry("mm", "sm_103").unwrap().clone();
                assert_eq!(
                    (entry.epilogue, entry.beta, entry.has_bias(), entry.has_c()),
                    (epilogue, beta, epilogue.has_bias(), beta == 1)
                );
                let plan = manifest.library_plan("mm", &[], Arch::sm(103)).unwrap();
                let checks = checks(&entry, &plan, REQUIRED);
                let mut tensors = vec![operand(A, &A2, Access::In), operand(B, &B2, Access::In)];
                if epilogue.has_bias() {
                    tensors.push(operand(BIAS, &BIAS1, Access::In));
                }
                if beta == 1 {
                    tensors.push(operand(C, &MN, Access::In));
                }
                tensors.push(operand(OUT, &MN, Access::Out));
                tensors.push(workspace(WS, &WS_SHAPE));
                let call = checks.check_call(&tensors).unwrap();
                let want_bias = epilogue.has_bias().then_some(BIAS);
                let want_c = (beta == 1).then_some(C);
                assert_eq!(
                    (call.a, call.b, call.bias, call.c, call.out, call.workspace),
                    (A, B, want_bias, want_c, OUT, WS)
                );
                tensors.remove(tensors.len() - 2);
                let names = plan.tensor_names().collect::<Vec<_>>().join(", ");
                let e = checks.check_call(&tensors).unwrap_err();
                assert_eq!(
                    e.to_string(),
                    format!("'mm' takes {} tensors ({names}, workspace), got {}", tensors.len() + 1, tensors.len())
                );
            }
        }
        // c is [m, n] and written over by nothing: a c that is out is refused (an input aliasing the written result), one of another shape too
        let manifest = matmul_manifest(GemmEpilogue::ReluBias, 1);
        let entry = manifest.library_entry("mm", "sm_103").unwrap().clone();
        let plan = manifest.library_plan("mm", &[], Arch::sm(103)).unwrap();
        let checks = checks(&entry, &plan, REQUIRED);
        let call = |c: TensorArg<'static>| {
            vec![
                operand(A, &A2, Access::In),
                operand(B, &B2, Access::In),
                operand(BIAS, &BIAS1, Access::In),
                c,
                operand(OUT, &MN, Access::Out),
                workspace(WS, &WS_SHAPE),
            ]
        };
        assert_eq!(
            kind(&checks.check_call(&call(operand(OUT, &MN, Access::In))).unwrap_err()),
            PreconditionKind::Alias
        );
        static NM: [usize; 2] = [64, 32];
        assert!(checks.check_call(&call(operand(C, &NM, Access::In))).is_err());
        assert!(checks.check_call(&call(operand(C, &MN, Access::In))).is_ok());
    }

    #[test]
    fn a_pin_of_a_device_with_another_sm_count_is_refused_and_says_to_export_again() {
        assert!(sm_count_matches("gemm.M64", "sm_103", 30, 30).is_ok());
        // a whole B300 (148 SMs) and a 1g MIG slice of it (30 SMs) are one architecture, and another algorithm is chosen for each
        let e = sm_count_matches("gemm.M64", "sm_103", 30, 148).unwrap_err();
        assert!(
            matches!(&e, Error::Manifest(m) if m.contains("on a device with 30 SMs, but this device has 148")),
            "{e}"
        );
        assert!(e.to_string().contains("re-export the manifest on this device"), "{e}");
    }

    /// A host on a partition of P SMs (`Manifest::with_sm_partition`) takes an entry chosen for P SMs: its target, or the device's count.
    #[test]
    fn a_host_on_a_partition_takes_the_pins_chosen_for_it() {
        let (mut entry, _) = library(PLAIN);
        assert_eq!(entry.sm_count, 30);
        assert!(partition_matches(&entry, 30).is_ok(), "no target: chosen for the whole device");
        let e = partition_matches(&entry, 16).unwrap_err();
        assert!(
            e.to_string()
                .contains("was chosen for the whole device (30 SMs), but this host runs it on a partition of 16 SMs"),
            "{e}"
        );
        entry.sm_count_target = Some(16);
        assert!(partition_matches(&entry, 16).is_ok());
        let e = partition_matches(&entry, 30).unwrap_err();
        assert!(
            e.to_string().contains("was chosen for 16 SMs (its sm_count_target)")
                && e.to_string().contains("sm_count_target=30"),
            "{e}"
        );
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join("sm_103");
        let manifest = Manifest::load(dir, Pin::TrustDirectory).unwrap();
        assert_eq!((manifest.sm_partition(), manifest.with_sm_partition(Some(16)).sm_partition()), (None, Some(16)));
    }

    /// The rule in the words of the form, as Python's `reduction_problem` says them for f16 operands and for an f32 result.
    #[test]
    fn the_reduction_rule_speaks_of_the_output_type_and_the_opt_in_of_the_operands() {
        let f16 = GemmForm::plain(DType::F16, DType::F16, GemmLayout::Nn);
        assert_eq!(
            reduction_problem(4, REDUCTION_OUTPUT_TYPE, false, GemmEpilogue::None, &f16).unwrap(),
            "reduction scheme 4 adds the split-K partial sums in f16, which rounds more than once (only no split-K, 0, and f32 partial sums, 2, \
             keep the one rounding); a declaration may opt in with allow_f16_reduction=True"
        );
        let biased = reduction_problem(4, REDUCTION_COMPUTE_TYPE, false, GemmEpilogue::Bias, &f16).unwrap();
        assert!(
            biased.contains("a sum already rounded to f16")
                && biased.ends_with("opts in with allow_f16_reduction=True"),
            "{biased}"
        );
        let f32_out = GemmForm::plain(DType::F16, DType::F32, GemmLayout::Tn);
        assert_eq!(
            reduction_problem(4, REDUCTION_INPLACE, false, GemmEpilogue::None, &f32_out).unwrap(),
            "reduction scheme 1 adds the split-K partial sums in the output (f32), not in a workspace of the compute type (only no split-K, 0, \
             and f32 partial sums in the workspace, 2, are taken without the opt-in); a declaration may opt in with allow_f16_reduction=True"
        );
        for form in [f16, f32_out] {
            assert_eq!(reduction_problem(4, REDUCTION_OUTPUT_TYPE, true, GemmEpilogue::Bias, &form), None);
            assert_eq!(reduction_problem(4, REDUCTION_COMPUTE_TYPE, false, GemmEpilogue::None, &form), None);
        }
        assert_eq!(
            (f16.what(), f32_out.what(), GemmForm::DEFAULT.what()),
            ("f16".to_owned(), "f16 operands and an f32 result".to_owned(), "bf16".to_owned())
        );
    }

    /// The rule of the numerical implementation, as Python's `numerics_problems` says it: an f32 accumulator for every form; for f32 operands
    /// `CUBLAS_COMPUTE_32F` encoded as itself and, where the flags are reported, f32 inputs.
    #[test]
    fn f32_operands_are_multiplied_as_f32_and_tf32_or_an_emulation_is_refused() {
        let f32_tn = GemmForm::plain(DType::F32, DType::F32, GemmLayout::Tn);
        let (fma_f32, hmma_tf32, fma_tf32) = (0x80201u64, 0x40202u64, 0x40201u64);
        assert!(numerics_problems(fma_f32, COMPUTE_32F, &f32_tn).is_empty());
        assert!(
            numerics_problems(0, COMPUTE_32F, &f32_tn).is_empty(),
            "flags 0: the library reports none (id 76 on sm_103)"
        );
        assert_eq!(
            numerics_problems(hmma_tf32, COMPUTE_32F, &f32_tn),
            ["its products read the f32 operands as tf32, not as f32 (CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS 0x40202)"]
        );
        assert_eq!(numerics_problems(fma_tf32, COMPUTE_32F, &f32_tn).len(), 1);
        assert_eq!(
            numerics_problems(0x201, COMPUTE_32F, &f32_tn),
            [
                "its products read the f32 operands as no input type, not as f32 (CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS 0x201)"
            ]
        );
        assert_eq!(
            numerics_problems(0x20202, COMPUTE_32F, &f32_tn),
            ["its products read the f32 operands as bf16, not as f32 (CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS 0x20202)"]
        );
        for (compute, name) in [
            (77, "CUBLAS_COMPUTE_32F_FAST_TF32 (77)"),
            (78, "CUBLAS_COMPUTE_32F_EMULATED_16BFX9 (78)"),
            (99, "compute type 99"),
        ] {
            let got = numerics_problems(0, compute, &f32_tn);
            assert_eq!(
                got,
                [format!(
                    "cuBLASLt encodes CUBLAS_COMPUTE_32F as {name} in this process, which does not multiply f32 operands as f32 \
                     (NVIDIA_TF32_OVERRIDE=1 turns on TF32, CUBLAS_EMULATE_SINGLE_PRECISION=1 a bf16x9 emulation): an f32 GEMM is not run here"
                )]
            );
            assert_eq!(numerics_problems(fma_f32, compute, &f32_tn).len(), 1);
        }
        // the accumulator is asked of every form, and a 16-bit form is asked nothing else (its flags 0 are refused, as in 0.0.5)
        assert_eq!(numerics_problems(0x80101, COMPUTE_32F, &f32_tn), ["it does not accumulate in f32"]);
        assert_eq!(numerics_problems(0, COMPUTE_32F, &GemmForm::DEFAULT), ["it does not accumulate in f32"]);
        assert!(numerics_problems(0x20202, 77, &GemmForm::DEFAULT).is_empty());
        // Blackwell block-scaled algorithms (id 70 for MXFP8/NVFP4 on sm_120, cuBLASLt 13.4) report flags=0: held to COMPUTE_32F
        let mxfp8 = GemmForm {
            dtype: DType::E4m3,
            elem: ScalarFormat::E4M3,
            out: DType::Bf16,
            layout: GemmLayout::Tn,
            scale_mode: Some(ScaleMode::Vec32Ue8m0),
        };
        let nvfp4 = GemmForm {
            dtype: DType::U8,
            elem: ScalarFormat::E2M1,
            out: DType::Bf16,
            layout: GemmLayout::Tn,
            scale_mode: Some(ScaleMode::Vec16Ue4m3),
        };
        assert!(numerics_problems(0, COMPUTE_32F, &mxfp8).is_empty());
        assert!(numerics_problems(0, COMPUTE_32F, &nvfp4).is_empty());
        assert_eq!(numerics_problems(0, 77, &nvfp4), ["it does not accumulate in f32"]);
        // the compute type of the bytes: CUBLAS_COMPUTE_32F as cuBLASLt 12.8.4 and 13.1.0 write it
        let mut bytes = [0u8; 64];
        bytes[52] = 0x44;
        assert_eq!(compute_type_of(&bytes), COMPUTE_32F);
        bytes[52] = 0x4d;
        assert_eq!(compute_type_of(&bytes), 77);
        let (fixture, _) = library(PLAIN);
        assert_eq!(compute_type_of(&fixture.algo), COMPUTE_32F, "a bf16 pin of the sm_103 fixture");
    }

    /// An NN GEMM takes `b` as `[k, n]`: the checks of a call hold the operands to the shapes of the problem in its layout.
    #[test]
    fn the_operands_of_an_nn_gemm_have_the_shapes_of_its_layout() {
        let (entry, plan) = library(PLAIN);
        let tn = checks(&entry, &plan, REQUIRED);
        let nn = Checks { layout: GemmLayout::Nn, n: 2048, ..tn };
        // (the plan of the square TN fixture binds [1024, 1024]: an NN problem of n = 2048 asks for b [1024, 2048] and refuses it)
        let e = nn.check_call(&plain_call(workspace(WS, &WS_SHAPE))).unwrap_err();
        assert_eq!(
            e.to_string(),
            "'gemm_1024_1024.M32': an operand has shape [1024, 1024], but the problem is a [32, 1024] by [1024, 2048] GEMM"
        );
    }

    #[test]
    fn a_call_of_a_scaled_gemm_checks_128x4_scales_and_extracts_scale_pointers() {
        let json = serde_json::json!({
            "stem": "mm_nvfp4.M200",
            "op": "mm_nvfp4",
            "arch": "sm_103",
            "impl": "cublaslt.scaled_gemm",
            "scale_mode": "vec16_ue4m3",
            "abi": {
                "params": [
                    {"index": 0, "name": "a", "kind": "pointer", "dtype": "u8", "access": "in", "shape": ["M", 72]},
                    {"index": 1, "name": "a__scale", "kind": "pointer", "dtype": "e4m3", "access": "in", "shape": ["128*cdiv(M, 128)", 12]},
                    {"index": 2, "name": "b", "kind": "pointer", "dtype": "u8", "access": "in", "shape": [256, 72]},
                    {"index": 3, "name": "b__scale", "kind": "pointer", "dtype": "e4m3", "access": "in", "shape": [256, 12]},
                    {"index": 4, "name": "out", "kind": "pointer", "dtype": "bf16", "access": "out", "shape": ["M", 256]}
                ]
            },
            "buckets": {"M": 200},
            "dims": {"M": {"buckets": [64, 200], "bucket": 200}},
            "preconditions": [
                {"kind": "pointer_alignment", "arg": "a", "index": 0, "bytes": 16},
                {"kind": "static_size", "arg": "a", "index": 0, "axis": 1, "value": 72},
                {"kind": "pointer_alignment", "arg": "a__scale", "index": 1, "bytes": 16},
                {"kind": "static_size", "arg": "a__scale", "index": 1, "axis": 1, "value": 12},
                {"kind": "pointer_alignment", "arg": "b", "index": 2, "bytes": 16},
                {"kind": "static_size", "arg": "b", "index": 2, "axis": 0, "value": 256},
                {"kind": "static_size", "arg": "b", "index": 2, "axis": 1, "value": 72},
                {"kind": "pointer_alignment", "arg": "b__scale", "index": 3, "bytes": 16},
                {"kind": "static_size", "arg": "b__scale", "index": 3, "axis": 0, "value": 256},
                {"kind": "static_size", "arg": "b__scale", "index": 3, "axis": 1, "value": 12},
                {"kind": "pointer_alignment", "arg": "out", "index": 4, "bytes": 16},
                {"kind": "static_size", "arg": "out", "index": 4, "axis": 1, "value": 256},
                {"kind": "bucket", "dim": "M", "value": 200, "buckets": [64, 200]}
            ],
            "dtypes": {"a": "e2m1", "a__scale": "e4m3", "b": "e2m1", "b__scale": "e4m3", "out": "bf16"},
            "compute_type": "CUBLAS_COMPUTE_32F",
            "scale_type": "CUDA_R_32F",
            "transa": "T",
            "transb": "N",
            "m": 200,
            "n": 256,
            "k": 144,
            "lda": 144,
            "ldb": 144,
            "ldc": 256,
            "ldd": 256,
            "epilogue": "none",
            "workspace_bytes": 1048576,
            "algo": "00".repeat(64),
            "cublaslt_version": 120804,
            "sm_count": 148,
            "declaration_digest": "a".repeat(64)
        });
        let raw: crate::library::RawLibrary = serde_json::from_value(json).unwrap();
        let entry = LibraryEntry::from_raw(raw, 0).unwrap();
        assert_eq!(entry.implementation, LibraryImpl::ScaledGemm);
        assert_eq!(entry.scale_mode, Some(ScaleMode::Vec16Ue4m3));
        assert_eq!(entry.elem_format, ScalarFormat::E2M1);
        assert_eq!(entry.dtype, DType::U8);

        let plan = Plan::for_library(&entry).unwrap();
        let chk = checks(&entry, &plan, 4096);
        let a = TensorArg::new(region(0x7000_0000_0000, 200 * 72, 0), &[200, 72], DType::U8, Access::In).unwrap();
        let a_s = TensorArg::new(region(0x7000_0010_0000, 256 * 12, 0), &[256, 12], DType::E4m3, Access::In).unwrap();
        let b = TensorArg::new(region(0x7000_0020_0000, 256 * 72, 0), &[256, 72], DType::U8, Access::In).unwrap();
        let b_s = TensorArg::new(region(0x7000_0030_0000, 256 * 12, 0), &[256, 12], DType::E4m3, Access::In).unwrap();
        let out =
            TensorArg::new(region(0x7000_0040_0000, 200 * 256 * 2, 0), &[200, 256], DType::Bf16, Access::Out).unwrap();
        let ws = TensorArg::new(region(0x7000_0050_0000, 4096, 0), &[4096], DType::U8, Access::Out).unwrap();
        let call = chk.check_call(&[a, a_s, b, b_s, out, ws]).unwrap();
        assert_eq!(call.a, 0x7000_0000_0000);
        assert_eq!(call.a_scale, Some(0x7000_0010_0000));
        assert_eq!(call.b, 0x7000_0020_0000);
        assert_eq!(call.b_scale, Some(0x7000_0030_0000));
        assert_eq!(call.out, 0x7000_0040_0000);
        assert_eq!(call.workspace, 0x7000_0050_0000);
    }

    #[test]
    fn vet_key_collides_across_stems_and_distinguishes_every_semantic_field() {
        let manifest = matmul_manifest(GemmEpilogue::ReluBias, 1);
        let base_entry = manifest.library_entry("mm", "sm_103").unwrap().clone();
        let part0_32 = PartitionCacheDomain::PrimaryVa { device_ordinal: 0, effective_sm_count: 32 };
        let base = VetKey::from_entry(part0_32, &base_entry);

        // Differing stem and workspace_bytes MUST collide (workspace_bytes is checked per entry).
        let mut other_stem = base_entry.clone();
        other_stem.stem = "layer17_proj.M32".to_owned();
        other_stem.workspace_bytes = base_entry.workspace_bytes / 2;
        assert_eq!(VetKey::from_entry(part0_32, &other_stem), base);

        let mut set = HashSet::new();
        assert!(set.insert(base.clone()));
        assert!(!set.insert(VetKey::from_entry(part0_32, &other_stem)));

        // Every semantic field MUST NOT collide.
        let mut variants: Vec<(&str, VetKey)> = vec![
            (
                "effective_sm_count",
                VetKey::from_entry(
                    PartitionCacheDomain::PrimaryVa { device_ordinal: 0, effective_sm_count: 48 },
                    &base_entry,
                ),
            ),
            (
                "device_ordinal",
                VetKey::from_entry(
                    PartitionCacheDomain::PrimaryVa { device_ordinal: 1, effective_sm_count: 32 },
                    &base_entry,
                ),
            ),
            ("isolated_ctx_a", VetKey::from_entry(PartitionCacheDomain::IsolatedContext(CONTEXT), &base_entry)),
            ("isolated_ctx_b", VetKey::from_entry(PartitionCacheDomain::IsolatedContext(CONTEXT + 1), &base_entry)),
        ];
        let mut e = base_entry.clone();
        e.sm_count += 1;
        variants.push(("sm_count", VetKey::from_entry(part0_32, &e)));
        let mut e = base_entry.clone();
        e.cublaslt_version += 1;
        variants.push(("cublaslt_version", VetKey::from_entry(part0_32, &e)));
        let mut e = base_entry.clone();
        e.m += 16;
        variants.push(("m", VetKey::from_entry(part0_32, &e)));
        let mut e = base_entry.clone();
        e.n += 16;
        variants.push(("n", VetKey::from_entry(part0_32, &e)));
        let mut e = base_entry.clone();
        e.k += 16;
        variants.push(("k", VetKey::from_entry(part0_32, &e)));
        let mut e = base_entry.clone();
        e.dtype = DType::F16;
        e.elem_format = DType::F16.format();
        variants.push(("dtype", VetKey::from_entry(part0_32, &e)));
        let mut e = base_entry.clone();
        e.out_dtype = DType::F32;
        variants.push(("out_dtype", VetKey::from_entry(part0_32, &e)));
        let mut e = base_entry.clone();
        e.layout = GemmLayout::Nn;
        variants.push(("layout", VetKey::from_entry(part0_32, &e)));
        let mut e = base_entry.clone();
        e.scale_mode = Some(ScaleMode::Scalar32f);
        variants.push(("scale_mode", VetKey::from_entry(part0_32, &e)));
        let mut e = base_entry.clone();
        e.epilogue = GemmEpilogue::Bias;
        variants.push(("epilogue", VetKey::from_entry(part0_32, &e)));
        let mut e = base_entry.clone();
        e.beta = 0;
        variants.push(("has_c", VetKey::from_entry(part0_32, &e)));
        let mut e = base_entry.clone();
        e.allow_bf16_reduction = true;
        variants.push(("allow_output_reduction", VetKey::from_entry(part0_32, &e)));
        let mut e = base_entry.clone();
        e.sm_count_target = Some(16);
        variants.push(("sm_count_target", VetKey::from_entry(part0_32, &e)));
        let mut e = base_entry.clone();
        e.algo[0] ^= 0xff;
        variants.push(("algo_bytes", VetKey::from_entry(part0_32, &e)));

        for (label, key) in variants {
            assert_ne!(key, base, "VetKey collided when {label} differed");
            assert!(set.insert(key), "VetKey hash/eq collided in HashSet when {label} differed");
        }
    }

    #[test]
    fn gemm_canary_key_collides_across_stems_and_distinguishes_every_semantic_field() {
        let manifest = matmul_manifest(GemmEpilogue::Bias, 1);
        let base_entry = manifest.library_entry("mm", "sm_103").unwrap().clone();
        let base_canary = base_entry.canary.clone().unwrap();
        let part0_32 = PartitionCacheDomain::PrimaryVa { device_ordinal: 0, effective_sm_count: 32 };
        let base = GemmCanaryKey::from_entry(part0_32, &base_entry, &base_canary);

        // Differing stem MUST collide within the same partition domain.
        let mut other_stem = base_entry.clone();
        other_stem.stem = "layer9_ffn.M32".to_owned();
        assert_eq!(GemmCanaryKey::from_entry(part0_32, &other_stem, &base_canary), base);

        let mut set = HashSet::new();
        assert!(set.insert(base.clone()));
        assert!(!set.insert(GemmCanaryKey::from_entry(part0_32, &other_stem, &base_canary)));

        let mut variants: Vec<(&str, GemmCanaryKey)> = vec![
            (
                "effective_sm_count",
                GemmCanaryKey::from_entry(
                    PartitionCacheDomain::PrimaryVa { device_ordinal: 0, effective_sm_count: 48 },
                    &base_entry,
                    &base_canary,
                ),
            ),
            (
                "device_ordinal",
                GemmCanaryKey::from_entry(
                    PartitionCacheDomain::PrimaryVa { device_ordinal: 1, effective_sm_count: 32 },
                    &base_entry,
                    &base_canary,
                ),
            ),
            (
                "isolated_ctx_a",
                GemmCanaryKey::from_entry(PartitionCacheDomain::IsolatedContext(CONTEXT), &base_entry, &base_canary),
            ),
            (
                "isolated_ctx_b",
                GemmCanaryKey::from_entry(
                    PartitionCacheDomain::IsolatedContext(CONTEXT + 1),
                    &base_entry,
                    &base_canary,
                ),
            ),
        ];
        let mut e = base_entry.clone();
        e.sm_count += 1;
        variants.push(("sm_count", GemmCanaryKey::from_entry(part0_32, &e, &base_canary)));
        let mut e = base_entry.clone();
        e.cublaslt_version += 1;
        variants.push(("cublaslt_version", GemmCanaryKey::from_entry(part0_32, &e, &base_canary)));
        let mut e = base_entry.clone();
        e.m += 16;
        variants.push(("m", GemmCanaryKey::from_entry(part0_32, &e, &base_canary)));
        let mut e = base_entry.clone();
        e.n += 16;
        variants.push(("n", GemmCanaryKey::from_entry(part0_32, &e, &base_canary)));
        let mut e = base_entry.clone();
        e.k += 16;
        variants.push(("k", GemmCanaryKey::from_entry(part0_32, &e, &base_canary)));
        let mut e = base_entry.clone();
        e.dtype = DType::F16;
        e.elem_format = DType::F16.format();
        variants.push(("dtype", GemmCanaryKey::from_entry(part0_32, &e, &base_canary)));
        let mut e = base_entry.clone();
        e.out_dtype = DType::F32;
        variants.push(("out_dtype", GemmCanaryKey::from_entry(part0_32, &e, &base_canary)));
        let mut e = base_entry.clone();
        e.layout = GemmLayout::Nt;
        variants.push(("layout", GemmCanaryKey::from_entry(part0_32, &e, &base_canary)));
        let mut e = base_entry.clone();
        e.epilogue = GemmEpilogue::ReluBias;
        variants.push(("epilogue", GemmCanaryKey::from_entry(part0_32, &e, &base_canary)));
        let mut e = base_entry.clone();
        e.beta = 0;
        variants.push(("has_c", GemmCanaryKey::from_entry(part0_32, &e, &base_canary)));
        let mut e = base_entry.clone();
        e.sm_count_target = Some(8);
        variants.push(("sm_count_target", GemmCanaryKey::from_entry(part0_32, &e, &base_canary)));
        let mut e = base_entry.clone();
        e.algo[63] ^= 1;
        variants.push(("algo_bytes", GemmCanaryKey::from_entry(part0_32, &e, &base_canary)));
        let mut c = base_canary.clone();
        c.seed += 1;
        variants.push(("seed", GemmCanaryKey::from_entry(part0_32, &base_entry, &c)));
        let mut c = base_canary.clone();
        c.out_digest = "fedcba9876543210".repeat(2);
        variants.push(("digest", GemmCanaryKey::from_entry(part0_32, &base_entry, &c)));

        for (label, key) in variants {
            assert_ne!(key, base, "GemmCanaryKey collided when {label} differed");
            assert!(set.insert(key), "GemmCanaryKey hash/eq collided in HashSet when {label} differed");
        }
    }
}
