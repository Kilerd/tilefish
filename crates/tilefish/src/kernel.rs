//! Loading a binary into a CUDA context and launching it, through cudarc's safe layer.
//!
//! What Python's `_cuda.py` does through `cuda-python`: load the verified cubin bytes into a context
//! (`CudaContext::load_module(Ptx::from_binary(..))`), get the manifest's symbol (`CudaModule::load_function`), opt in to dynamic
//! shared memory above the default 48 KiB (`CudaFunction::set_attribute`), and launch with `kernelParams` laid out as the ABI says (the
//! arguments in declaration order: a pointer as 64 bits, a scalar as its `i32` or `i64`, a `fixed` argument as its value in its type;
//! then, for a Triton kernel, two null 64-bit scratch pointers, and for a prebuilt binary nothing). The loaded function must take the
//! parameter sizes of that ABI (`cuFuncGetParamInfo`).
//!
//! A kernel belongs to the context it was loaded in, which is passed explicitly ([`Manifest::kernel`] takes an
//! `&Arc<CudaContext>`) and kept alive by the kernel, with the module and the function: nothing relies on which context is current on
//! a thread. A load is checked against the device like Python's: the function's static shared memory (as the driver reports it) plus
//! the manifest's dynamic shared memory must fit the device's opt-in maximum per block. A launch is checked by [`Plan::prepare`],
//! and then against the device's maximum grid.
//!
//! A launch goes on the stream the caller gives (cudarc's `CudaStream`, checked to be of the kernel's context; or, for a handle that
//! nothing owns, `unsafe` [`Kernel::launch_raw`]). A CUDA graph is captured by launching tensors made of regions
//! ([`DevicePtr::from_raw`](crate::DevicePtr::from_raw)) on the capturing stream: the driver copies `kernelParams` at the call. The
//! captured [`Kernel`] handle must also stay alive for as long as the graph may be replayed (the module cache holds only weak
//! references, so dropping the last [`Kernel`] sharing the module unloads it). A launch of tensors made of cudarc slices on a capturing
//! stream is refused.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, Weak};

use cudarc::driver::{CudaFunction, CudaModule};
use cudarc::driver::sys::{CUdevice_attribute, CUfunction_attribute};
use cudarc::nvrtc::Ptx;

pub use cudarc::driver::sys::CUstream;
pub use cudarc::driver::{CudaContext, CudaStream};

use crate::error::{Error, PreconditionKind, Result};
use crate::ffi;
use crate::manifest::{Manifest, Param};
use crate::plan::{DeviceInfo, Plan, Prepared};
use crate::probes::{Instrument, PROBE_ALIGNMENT, ProbeBuffer, ProbeMeta};
use crate::tensor::{TensorArg, TensorMut, U8};

/// Dynamic shared memory above this needs `cuFuncSetAttribute`.
const DEFAULT_SHARED_LIMIT: u32 = 48 * 1024;

/// A compute capability: `Arch::sm(103)` is `sm_103`, the `arch` of a manifest entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Arch(u32);

impl Arch {
    /// `sm_<capability>`, with the capability written as major * 10 + minor (`90`, `100`, `103`, `120`).
    pub const fn sm(capability: u32) -> Self {
        Self(capability)
    }

    /// Parse `"sm_103"`, `"sm103"` or `"103"`.
    pub fn parse(text: &str) -> Result<Self> {
        let digits = text.strip_prefix("sm_").or_else(|| text.strip_prefix("sm")).unwrap_or(text);
        match digits.parse::<u32>() {
            Ok(n) if (70..=999).contains(&n) => Ok(Self(n)),
            _ => Err(Error::Unsupported(format!("arch must look like 'sm_90' or 90, got {text:?}"))),
        }
    }

    /// The compute capability of the device of `ctx` (the one a binary is loaded for).
    pub fn of_context(ctx: &CudaContext) -> Result<Self> {
        let (major, minor) =
            ctx.compute_capability().map_err(Error::driver("cuDeviceGetAttribute(COMPUTE_CAPABILITY)"))?;
        Ok(Self((major * 10 + minor) as u32))
    }

    /// `major * 10 + minor`.
    pub fn capability(self) -> u32 {
        self.0
    }
}

impl fmt::Display for Arch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "sm_{}", self.0)
    }
}

type ModuleCache = HashMap<(usize, String), Weak<CudaModule>>;
type LibraryCache = HashMap<(i32, String), Weak<ffi::library::LoadedLibrary>>;

/// Content-addressed loaded `CUmodule` cache shared across stems and separate `Manifest` loads on an isolated `CUcontext`.
///
/// Keyed by `(cu_ctx, cubin_sha256)`. Entries are held weakly; because each `CudaModule` keeps its `CudaContext`
/// alive, a live entry's `CUcontext` address cannot be reused by another context while its `Weak` upgrades.
static LOADED_MODULES: LazyLock<Mutex<ModuleCache>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// Content-addressed context-independent CUDA 12 `CUlibrary` cache shared across a physical GPU's primary context
/// and all same-device [`crate::GreenContext`] SM partitions (across stems and separate `Manifest` loads).
///
/// Keyed by `(device_ordinal, cubin_sha256)`. Entries are held weakly and unloaded via `cuLibraryUnload` once
/// the last `Kernel` referencing them is dropped.
static LOADED_LIBRARIES: LazyLock<Mutex<LibraryCache>> = LazyLock::new(|| Mutex::new(HashMap::new()));

fn load_module_cached(ctx: &Arc<CudaContext>, sha256: &str, cubin: &[u8]) -> Result<Arc<CudaModule>> {
    let key = (ctx.cu_ctx() as usize, sha256.to_owned());
    {
        let mut modules = LOADED_MODULES.lock().unwrap_or_else(|p| p.into_inner());
        modules.retain(|_, weak| weak.strong_count() > 0);
        if let Some(found) = modules.get(&key).and_then(Weak::upgrade) {
            return Ok(found);
        }
    }
    let loaded = ctx.load_module(Ptx::from_binary(cubin.to_vec())).map_err(Error::driver("cuModuleLoadData"))?;
    let existing = {
        let mut modules = LOADED_MODULES.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(prev) = modules.get(&key).and_then(Weak::upgrade) {
            Some(prev)
        } else {
            modules.insert(key, Arc::downgrade(&loaded));
            None
        }
    };
    match existing {
        Some(prev) => {
            drop(loaded);
            Ok(prev)
        }
        None => Ok(loaded),
    }
}

fn load_library_cached(
    device_ordinal: i32,
    sha256: &str,
    cubin: &[u8],
) -> Result<Arc<ffi::library::LoadedLibrary>> {
    let key = (device_ordinal, sha256.to_owned());
    {
        let mut libs = LOADED_LIBRARIES.lock().unwrap_or_else(|p| p.into_inner());
        libs.retain(|_, weak| weak.strong_count() > 0);
        if let Some(found) = libs.get(&key).and_then(Weak::upgrade) {
            return Ok(found);
        }
    }
    let loaded = ffi::library::LoadedLibrary::load_cubin(cubin)?;
    let existing = {
        let mut libs = LOADED_LIBRARIES.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(prev) = libs.get(&key).and_then(Weak::upgrade) {
            Some(prev)
        } else {
            libs.insert(key, Arc::downgrade(&loaded));
            None
        }
    };
    match existing {
        Some(prev) => {
            drop(loaded);
            Ok(prev)
        }
        None => Ok(loaded),
    }
}

enum KernelFunction {
    Library(ffi::library::LibraryFunction),
    Module { function: CudaFunction, module: Arc<CudaModule> },
}

impl KernelFunction {
    fn cu_function(&self) -> cudarc::driver::sys::CUfunction {
        match self {
            Self::Library(f) => f.cu_function(),
            Self::Module { function, .. } => function.cu_function(),
        }
    }

    fn cuda_function(&self) -> Option<&CudaFunction> {
        match self {
            Self::Library(_) => None,
            Self::Module { function, .. } => Some(function),
        }
    }
}

struct Loaded {
    // the function first: it holds its library or module (and for a module, its context), and is gone before this struct's own handle on it
    function: KernelFunction,
    /// Whether `cuFuncLoad` has already succeeded for this function (avoids redundant driver calls across plans/buckets).
    func_loaded: AtomicBool,
    context: Arc<CudaContext>,
    device: DeviceInfo,
    /// The SMs a persistent kernel's grid is resolved for (the device's, or the partition the manifest says the host runs on); `None` for any
    /// other kernel.
    sm_count: Option<u64>,
    stem: String,
    arch: String,
    op: String,
    /// The probes of an instrumented binary (its entry's `instrument`); `None` for a production one.
    instrument: Option<Arc<Instrument>>,
}

impl fmt::Debug for Loaded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Loaded")
            .field("stem", &self.stem)
            .field("arch", &self.arch)
            .field("device", &self.device.ordinal)
            .finish_non_exhaustive()
    }
}

/// What a manifest remembers of a kernel it loaded: the module is shared by the kernels of the same context while any of
/// them is alive, and unloaded with the last (a context that is gone does not leave a stale module behind).
#[derive(Debug)]
pub(crate) struct Cached {
    loaded: Weak<Loaded>,
    plan: Arc<Plan>,
}

/// A binary of a manifest, loaded in a context and ready to launch. Cheap to clone; it can be shared between threads. It keeps
/// its context, its module and its function alive.
#[derive(Debug, Clone)]
pub struct Kernel {
    loaded: Arc<Loaded>,
    plan: Arc<Plan>,
}

impl Kernel {
    /// The stem of the binary (`rowop.S32`).
    pub fn stem(&self) -> &str {
        &self.loaded.stem
    }

    /// The architecture the binary is for.
    pub fn arch(&self) -> &str {
        &self.loaded.arch
    }

    /// The ordinal of the device it is loaded on.
    pub fn device(&self) -> i32 {
        self.loaded.device.ordinal
    }

    /// The context the kernel was loaded in: a launch is on a stream of this context.
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.loaded.context
    }

    /// The SMs a persistent kernel's grid is resolved for (the device's multiprocessor count, or the partition of
    /// [`Manifest::with_sm_partition`]); `None` for any other kernel.
    pub fn sm_count(&self) -> Option<u64> {
        self.loaded.sm_count
    }

    /// What a call is checked against.
    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    pub(crate) fn cu_function(&self) -> cudarc::driver::sys::CUfunction {
        self.loaded.function.cu_function()
    }

    /// Whether this kernel and `other` share the same underlying loaded cubin (`CUlibrary` across same-device
    /// primary/green contexts, or `CUmodule` in an isolated context).
    pub fn shares_library(&self, other: &Kernel) -> bool {
        match (&self.loaded.function, &other.loaded.function) {
            (KernelFunction::Library(a), KernelFunction::Library(b)) => Arc::ptr_eq(a.library(), b.library()),
            (KernelFunction::Module { module: a, .. }, KernelFunction::Module { module: b, .. }) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// Eagerly load this function's machine code (`cuFuncLoad`) at most once per loaded kernel.
    pub(crate) fn ensure_loaded(&self) -> Result<()> {
        if self.loaded.func_loaded.load(Ordering::Acquire) {
            return Ok(());
        }
        self.loaded.context.bind_to_thread().map_err(Error::driver("cuCtxSetCurrent"))?;
        ffi::plan::load_function(self.loaded.function.cu_function())?;
        self.loaded.func_loaded.store(true, Ordering::Release);
        Ok(())
    }

    /// The operator of the binary.
    pub fn op(&self) -> &str {
        &self.loaded.op
    }

    /// The probes of an **instrumented** binary (`docs/en/instrument.md`: its entry's [`Instrument`]), `None` for a production one.
    pub fn instrument(&self) -> Option<&Instrument> {
        self.loaded.instrument.as_deref()
    }

    /// The bytes of the probe buffer a launch checked as `prepared` needs ([`Kernel::check`]): a slot per warp of every CTA of its CUDA grid
    /// (`docs/en/instrument.md`); `None` for a production binary, which takes none.
    pub fn probe_bytes(&self, prepared: &Prepared) -> Option<u64> {
        self.probe_meta(prepared).and_then(|m| m.bytes())
    }

    pub(crate) fn probe_meta(&self, prepared: &Prepared) -> Option<ProbeMeta> {
        let instrument = self.loaded.instrument.as_ref()?;
        Some(ProbeMeta {
            stem: self.loaded.stem.clone(),
            arch: self.loaded.arch.clone(),
            op: self.loaded.op.clone(),
            grid: prepared.grid,
            block: self.plan.block(),
            instrument: Arc::clone(instrument),
        })
    }

    /// Check a call without launching it: every precondition of the manifest, and the grid against the device's limits.
    ///
    /// `tensors` are in the order of the manifest's ABI (see [`Plan::tensor_names`]); the dimensions and the runtime
    /// scalars all come from their shapes.
    pub fn check(&self, tensors: &[TensorArg<'_>]) -> Result<Prepared> {
        self.check_with(tensors, &[])
    }

    /// Check every precondition, grid limit, and TMA descriptor parameter without calling `cuTensorMapEncodeTiled`.
    /// Used during plan instantiation with synthetic external addresses before real addresses are encoded at launch/capture.
    pub(crate) fn check_without_maps(&self, tensors: &[TensorArg<'_>], given: &[(&str, i64)]) -> Result<Prepared> {
        self.plan.prepare_for(tensors, given, Some(&self.loaded.device), self.loaded.sm_count)
    }

    /// [`Kernel::check`] of a call that gives the values of the binary's fixed arguments per call (`given`, by name: a prebuilt binary's
    /// `const[i32]` or `const[i64]` with no default; [`Plan::given_names`]).
    ///
    /// The `CUtensorMap` of every TMA descriptor parameter is encoded here (`cuTensorMapEncodeTiled`), from the tensor of the call: a launch
    /// passes the maps of its own tensors, and a launch on a capturing stream is captured with them by value.
    pub fn check_with(&self, tensors: &[TensorArg<'_>], given: &[(&str, i64)]) -> Result<Prepared> {
        let mut prepared = self.check_without_maps(tensors, given)?;
        if !prepared.maps.is_empty() {
            ffi::encode_tensor_maps(&mut prepared)?;
        }
        Ok(prepared)
    }

    /// Check the call and launch the kernel on `stream`.
    ///
    /// The stream must be a stream of the context the kernel was loaded in (checked, with cudarc's own comparison of contexts); that
    /// context is made current on this thread, as cudarc does for its own calls. The launch is asynchronous, as any launch is: `stream`
    /// orders it with the host's other work. `tensors` are used by the call (a written slice is borrowed exclusively).
    ///
    /// What is guaranteed for a tensor made of a cudarc slice or view (`from_cuda`), in every context (whether cudarc tracks it or not):
    ///
    /// * the slice's own stream (the one it will be freed on) waits for the end of this kernel, when that is not `stream`: freeing the
    ///   slice, or any later work on its stream, runs after the kernel, however many other launches read the slice on other streams.
    ///   Making the tensor, and throwing it away or having the call refused, change nothing about that;
    /// * when the kernel writes the slice and its own stream is not `stream`, `stream` first waits for everything that was enqueued
    ///   on the slice's own stream, which includes the end of every earlier launch that used the slice from another stream: a writer
    ///   runs after all earlier readers and writers, not only the last one that cudarc recorded;
    /// * plus cudarc's own tracking, on `stream`: the launch is ordered after the slice's earlier writes (and, when it writes, its
    ///   reads), on whatever stream they were, in a context that has made a stream of its own and tracks events.
    ///
    /// A tensor made of a region the host vouched for ([`DevicePtr::from_raw`](crate::DevicePtr::from_raw)) is tracked by nothing:
    /// ordering it against other streams, and keeping it allocated, is the host's. Uses of a slice that are not launches of this
    /// crate are cudarc's or the host's (see the `memory` module docs).
    ///
    /// **An `Err` is not a promise that nothing was launched.** What refuses a call (a precondition, a stream of another context,
    /// a capture) enqueues nothing; a driver error can come after the kernel was enqueued (cudarc records events after it). When a
    /// slice's own stream is not `stream`, the call then still makes every such stream wait for what it can and blocks the host until
    /// `stream` is idle (best effort) before it returns the error, so freeing a slice after an error is still ordered after a kernel
    /// that may have run.
    ///
    /// **A CUDA graph is captured with [`Kernel::launch_raw`] and regions, not slices.** A launch of tensors made of cudarc slices
    /// is refused (an `Error::Launch`, nothing is enqueued) when `stream`, or a stream a slice is freed on, is capturing, in every
    /// context, whether cudarc tracks it or not: a graph holds the slices' addresses with nothing to keep the slices alive, and
    /// replaying it (which is safe) after they are freed would write into memory that something else uses. The regions are made with
    /// `unsafe` [`DevicePtr::from_raw`](crate::DevicePtr::from_raw), whose contract includes that the graph is not replayed after the
    /// memory it captured is gone; the caller must likewise keep the [`Kernel`] handle alive for as long as the captured graph may be
    /// replayed (the module cache holds only weak references, so dropping the last [`Kernel`] sharing the module unloads it). The launch
    /// itself may be this method or [`Kernel::launch_raw`] (regions are not looked at). The
    /// check is made when the call is made: a capture begun on `stream` by another thread while the call runs is not excluded by this
    /// crate. For a raw handle that cudarc does not own, see [`Kernel::launch_raw`].
    pub fn launch(&self, stream: &CudaStream, tensors: &mut [TensorArg<'_>]) -> Result<()> {
        self.launch_with(stream, tensors, &[])
    }

    /// [`Kernel::launch`] of a call that gives the values of the binary's fixed arguments per call (`given`, by name: every one of
    /// [`Plan::given_names`], each fitting the `i32` or `i64` it is passed as). One binary serves every value: they are written at their
    /// slots of `kernelParams`, as a runtime scalar is.
    pub fn launch_with(&self, stream: &CudaStream, tensors: &mut [TensorArg<'_>], given: &[(&str, i64)]) -> Result<()> {
        if **stream.context() != *self.loaded.context {
            return Err(Error::Launch(format!(
                "the stream is in another CUDA context than the one '{}' was loaded in: launch it on a stream of that context",
                self.loaded.stem
            )));
        }
        let prepared = self.check_with(tensors, given)?;
        ffi::enqueue(
            self.loaded.function.cuda_function(),
            self.loaded.function.cu_function(),
            stream,
            &prepared,
            self.plan.block(),
            self.plan.shared(),
            tensors,
        )
    }

    /// [`Kernel::launch`] of an **instrumented** binary (`docs/en/instrument.md`), which records its probes into `probes`: the buffer's address is the
    /// kernel's profile scratch (the second scratch slot of a Triton kernel, null in a production launch), and the buffer is memory the launch writes,
    /// ordered as a written tensor's (its own stream waits for the kernel), so [`ProbeBuffer::collect`] then reads this launch's records.
    ///
    /// Refused for a production binary, and when the buffer is in another context or has fewer bytes than the launch's records need
    /// ([`Kernel::probe_bytes`]: a slot of `16 + 16 * capacity` bytes per warp of every CTA of the CUDA grid). Everything [`Kernel::launch`]
    /// checks is checked first.
    pub fn launch_probed(
        &self,
        stream: &CudaStream,
        tensors: &mut [TensorArg<'_>],
        probes: &mut ProbeBuffer,
    ) -> Result<()> {
        self.launch_probed_with(stream, tensors, &[], probes)
    }

    /// [`Kernel::launch_probed`] of a call that gives the values of the binary's fixed arguments per call (see [`Kernel::launch_with`]).
    pub fn launch_probed_with(
        &self,
        stream: &CudaStream,
        tensors: &mut [TensorArg<'_>],
        given: &[(&str, i64)],
        probes: &mut ProbeBuffer,
    ) -> Result<()> {
        let stem = self.loaded.stem.as_str();
        if self.loaded.instrument.is_none() {
            return Err(Error::Launch(format!(
                "'{stem}' is a production binary, which records no probes: launch it with Kernel::launch (an instrumented export, loaded with \
                 Manifest::load_instrumented, has binaries that record)"
            )));
        }
        for (what, ctx) in [("the stream", stream.context()), ("the probe buffer", probes.stream().context())] {
            if **ctx != *self.loaded.context {
                return Err(Error::Launch(format!(
                    "{what} is in another CUDA context than the one '{stem}' was loaded in: give one of that context"
                )));
            }
        }
        let mut prepared = self.check_with(tensors, given)?;
        let meta = self.probe_meta(&prepared).expect("an instrumented binary");
        let need = meta
            .bytes()
            .ok_or_else(|| Error::Unsupported(format!("'{stem}': the records of this launch do not fit 64 bits")))?;
        if (probes.bytes() as u64) < need {
            return Err(Error::precondition(
                PreconditionKind::Shape,
                Some("probes"),
                format!(
                    "'{stem}': the records of this launch need {need} bytes of probe buffer (a slot of {} bytes per warp of the {} CTAs of its grid), \
                     but the buffer has {}",
                    meta.instrument.slot_bytes(),
                    prepared.grid.iter().map(|g| u64::from(*g)).product::<u64>(),
                    probes.bytes()
                ),
            ));
        }
        let Some(slot) = prepared.count.checked_sub(1).filter(|_| self.plan.scratch_slots() == 2) else {
            return Err(Error::Launch(format!("'{stem}' has no profile scratch slot (it is not a Triton kernel)")));
        };
        {
            // the probe buffer: memory the kernel writes, the last tensor of the launch (its slot, the profile scratch, after every other)
            let shape = [probes.slice.len()];
            let arg = TensorMut::<U8>::from_cuda(&mut probes.slice, &shape)?.into_arg();
            if !arg.addr().is_multiple_of(PROBE_ALIGNMENT) {
                return Err(Error::Launch(format!(
                    "the probe buffer is at {:#x}, not aligned to {PROBE_ALIGNMENT} bytes",
                    arg.addr()
                )));
            }
            prepared.values[slot] = arg.addr();
            prepared.tensor_of[slot] =
                u8::try_from(tensors.len()).map_err(|_| Error::Launch("too many tensors".to_owned()))?;
            let mut all: Vec<TensorArg<'_>> = tensors.iter_mut().map(TensorArg::reborrow).collect();
            all.push(arg);
            ffi::enqueue(
                self.loaded.function.cuda_function(),
                self.loaded.function.cu_function(),
                stream,
                &prepared,
                self.plan.block(),
                self.plan.shared(),
                &mut all,
            )?;
        }
        probes.pending = Some(meta);
        Ok(())
    }
}

impl Manifest {
    /// The binary for `name` (a stem such as `rowop.S32`, or an operator) with exactly these bucket values, for `arch`,
    /// loaded in `ctx`.
    ///
    /// Bucket semantics are exact: the bucket values name the binary (each bucketed dimension once: a dimension named twice is refused
    /// with [`Error::Launch`]), there is no padding and no rounding up. `arch` is
    /// the compute capability of the device of `ctx` (`Arch::of_context(&ctx)?`); a manifest that has no binary for it is refused,
    /// as is an `arch` that is not the device's. The module is loaded once per context and shared by later calls, and the kernel
    /// keeps `ctx` alive.
    pub fn kernel(&self, ctx: &Arc<CudaContext>, name: &str, buckets: &[(&str, u64)], arch: Arch) -> Result<Kernel> {
        let index = self.select(name, buckets, &arch.to_string())?;
        let entry = &self.entries[index];
        let device_arch = Arch::of_context(ctx)?;
        if device_arch != arch {
            return Err(Error::Unsupported(format!(
                "'{}' is asked for {arch}, but the CUDA device {} of the context is {device_arch}",
                entry.stem,
                ctx.ordinal()
            )));
        }
        if entry.launch.launch_pdl && device_arch.capability() < crate::manifest::MIN_PDL_ARCH {
            return Err(Error::Unsupported(format!(
                "'{}' ({}) uses programmatic dependent launch, which requires sm_{} or newer (device {} is {device_arch})",
                entry.stem,
                entry.arch,
                crate::manifest::MIN_PDL_ARCH,
                ctx.ordinal()
            )));
        }
        if entry.launch.launch_pdl && entry.launch.global_scratch_size != 0 {
            return Err(Error::Unsupported(format!(
                "'{}' ({}) combines programmatic dependent launch (launch_pdl=true) with global_scratch_size={}: \
                 PDL overlaps with earlier kernels on the stream and cannot share the host's global scratch or plan workspace",
                entry.stem, entry.arch, entry.launch.global_scratch_size
            )));
        }
        let attribute =
            |a: CUdevice_attribute, call: &'static str| ctx.attribute(a).map(i64::from).map_err(Error::driver(call));
        // a persistent kernel: the SMs its grid is resolved for, the partition the host said it runs on or the device's (a green context reports
        // the device's count to every query); one whose bytes depend on the count runs on the count it was declared for only
        let sm_count = match entry.persistent {
            None => None,
            Some(p) => {
                let sms = match self.sm_partition {
                    Some(sms) => sms,
                    None => u64::try_from(attribute(
                        CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                        "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)",
                    )?)
                    .unwrap_or(0),
                };
                if sms == 0 {
                    return Err(Error::Unsupported(format!(
                        "'{}' ({}) is a persistent kernel, and a partition of 0 SMs runs no program of it",
                        entry.stem, entry.arch
                    )));
                }
                if let Some(declared) = p.sm_count.filter(|d| *d != sms) {
                    return Err(Error::Unsupported(format!(
                        "'{}' ({}) is a persistent kernel whose bytes depend on how many programs run, declared for {declared} SMs, but this \
                         device{} has {sms}: declare it for this SM count (another operator) to run it here",
                        entry.stem,
                        entry.arch,
                        if self.sm_partition.is_some() { " partition" } else { "" }
                    )));
                }
                Some(sms)
            }
        };
        let key = (index, ctx.cu_ctx() as usize, sm_count);
        {
            let cache = self.kernels.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(cached) = cache.get(&key)
                && let Some(loaded) = cached.loaded.upgrade()
            {
                return Ok(Kernel { loaded, plan: Arc::clone(&cached.plan) });
            }
        }
        let plan = Plan::new(entry)?;
        let max_grid = max_grid(attribute)?;
        let shared_optin = attribute(
            CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
            "cuDeviceGetAttribute(MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)",
        )?;
        if entry.symbol.contains('\0') {
            return Err(Error::Unsupported(format!("the symbol {:?} has a NUL byte", entry.symbol)));
        }
        let who = format!("'{}' ({})", entry.stem, entry.arch);
        // (a TMA descriptor is its 128-byte map, then its shape and its strides, a slot each)
        let expected: Vec<usize> =
            entry.params.iter().flat_map(Param::slots).chain(std::iter::repeat_n(8, entry.scratch_slots)).collect();
        let _current = ffi::Current::make(ctx)?;
        let function = match ffi::green::device_cache_domain(ctx) {
            ffi::green::DeviceCacheDomain::PrimaryVa { device_ordinal } => {
                let library = load_library_cached(device_ordinal, &entry.sha256, &entry.cubin)?;
                let cu_kernel = library.get_kernel(&entry.symbol)?;
                // the loaded kernel must take the parameters of the manifest's ABI, with the sizes it says
                let reported: Vec<usize> = ffi::library::LoadedLibrary::kernel_param_info(cu_kernel)?
                    .into_iter()
                    .map(|(_, size)| size)
                    .collect();
                if reported != expected {
                    return Err(Error::Manifest(format!(
                        "{who}: the loaded function '{}' takes parameters of {reported:?} bytes, but the ABI in the manifest says {expected:?}",
                        entry.symbol
                    )));
                }
                let static_shared = i64::from(ffi::library::LoadedLibrary::kernel_attribute(
                    cu_kernel,
                    CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                    ctx.cu_device(),
                )?);
                if static_shared + i64::from(entry.shared) > shared_optin {
                    return Err(Error::Unsupported(format!(
                        "{who} needs {static_shared} bytes of static and {} bytes of dynamic shared memory, more than the {shared_optin} bytes a block may use on this device",
                        entry.shared
                    )));
                }
                if entry.shared > DEFAULT_SHARED_LIMIT {
                    let bytes = i32::try_from(entry.shared)
                        .map_err(|_| Error::Unsupported(format!("{who}: too much shared memory")))?;
                    ffi::library::LoadedLibrary::set_kernel_attribute(
                        cu_kernel,
                        CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        bytes,
                        ctx.cu_device(),
                    )?;
                }
                KernelFunction::Library(library.kernel_function(ctx, cu_kernel)?)
            }
            ffi::green::DeviceCacheDomain::IsolatedContext(_) => {
                let module = load_module_cached(ctx, &entry.sha256, &entry.cubin)?;
                let function = module.load_function(&entry.symbol).map_err(Error::driver("cuModuleGetFunction"))?;
                // the loaded function must take the parameters of the manifest's ABI, with the sizes it says (Python's `_check_params`): a prebuilt
                // binary's ABI is declared by its author, and a function that read more than it was given would read what follows the array
                let reported = ffi::param_sizes(&function)?;
                if reported != expected {
                    return Err(Error::Manifest(format!(
                        "{who}: the loaded function '{}' takes parameters of {reported:?} bytes, but the ABI in the manifest says {expected:?}",
                        entry.symbol
                    )));
                }
                let static_shared = i64::from(
                    function.shared_size_bytes().map_err(Error::driver("cuFuncGetAttribute(SHARED_SIZE_BYTES)"))?,
                );
                if static_shared + i64::from(entry.shared) > shared_optin {
                    return Err(Error::Unsupported(format!(
                        "{who} needs {static_shared} bytes of static and {} bytes of dynamic shared memory, more than the {shared_optin} bytes a block may use on this device",
                        entry.shared
                    )));
                }
                if entry.shared > DEFAULT_SHARED_LIMIT {
                    let bytes = i32::try_from(entry.shared)
                        .map_err(|_| Error::Unsupported(format!("{who}: too much shared memory")))?;
                    set_max_dynamic_shared(ctx, &function, bytes)?;
                }
                KernelFunction::Module { function, module }
            }
        };
        let kernel = Kernel {
            loaded: Arc::new(Loaded {
                function,
                func_loaded: AtomicBool::new(false),
                context: Arc::clone(ctx),
                device: DeviceInfo { ordinal: ctx.ordinal() as i32, context: Some(ctx.cu_ctx() as usize), max_grid },
                sm_count,
                stem: entry.stem.clone(),
                arch: entry.arch.clone(),
                op: entry.op.clone(),
                instrument: entry.instrument.clone().map(Arc::new),
            }),
            plan: Arc::new(plan),
        };
        let mut cache = self.kernels.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(cached) = cache.get(&key)
            && let Some(loaded) = cached.loaded.upgrade()
        {
            return Ok(Kernel { loaded, plan: Arc::clone(&cached.plan) });
        }
        cache.insert(key, Cached { loaded: Arc::downgrade(&kernel.loaded), plan: Arc::clone(&kernel.plan) });
        Ok(kernel)
    }

    /// The plan of a binary without loading it: what [`Manifest::kernel`] checks calls with, for a machine with no GPU
    /// (tests, a dry run in CI).
    pub fn plan(&self, name: &str, buckets: &[(&str, u64)], arch: Arch) -> Result<Plan> {
        let index = self.select(name, buckets, &arch.to_string())?;
        Plan::new(&self.entries[index])
    }
}

/// The largest grid the device takes along x, y and z (what a launch's grid is checked against: `DeviceInfo::max_grid`), from the
/// device's attributes; `attribute` asks the driver for one.
fn max_grid(attribute: impl Fn(CUdevice_attribute, &'static str) -> Result<i64>) -> Result<[i64; 3]> {
    Ok([
        attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, "cuDeviceGetAttribute(MAX_GRID_DIM_X)")?,
        attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, "cuDeviceGetAttribute(MAX_GRID_DIM_Y)")?,
        attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z, "cuDeviceGetAttribute(MAX_GRID_DIM_Z)")?,
    ])
}

/// Allow `bytes` of dynamic shared memory (needed above the default 48 KiB) for `function`, which is in `ctx`.
fn set_max_dynamic_shared(ctx: &CudaContext, function: &CudaFunction, bytes: i32) -> Result<()> {
    let call = "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)";
    // cudarc's `set_attribute` does not bind the context, as its `get_attribute` does
    ctx.bind_to_thread().map_err(Error::driver(call))?;
    function
        .set_attribute(CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes)
        .map_err(Error::driver(call))
}

#[cfg(test)]
mod tests {
    //! What a launch of a loaded kernel is checked against, without a GPU: the device's grid limits as `Manifest::kernel` reads them
    //! (`max_grid`, over made-up attributes), and the checks of `Kernel::check` (the plan's, with that device) refusing a grid beyond them.

    use super::*;
    use crate::manifest::{Access, Pin};
    use crate::region::DevicePtr;
    use crate::tensor::DType;

    /// The device a kernel would be loaded on, whose attributes say it takes `limits` blocks along x, y and z.
    fn device(limits: [i64; 3]) -> DeviceInfo {
        let attribute = |a: CUdevice_attribute, _call: &'static str| match a {
            CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X => Ok(limits[0]),
            CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y => Ok(limits[1]),
            CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z => Ok(limits[2]),
            other => panic!("the grid limits do not need {other:?}"),
        };
        DeviceInfo { ordinal: 0, context: Some(0xC0_0000), max_grid: max_grid(attribute).unwrap() }
    }

    /// The plan of `stem` in the `sm_103` fixture, with its grid replaced by `grid` when one is given.
    fn plan(stem: &str, grid: Option<&str>) -> Plan {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join("sm_103");
        let manifest = Manifest::load(dir, Pin::TrustDirectory).unwrap();
        let mut entry = manifest.entry(stem, "sm_103").unwrap().clone();
        if let Some(grid) = grid {
            entry.grid = grid.to_owned();
        }
        Plan::new(&entry).unwrap()
    }

    fn tensor(addr: u64, shape: &[usize], dtype: DType, access: Access) -> TensorArg<'_> {
        let bytes = shape.iter().product::<usize>() as u64 * dtype.size() as u64;
        // SAFETY: the address is never dereferenced: the checks only look at the number.
        #[allow(unsafe_code)]
        let region = unsafe { DevicePtr::from_raw(addr, bytes, 0) };
        TensorArg::new(region, shape, dtype, access).unwrap()
    }

    /// The limits are the x, y and z attributes, in that order, and an attribute the driver does not give is the error of its call.
    #[test]
    fn the_grid_limits_of_a_device_are_its_x_y_and_z_attributes_in_that_order() {
        assert_eq!(device([11, 22, 33]).max_grid, [11, 22, 33]);
        let failing = |a: CUdevice_attribute, call: &'static str| match a {
            CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y => Err(Error::Unsupported(call.to_owned())),
            _ => Ok(1),
        };
        let e = max_grid(failing).unwrap_err();
        assert_eq!(e.to_string(), "cuDeviceGetAttribute(MAX_GRID_DIM_Y)");
    }

    /// `Kernel::check` refuses a grid that is more blocks than the device takes along an axis, and takes one that is exactly as many.
    #[test]
    fn a_grid_beyond_the_limits_the_device_reports_is_refused_along_each_axis() {
        let x = |rows: usize| [rows, 1000];
        let softmax = |plan: &Plan, rows: usize, limits: [i64; 3]| {
            let shape = x(rows);
            let tensors = [
                tensor(0x7000_0000_0000, &shape, DType::F32, Access::In),
                tensor(0x7100_0000_0000, &shape, DType::F32, Access::Out),
            ];
            plan.prepare(&tensors, Some(&device(limits))).map(|p| p.grid)
        };
        // softmax's grid is (M,): M rows are M blocks along x
        let plan_x = plan("softmax", None);
        assert_eq!(softmax(&plan_x, 1000, [1000, 1, 1]).unwrap(), [1000, 1, 1]);
        let e = softmax(&plan_x, 1001, [1000, 1, 1]).unwrap_err();
        assert!(
            matches!(&e, Error::Unsupported(m) if m == "'softmax': the grid (M,) is 1001 blocks along x here, but this device takes 1 to 1000 there"),
            "{e}"
        );
        // and with a grid along y and z: (M, 7, 5)
        let plan_xyz = plan("softmax", Some("(M, 7, 5)"));
        assert_eq!(softmax(&plan_xyz, 3, [3, 7, 5]).unwrap(), [3, 7, 5]);
        for (limits, along) in
            [([2, 7, 5], "3 blocks along x"), ([3, 6, 5], "7 blocks along y"), ([3, 7, 4], "5 blocks along z")]
        {
            let e = softmax(&plan_xyz, 3, limits).unwrap_err();
            assert!(matches!(&e, Error::Unsupported(m) if m.contains(along)), "{limits:?}: {e}");
        }
    }
}
