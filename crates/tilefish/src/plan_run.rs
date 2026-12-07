//! Running a launch plan: one arena, the steps in order, the device scalars, and a CUDA graph capture that cannot outlive what it captured.
//!
//! [`LaunchPlan::instantiate`] makes a [`PlanRun`]: every kernel and GEMM of the chosen bucket combinations loaded once (and each function
//! loaded eagerly, `cuFuncLoad`), the address-independent preconditions of every step checked (the binding of the dimensions, the exact
//! bucket of every entry, the grids against the device, the workspace a pinned algorithm needs), and the **arena** allocated once: a
//! `CudaSlice<u8>` of `arena_bytes` bytes on the stream the plan is instantiated with, which holds the intermediates, the slots of the device
//! scalars and the cuBLASLt workspace at the offsets of the plan. Nothing is allocated after that.
//!
//! [`PlanRun::launch`] takes the externals by name (tensors of cudarc slices, `TensorRef` for what the plan reads and `TensorMut` for what it
//! writes) and a value for every device scalar, binds the dimensions from the externals' shapes and selects the bucket (exactly one of the
//! plan's), checks every step of it with the real addresses (**before the first launch: a refusal launches nothing and writes nothing**),
//! writes the device scalars into their slots on the stream (asynchronous copies from pinned host memory the instantiation allocated, which
//! never wait for the device: a copy from pageable memory may, as CUDA documents it), and launches the steps in order.
//! The externals are ordered against other
//! streams as a single launch's tensors are ([`Kernel::launch`]): cudarc's tracking on the launch stream, each slice's own stream waiting for
//! the end of the plan, a written slice's own stream waited for first; and the arena by its order event (below): two launches of one
//! instantiation on two streams run one after the other.
//!
//! [`PlanRun::capture`] makes a [`CapturedPlan`]: the same checks, then the steps captured in a CUDA graph on the stream. The graph holds
//! addresses: the arena's (the `CapturedPlan` holds the instantiation, so the arena outlives the graph) and the externals' (the `CapturedPlan`
//! **borrows** the externals for its lifetime `'ext`, so no slice the graph captured can be freed while the graph can be replayed: that is a
//! compile error). [`CapturedPlan::replay`] is safe, and ordered as a launch is. The externals keep their addresses; their contents may change
//! between replays: an external given as a `TensorMut` is written through [`CapturedPlan::external_mut`], and a device scalar is set with
//! [`CapturedPlan::set_devscalar`] (its slot is written on the stream right before the next replay, so a launch or another graph of the same
//! instantiation in between does not change what this graph reads).
//!
//! **The order of the runs of one instantiation** (`docs/en/plan-schema-1.md`, section 9, step 1: two executions that use one arena must not
//! overlap on the device). The arena has an *order event*, as Python's arena has: every launch and every replay of an instantiation, whatever
//! its stream and its thread, takes the arena's lock, makes its stream wait for the event's most recent record before it writes anything, and
//! records the event on its stream after its last launch (also when a launch fails after others were enqueued). The wait is skipped when that
//! most recent record was made on the same stream (stream order already puts the run after it): runs that stay on one stream cost one
//! `cuEventRecord` each, and a run on another stream one `cuStreamWaitEvent` more. Since every run records after it waited (or after the record
//! before it, on its own stream), the event's most recent record stands for every run before it, whatever their streams. So the runs of one
//! instantiation (launches, and replays of its graphs of one bucket or several) run on the device one after the other, in the order they are
//! issued. The event is recorded once when the arena is allocated, on the stream it was allocated (and zeroed) on. Nothing is enqueued on any
//! other stream than the run's own and the streams its externals are freed on. Python captures its event's wait and record as event nodes,
//! because a torch graph is replayed by whoever holds it; the graph of a [`CapturedPlan`] is replayed only by [`CapturedPlan::replay`], which
//! orders the replay as a launch, so it has no event node, and a launch or a replay is refused while its stream captures a graph. A capture
//! ([`PlanRun::capture`]) begins under the arena's lock, so a launch of the arena on the stream being captured is refused rather than captured;
//! the rest of the capture does not hold the lock (no execution enqueues anything on the captured stream), so launches, replays and captures on
//! other streams go on meanwhile. Dropping the last handle of an instantiation waits on the host for the event's most recent record, so nothing
//! of the plan runs when its arena is freed and its modules unloaded.
//!
//! **An arena shared by several plans** ([`SharedArena`], `docs/en/plan-schema-1.md` section 15.1). Plans that a host runs one at a time (the plans
//! of a set: [`PlanSet::instantiate`](crate::PlanSet::instantiate)) can be instantiated on one arena of the largest one's bytes
//! ([`LaunchPlan::instantiate_in`]), each with its buffers at its own offsets from the first byte. Their instantiations hold the one arena, with
//! its one lock and its one order event, so everything above is said of all of them together: a launch, a replay or a `launch_step` of any
//! plan of the arena is ordered with those of every other, and they never overlap on the device. Nothing in the plans' own regions outlives a
//! launch; a **carried buffer** (`docs/en/plan-schema-1.md` section 15.2) lives in a region of the arena after them ([`CarriedLayout`]), and the arena
//! notes, in the order of the executions, what each holds: a launch or a replay that reads one it does not hold in the right shape is refused.
//! Every arena is its own: executions that must run concurrently take an instantiation (or a [`SharedArena`]) each.
//!
//! What is not this module's: the ordering of a use of an external that is not a launch of this crate (cudarc's tracking, or the host's), as
//! everywhere in the crate.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use cudarc::driver::sys::{CUevent_flags, CUgraphInstantiate_flags, CUstreamCaptureMode, CUstreamCaptureStatus};
use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, CudaView, CudaViewMut};

use crate::conv::{Conv, ConvCall};
use crate::error::{Error, PreconditionKind, Result};
use crate::expr::{Expr, MAX_DIMS, Pattern, Solved, Symbols, Unsolvable};
use crate::ffi;
use crate::gemm::{Call, Gemm};
use crate::kernel::{Arch, Kernel};
use crate::launch_plan::{BufferRole, LaunchPlan, PlanBuffer, StepKind, describe_values};
use crate::manifest::{Access, ParamKind, ShapeDim};
use crate::memory::sealed;
use crate::par;
use crate::plan::Prepared;
use crate::probes::{ProbeLaunch, ProbeMeta};
use crate::tensor::{Backing, DType, ReadTensorArg, TensorArg};
use crate::zero::{ZERO_KERNEL_MAX_BYTES, ZeroKernels};

/// The value of a device scalar (a buffer of role `devscalar`), which a launch writes into its slot of the arena.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DevScalar {
    /// An integer, for a device scalar of an integer dtype (`i32`, `i64`, `u8`): it must fit the dtype.
    Int(i64),
    /// A float, for a device scalar of dtype `f32`.
    F32(f32),
    /// The bits of one element of any dtype, in the low bytes (`bf16` 1.0 is `Bits(0x3f80)`): the bits above the element's size must be 0.
    Bits(u64),
}

impl From<i32> for DevScalar {
    fn from(v: i32) -> Self {
        Self::Int(i64::from(v))
    }
}

impl From<i64> for DevScalar {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}

impl From<u8> for DevScalar {
    fn from(v: u8) -> Self {
        Self::Int(i64::from(v))
    }
}

impl From<f32> for DevScalar {
    fn from(v: f32) -> Self {
        Self::F32(v)
    }
}

impl DevScalar {
    /// The little-endian bytes of the value as one element of `dtype`.
    fn encode(self, dtype: DType, name: &str) -> Result<Vec<u8>> {
        let refused = |why: String| {
            Error::precondition(PreconditionKind::Shape, Some(name), format!("the device scalar '{name}' {why}"))
        };
        let range = match dtype {
            DType::I32 => Some((i64::from(i32::MIN), i64::from(i32::MAX))),
            DType::I64 => Some((i64::MIN, i64::MAX)),
            DType::U8 => Some((0, 255)),
            _ => None,
        };
        match (self, range) {
            (Self::Int(v), Some((lo, hi))) => {
                if !(lo..=hi).contains(&v) {
                    return Err(refused(format!(
                        "is {v}, which is not an integer that fits {} ({lo} to {hi})",
                        dtype.name()
                    )));
                }
                Ok(v.to_le_bytes()[..dtype.size()].to_vec())
            }
            (Self::F32(v), _) if dtype == DType::F32 => Ok(v.to_le_bytes().to_vec()),
            (Self::Bits(bits), _) => {
                let size = dtype.size();
                if size < 8 && bits >> (8 * size) != 0 {
                    return Err(refused(format!(
                        "is given the bits {bits:#x}, more than the {size} bytes of one {}",
                        dtype.name()
                    )));
                }
                Ok(bits.to_le_bytes()[..size].to_vec())
            }
            (other, _) => Err(refused(format!(
                "is {}, which is not a value of its dtype {} (an integer dtype takes DevScalar::Int, f32 DevScalar::F32, any dtype DevScalar::Bits)",
                match other {
                    Self::Int(v) => format!("the integer {v}"),
                    Self::F32(v) => format!("the f32 {v}"),
                    Self::Bits(b) => format!("the bits {b:#x}"),
                },
                dtype.name()
            ))),
        }
    }
}

/// A debug tap of a launch ([`PlanRun::launch_tapped`]): the buffer `buffer` of the plan (by name, or `out<i>` for a returned value), copied into
/// `into` right after the step `after` (by default the last step of the bucket that writes the buffer).
pub struct Tap<'a> {
    /// The buffer of the plan.
    pub buffer: &'a str,
    /// The index of the step of the bucket the copy follows, or `None` for the last step that writes the buffer.
    pub after: Option<usize>,
    /// Where the copy goes: a dense `TensorMut` of the buffer's dtype and shape at the bucket.
    pub into: TensorArg<'a>,
}

impl std::fmt::Debug for Tap<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tap").field("buffer", &self.buffer).field("after", &self.after).finish_non_exhaustive()
    }
}

/// The launch of one step, checked: what [`ffi::plan::enqueue_steps`] launches.
pub(crate) enum Ready<'r> {
    Kernel(&'r Kernel, Box<Prepared>),
    Gemm(&'r Gemm, Call),
    Conv(&'r Conv, ConvCall),
    /// A copy step: `bytes` bytes from `src` to `dst`, checked to be inside their buffers and not to overlap.
    Copy {
        src: u64,
        dst: u64,
        bytes: usize,
    },
    /// A memset step: `bytes` bytes at `dst` set to zero, checked to be inside its buffer.
    /// When `zero` is `Some` and `bytes <= ZERO_KERNEL_MAX_BYTES`, `enqueue_steps` launches the embedded zeroing kernel
    /// instead of `cuMemsetD8Async`.
    Memset {
        dst: u64,
        bytes: usize,
        zero: Option<&'r ZeroKernels>,
    },
}

/// The value of one device scalar, at its slot of the arena.
#[derive(Debug, Clone)]
struct Slot {
    name: String,
    offset: u64,
    dtype: DType,
    bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
enum Op {
    Kernel(Kernel),
    Gemm(Gemm),
    Conv(Conv),
    /// A copy step: no binary.
    Copy,
    /// A memset step: holds the eagerly loaded context zeroing kernels when the step is small enough
    /// (`0 < bytes <= ZERO_KERNEL_MAX_BYTES`), or `None` when it always uses `cuMemsetD8Async`.
    Memset(Option<Arc<ZeroKernels>>),
}

/// One pointer argument of a step at one bucket: the buffer, the shape, and the view (none: the whole buffer, dense).
#[derive(Debug)]
struct ArgRun {
    buffer: usize,
    shape: Vec<usize>,
    view: Option<(Vec<usize>, usize)>,
    dtype: DType,
    access: Access,
}

#[derive(Debug)]
struct StepRun {
    stem: String,
    op: Op,
    args: Vec<ArgRun>,
    /// A library step's workspace, or the global scratch of a kernel step that has one: its buffer and its shape (`[bytes]`).
    workspace: Option<(usize, [usize; 1])>,
    /// The buffers the step writes.
    written: Vec<usize>,
    /// The values of the binary's fixed arguments per call, at this bucket.
    given: Vec<(String, i64)>,
}

#[derive(Debug)]
struct BucketRun {
    /// The index of the combination in the plan.
    index: usize,
    steps: Vec<StepRun>,
}

#[derive(Debug)]
struct Arena {
    /// The memory (none for an arena of no bytes). Held, not read: the steps address it through `ArenaCore::addr`, the executions are ordered by
    /// `order` (not by cudarc's events of the slice), and dropping it frees the memory, after the arena has waited for its last execution.
    #[allow(dead_code)]
    slice: Option<CudaSlice<u8>>,
    /// Whose device scalar values the slots hold: the id of a `CapturedPlan`, or 0 (a launch, or nothing yet).
    slots_of: u64,
    /// The pinned host memory the device scalars are copied from (a plan with device scalars only): after the slice, so that it is freed
    /// after the arena, when the instantiation has waited for its last execution.
    staging: Option<ffi::plan::Staging>,
    /// What orders the executions on the arena (none for an arena of no bytes: its executions share no memory).
    order: Option<Order>,
    /// What each carried buffer holds, in the order the executions on the arena were issued (under the lock, which is the order they run in):
    /// the shape at the bucket of the execution that wrote it last. Absent when no execution wrote it, or one that wrote it failed.
    carried: HashMap<String, Vec<usize>>,
}

/// The order of the executions on an arena: its **order event**, recorded on an execution's stream after the execution, and waited for by the
/// next execution on its own stream before it writes anything, as Python's `_planrun._Arena` does (`docs/en/plan-schema-1.md`, section 9, step 1).
///
/// The wait is skipped when the event's most recent record was made on the same stream (`last`): stream order already puts the execution after
/// the work that record stands for. The record is always made, so a later execution on another stream waits for this one; and since every
/// execution records after it waited (or after the record before it, on its own stream), the most recent record stands for every execution
/// before it, whatever their streams: an execution of the arena is never in flight unordered behind it. The stream of the last record is held
/// weakly: a stream that was dropped (and destroyed, when cudarc owns it) is never "the same stream" again, and a live one's handle names it.
#[derive(Debug)]
struct Order {
    event: CudaEvent,
    last: Option<Weak<CudaStream>>,
}

impl Order {
    /// Make an order event, recorded on `stream` (the arena was just allocated and zeroed there: a first execution elsewhere waits for that).
    fn new(stream: &Arc<CudaStream>) -> Result<Self> {
        let event = stream
            .context()
            .new_event(Some(CUevent_flags::CU_EVENT_DISABLE_TIMING))
            .map_err(Error::driver("cuEventCreate"))?;
        event.record(stream).map_err(Error::driver("cuEventRecord"))?;
        Ok(Self { event, last: Some(Arc::downgrade(stream)) })
    }

    /// Whether the event's most recent record was made on `stream`.
    fn last_is(&self, stream: &CudaStream) -> bool {
        self.last.as_ref().and_then(Weak::upgrade).is_some_and(|last| last.cu_stream() == stream.cu_stream())
    }

    /// `work`, which enqueues an execution on `stream`, between the wait for the event (unless its most recent record is on `stream`) and its
    /// record on `stream`. **Once the wait is enqueued (or skipped), the record is made whatever `work` returns**: an execution that failed after
    /// it enqueued something still uses the arena. A record that fails is tried again; if that fails too, the host waits for the stream (the
    /// work is done before the next execution is enqueued, under the arena's lock) and the next execution waits for the record before. A wait
    /// that fails has enqueued nothing, and nothing is recorded.
    fn around<T>(&mut self, stream: &Arc<CudaStream>, work: impl FnOnce() -> Result<T>) -> Result<T> {
        if !self.last_is(stream) {
            stream.wait(&self.event).map_err(Error::driver("cuStreamWaitEvent"))?;
        }
        let done = work();
        match self.event.record(stream).or_else(|_| self.event.record(stream)) {
            Ok(()) => {
                self.last = Some(Arc::downgrade(stream));
                done
            }
            Err(e) => {
                self.last = None;
                let _ = stream.synchronize(); // best effort: if this fails too, there is nothing more to do
                done.and(Err(Error::driver("cuEventRecord")(e)))
            }
        }
    }

    /// Wait on the host for the most recent record: for every execution on the arena.
    fn synchronize(&self) -> Result<()> {
        self.event.synchronize().map_err(Error::driver("cuEventSynchronize"))
    }
}

/// Where the carried buffers of the plans of one arena are (`docs/en/plan-schema-1.md`, section 15.2): after the plans' own regions.
///
/// `base` is the largest `arena_bytes` of the plans (each plan's buffers keep their offsets from the arena's first byte, below it); every carried
/// name of any of the plans has one region from there, in code point order of the names, each `bytes` rounded up to 256 long, where `bytes` is the
/// largest the plans give the name. A function of the plans' documents alone, which their digests cover (Python's `carried_layout`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CarriedLayout {
    /// The largest `arena_bytes` of the plans: where the carried regions begin.
    pub base: u64,
    /// `(name, offset from the arena's first byte, bytes, dtype)` of every carried buffer, in code point order of the names.
    pub regions: Vec<(String, u64, u64, DType)>,
    /// The bytes of the arena: `base` and the carried regions.
    pub total: u64,
}

impl CarriedLayout {
    /// The layout of an arena of `plans` (one plan for an arena of its own). Two plans that give one carried name two dtypes are refused: a carried
    /// buffer is one tensor of the arena.
    pub fn of(plans: &[&LaunchPlan]) -> Result<Self> {
        let base = plans.iter().map(|p| p.arena_bytes()).max().unwrap_or(0);
        let mut found: Vec<(String, u64, DType, String)> = Vec::new(); // name, bytes, dtype, the graph that gave the dtype
        for p in plans {
            for b in p.buffers().iter().filter(|b| b.role == BufferRole::Carried) {
                match found.iter_mut().find(|(n, ..)| *n == b.name) {
                    Some((_, _, dtype, graph)) if *dtype != b.dtype => {
                        return Err(Error::Launch(format!(
                            "the carried buffer '{}' is {} in the plan of graph '{graph}' but {} in the plan of graph '{}': the plans of one arena \
                             name one tensor by a carried name (give them one dtype, or another name)",
                            b.name,
                            dtype.name(),
                            b.dtype.name(),
                            p.graph()
                        )));
                    }
                    Some((_, bytes, ..)) => *bytes = (*bytes).max(b.bytes),
                    None => found.push((b.name.clone(), b.bytes, b.dtype, p.graph().to_owned())),
                }
            }
        }
        found.sort_by(|a, b| a.0.cmp(&b.0));
        let align = |n: u64| n.div_ceil(crate::launch_plan::ARENA_ALIGNMENT) * crate::launch_plan::ARENA_ALIGNMENT;
        let mut cursor = align(base);
        let mut regions = Vec::with_capacity(found.len());
        for (name, bytes, dtype, _) in found {
            regions.push((name, cursor, bytes, dtype));
            cursor += align(bytes);
        }
        Ok(Self { base, regions, total: cursor })
    }

    /// The offset of the carried buffer `name` from the arena's first byte.
    pub fn offset(&self, name: &str) -> Option<u64> {
        self.regions.iter().find(|(n, ..)| n == name).map(|(_, offset, ..)| *offset)
    }
}

/// An arena and what orders the executions on it: the memory of the intermediates, the device-scalar slots and the cuBLASLt workspace of the
/// one plan of an instantiation, or of the plans of a [`SharedArena`], which run on it one at a time, each with its own layout from the first
/// byte. Every launch, replay and `launch_step` of every instantiation on it takes the one lock (`state`) and is ordered by the one order event
/// ([`Order`]), so no two of them overlap on the device.
#[derive(Debug)]
struct ArenaCore {
    context: Arc<CudaContext>,
    /// The stream the arena was allocated on, and is freed on (after the arena waited for its last execution).
    home: Arc<CudaStream>,
    device: i32,
    state: Mutex<Arena>,
    addr: u64,
    bytes: u64,
    /// Numbers the captures of every instantiation on the arena (whose device scalar values the slots hold).
    captures: AtomicU64,
    /// The plans that may be instantiated on the arena, `(graph, plan digest)`, when it is a [`SharedArena`]'s; empty for the arena of one
    /// instantiation.
    members: Vec<(String, String)>,
    /// Where the carried buffers of its plans are.
    carried: CarriedLayout,
}

impl Drop for ArenaCore {
    fn drop(&mut self) {
        // Every execution on the arena, on any stream, is behind the order event's most recent record (and so is the zeroing of the arena on its
        // home stream): once that is complete nothing uses the arena, so freeing it and the pinned staging memory (which the fields do next)
        // cannot happen under a step. If the host cannot wait for the event, it waits for the whole context.
        let arena = self.lock();
        let waited = arena.order.as_ref().map_or(Ok(()), Order::synchronize);
        drop(arena);
        if waited.is_err() {
            let _ = self.context.synchronize();
        }
    }
}

impl ArenaCore {
    /// Allocate the bytes of `carried` (the plans' regions and the carried ones) on `stream` (aligned to 256), and the pinned staging memory of
    /// the device scalars when `devscalars`.
    fn allocate(
        stream: &Arc<CudaStream>,
        carried: CarriedLayout,
        devscalars: bool,
        members: Vec<(String, String)>,
    ) -> Result<Arc<Self>> {
        let bytes = carried.total;
        let ctx = Arc::clone(stream.context());
        let arena_bytes = usize::try_from(bytes)
            .map_err(|_| Error::Unsupported("the arena does not fit the address space".to_owned()))?;
        let slice = if arena_bytes > 0 {
            Some(stream.alloc_zeros::<u8>(arena_bytes).map_err(Error::driver("cuMemAllocAsync"))?)
        } else {
            None
        };
        let addr = slice.as_ref().map_or(0, |s| sealed::Memory::region(s).addr);
        if !addr.is_multiple_of(crate::launch_plan::ARENA_ALIGNMENT) {
            return Err(Error::Unsupported(format!(
                "the arena was allocated at {addr:#x}, which is not aligned to {} bytes",
                crate::launch_plan::ARENA_ALIGNMENT
            )));
        }
        let staging = if devscalars { Some(ffi::plan::Staging::new(&ctx)?) } else { None };
        // recorded right after the allocation and its zeroing on `stream`: an execution on another stream waits for them, one on `stream` need not
        let order = if slice.is_some() { Some(Order::new(stream)?) } else { None };
        Ok(Arc::new(Self {
            context: Arc::clone(&ctx),
            home: Arc::clone(stream),
            device: ctx.ordinal() as i32,
            state: Mutex::new(Arena { slice, slots_of: 0, staging, order, carried: HashMap::new() }),
            addr,
            bytes,
            captures: AtomicU64::new(0),
            members,
            carried,
        }))
    }

    fn lock(&self) -> MutexGuard<'_, Arena> {
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn shared(&self) -> bool {
        !self.members.is_empty()
    }

    /// The arena's range of addresses, for the checks that nothing of the caller is in it.
    fn range(&self) -> (u128, u128) {
        (u128::from(self.addr), u128::from(self.addr) + u128::from(self.bytes))
    }

    /// What a refusal of a tensor in the arena adds when the arena is shared.
    fn shared_note(&self) -> &'static str {
        if self.shared() {
            " (the arena is shared with other plans, which write all of its bytes: a value that outlives a launch is a returned value, in a \
             tensor of the caller, or a carried buffer of the arena)"
        } else {
            ""
        }
    }
}

#[derive(Debug)]
struct Instance {
    plan: LaunchPlan,
    arena: Arc<ArenaCore>,
    /// An instantiation of an instrumented plan made with probes ([`LaunchPlan::instantiate_probed`]): where every instrumented step records.
    probes: Option<ProbeRegion>,
    buckets: Vec<BucketRun>,
    by_name: HashMap<String, usize>,
    /// The dimensions, numbered in the order of the plan's `dims` (what the externals' shapes bind).
    syms: Symbols,
    /// The shape of every external and every carried buffer, as patterns over the dimensions (empty for an arena buffer).
    patterns: Vec<Vec<Pattern>>,
    /// The carried buffers the steps read before any of them writes them (an earlier execution on the arena must have written them, in the
    /// shape this one reads: the dimensions are bound from it), and the ones a step writes. The same in every bucket.
    carried_reads: Vec<usize>,
    carried_writes: Vec<usize>,
}

impl Drop for Instance {
    fn drop(&mut self) {
        // Every launch and replay of the instantiation, on any stream, is behind the arena's order event's most recent record: once that is
        // complete nothing of the plan runs, so unloading the modules and destroying the cuBLASLt handles (which the fields do next; the arena is
        // freed with its last holder) cannot happen under a step. If the host cannot wait for the event, it waits for the whole context. An arena
        // of no bytes orders nothing; its stream is waited for, as before. A failure cannot be reported from a destructor.
        let arena = self.arena.lock();
        match arena.order.as_ref().map(Order::synchronize) {
            Some(Ok(())) => {}
            Some(Err(_)) => {
                let _ = self.arena.context.synchronize();
            }
            None => {
                let _ = self.arena.home.synchronize();
            }
        }
    }
}

impl Instance {
    fn lock_arena(&self) -> MutexGuard<'_, Arena> {
        self.arena.lock()
    }
}

/// The probe buffer of an instantiation made with probes (`docs/en/instrument.md`): allocated with it, on the stream it was instantiated with (outside
/// any capture, as the arena is), of the bytes of the largest bucket's records; each instrumented step of a bucket has its region of it, at a
/// 256-byte aligned offset, of a slot per warp of every CTA of the step's CUDA grid at that bucket. The steps address it as they address the arena
/// (a captured graph holds the addresses of its regions); every execution writes the regions of the steps it runs, so the buffer holds the records
/// of the last one, which [`PlanRun::collect_probes`] reads.
struct ProbeRegion {
    /// Held, not read by cudarc: the steps write it, the executions are ordered by the arena's order event, and it is read after that event.
    slice: CudaSlice<u8>,
    /// The stream it was allocated on (and is read and freed on).
    home: Arc<CudaStream>,
    addr: u64,
    /// Per instantiated bucket, per step: where its records go (`None`: a step that records nothing).
    layouts: Vec<Vec<Option<ProbeSlot>>>,
    /// The bucket (an index into `Instance::buckets`) of the last execution that recorded.
    last: Mutex<Option<usize>>,
}

impl std::fmt::Debug for ProbeRegion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProbeRegion")
            .field("addr", &self.addr)
            .field("bytes", &self.slice.len())
            .finish_non_exhaustive()
    }
}

/// Where one instrumented step records: `offset` bytes into the probe buffer, `bytes` of them, and what decodes them.
#[derive(Debug)]
struct ProbeSlot {
    offset: u64,
    bytes: u64,
    meta: ProbeMeta,
}

/// An arena shared by several plans that a host runs **one at a time** (`docs/en/plan-schema-1.md`, section 15.1): the plans of a set (stage A,
/// then B, then C of a request; a variable number of tile plans), each of which would otherwise have an arena of its own.
///
/// **The layout.** The arena has the bytes of the largest arena of the plans ([`SharedArena::bytes_for`]: the largest `arena_bytes` of their
/// documents), and each plan keeps its own layout in it, from the same first byte: every buffer at the `offset` its plan says, so a CUDA graph
/// captured from any of them holds fixed addresses. Nothing of a plan changes, nor its digest, nor the set's: the layout is the plans' own,
/// which the pin of the set covers. The plans' intermediates, device-scalar slots and cuBLASLt workspaces share bytes, which is sound because no
/// two executions on the arena overlap on the device and every execution writes each arena buffer it reads before it reads it (a device
/// scalar's slot before the first launch).
///
/// **The order.** A plan is instantiated on it with [`LaunchPlan::instantiate_in`] (or `instantiate_all_in`, or every plan of a set at once with
/// [`PlanSet::instantiate`](crate::PlanSet::instantiate)); the [`PlanRun`]s share the arena's one lock and its one order event, so every launch,
/// [`CapturedPlan::replay`] and `launch_step` of any of them is ordered with all the others, from any thread and on any stream, exactly as those
/// of one instantiation are: they cannot run concurrently. A replay of plan A's graph is ordered with every launch and replay of plan B. Plans
/// of the arena may be captured at the same time from several threads, each on a stream of its own.
///
/// **What outlives a launch.** In the plans' own regions, nothing: the next execution, of any plan of the arena, writes over it. A value one plan
/// makes and a later plan reads is a **returned value** of the first (a tensor of the caller's) given as an external of the second, or a
/// **carried buffer** (section 15.2: a buffer of role `carried`, which the arena holds in a region of its own after the plans' regions,
/// [`SharedArena::carried`], shared by every plan of the arena that names it and by no other buffer). A launch or a replay that reads a carried
/// buffer is refused unless the executions issued before it on the arena left it in the shape it reads. A tensor of the caller that overlaps the
/// arena anywhere (not only the part of the plan that runs), an external, a tap or a tensor of `launch_step`, is refused.
///
/// **Several arenas.** Every `SharedArena::new` (and every [`LaunchPlan::instantiate`]) allocates an arena of its own, with its own lock, order
/// event and carried buffers: executions on one arena run one after the other, executions on two arenas run concurrently. A host that runs the same
/// plans on several streams at once makes an arena per stream.
///
/// Cheap to clone (the clones are one arena); the arena is freed with the last of its clones and of the instantiations on it, after its last
/// execution is complete.
#[derive(Debug, Clone)]
pub struct SharedArena {
    core: Arc<ArenaCore>,
}

impl SharedArena {
    /// Allocate the arena of `plans` on `stream` (which it is freed on; the first execution on that stream does not wait for the allocation):
    /// the bytes of the largest of their arenas and of their carried buffers ([`SharedArena::bytes_for`]), with the pinned staging memory of
    /// the device scalars when some plan has one. Every plan must be for the architecture of the stream's device; the plans are given each
    /// once (by graph name), and give a carried name one dtype. Refused on the per-thread default stream and on a stream that is capturing a
    /// CUDA graph.
    pub fn new(stream: &Arc<CudaStream>, plans: &[&LaunchPlan]) -> Result<Self> {
        Self::bytes_for(plans)?;
        let carried = CarriedLayout::of(plans)?;
        ffi::refuse_per_thread(stream, std::iter::empty())?;
        let status = stream.capture_status().map_err(Error::driver("cuStreamIsCapturing"))?;
        if status != CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
            return Err(Error::Launch(
                "a shared arena is not allocated while its stream captures a CUDA graph: the graph would own it"
                    .to_owned(),
            ));
        }
        let arch = Arch::of_context(stream.context())?;
        if let Some(other) = plans.iter().find(|p| p.arch() != arch.to_string()) {
            return Err(Error::Unsupported(format!(
                "the plan of graph '{}' was built for {}, but the CUDA device {} of the stream is {arch}",
                other.graph(),
                other.arch(),
                stream.context().ordinal()
            )));
        }
        let devscalars = plans.iter().any(|p| p.buffers().iter().any(|b| b.role == BufferRole::Devscalar));
        let members = plans.iter().map(|p| (p.graph().to_owned(), p.digest().to_owned())).collect();
        Ok(Self { core: ArenaCore::allocate(stream, carried, devscalars, members)? })
    }

    /// The bytes of the arena `plans` share: the largest `arena_bytes` of their documents (each plan's buffers keep their offsets, from the
    /// arena's first byte), and the regions of their carried buffers after it ([`CarriedLayout`]). Refused for no plan, for a graph given twice
    /// and for a carried name given two dtypes. Needs no GPU.
    pub fn bytes_for(plans: &[&LaunchPlan]) -> Result<u64> {
        if plans.is_empty() {
            return Err(Error::Launch(
                "a shared arena is the arena of one plan or more: give the plans that share it".to_owned(),
            ));
        }
        for (i, p) in plans.iter().enumerate() {
            if plans[..i].iter().any(|q| q.graph() == p.graph()) {
                return Err(Error::Launch(format!(
                    "a shared arena has each plan once: the plan of graph '{}' is given twice",
                    p.graph()
                )));
            }
        }
        Ok(CarriedLayout::of(plans)?.total)
    }

    /// The bytes of the arena.
    pub fn bytes(&self) -> u64 {
        self.core.bytes
    }

    /// Where the carried buffers of the arena's plans are (after the plans' own regions).
    pub fn carried(&self) -> &CarriedLayout {
        &self.core.carried
    }

    /// The device address of the arena's first byte (0 when it has no bytes): a host's own memory must not overlap
    /// `[address, address + bytes)` where a plan of the arena is given it.
    pub fn address(&self) -> u64 {
        self.core.addr
    }

    /// The stream the arena was allocated on (and is freed on).
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.core.home
    }

    /// The context of the arena: its plans are instantiated, and launched, in it.
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.core.context
    }

    /// The graphs of the plans the arena was made for, in the order they were given.
    pub fn graphs(&self) -> impl Iterator<Item = &str> {
        self.core.members.iter().map(|(g, _)| g.as_str())
    }

    /// The digest of the plan of graph `graph` that the arena was made for.
    pub fn plan_digest(&self, graph: &str) -> Option<&str> {
        self.core.members.iter().find(|(g, _)| g == graph).map(|(_, d)| d.as_str())
    }
}

/// A launch plan instantiated on a device: its kernels and GEMMs loaded, its arena allocated. Cheap to clone (the clones share the
/// instantiation and its arena); it can be shared between threads. See the module docs.
#[derive(Debug, Clone)]
pub struct PlanRun {
    inner: Arc<Instance>,
}

/// What a call binds: the bucket, the address of every buffer, the values of the device scalars.
struct Bound {
    /// The index into `Instance::buckets`.
    bucket: usize,
    bases: Vec<u64>,
    slots: Vec<Slot>,
}

/// Where an instantiation's arena comes from.
enum Place<'a> {
    /// An arena of its own, allocated on this stream.
    Own(&'a Arc<CudaStream>),
    /// A shared arena.
    Shared(&'a SharedArena),
}

impl LaunchPlan {
    fn bucket_indices(&self, values: &[(&str, u64)]) -> Result<Vec<usize>> {
        let Some(index) = self.bucket_index(values) else {
            let all: Vec<String> = self.buckets().iter().map(|b| describe_values(&b.values)).collect();
            return Err(Error::precondition(
                PreconditionKind::Bucket,
                None,
                format!(
                    "the plan of graph '{}' has no bucket {values:?}: its buckets are {}",
                    self.graph(),
                    all.join(", ")
                ),
            ));
        };
        Ok(vec![index])
    }

    /// Instantiate the plan for the bucket combination `values` (one value per dimension, `&[]` for a plan without dimensions): load every
    /// kernel and GEMM of its steps in the context of `stream`, check every step's preconditions that do not depend on an address, and
    /// allocate the arena on `stream` (which it is freed on; the first launch on that stream does not wait for the allocation). The device must
    /// be of the plan's architecture.
    pub fn instantiate(&self, stream: &Arc<CudaStream>, values: &[(&str, u64)]) -> Result<PlanRun> {
        PlanRun::new(self, Place::Own(stream), &self.bucket_indices(values)?, false)
    }

    /// Instantiate the plan for every bucket combination: one arena serves all of them (a buffer is at the same offset in every bucket).
    pub fn instantiate_all(&self, stream: &Arc<CudaStream>) -> Result<PlanRun> {
        let all: Vec<usize> = (0..self.buckets().len()).collect();
        PlanRun::new(self, Place::Own(stream), &all, false)
    }

    /// [`LaunchPlan::instantiate`] of the plan of an **instrumented** export ([`LaunchPlan::load_instrumented`], `docs/en/instrument.md`) that records
    /// its probes: a probe buffer is allocated with the arena, on `stream`, and every instrumented step of a launch or a replay records into its region
    /// of it; [`PlanRun::collect_probes`] reads the records of the last one. Refused for the plan of a production export.
    pub fn instantiate_probed(&self, stream: &Arc<CudaStream>, values: &[(&str, u64)]) -> Result<PlanRun> {
        PlanRun::new(self, Place::Own(stream), &self.bucket_indices(values)?, true)
    }

    /// [`LaunchPlan::instantiate_probed`] for every bucket combination (one probe buffer of the largest bucket's records serves all of them).
    pub fn instantiate_all_probed(&self, stream: &Arc<CudaStream>) -> Result<PlanRun> {
        let all: Vec<usize> = (0..self.buckets().len()).collect();
        PlanRun::new(self, Place::Own(stream), &all, true)
    }

    /// [`LaunchPlan::instantiate`] on a [`SharedArena`] instead of an arena of its own: the kernels and GEMMs are loaded in the arena's context,
    /// and every launch and replay of the returned [`PlanRun`] is ordered with those of every other plan on the arena. The plan must be one the
    /// arena was made for (the same digest): another is refused, whatever its size.
    pub fn instantiate_in(&self, arena: &SharedArena, values: &[(&str, u64)]) -> Result<PlanRun> {
        PlanRun::new(self, Place::Shared(arena), &self.bucket_indices(values)?, false)
    }

    /// [`LaunchPlan::instantiate_all`] on a [`SharedArena`] (see [`LaunchPlan::instantiate_in`]).
    pub fn instantiate_all_in(&self, arena: &SharedArena) -> Result<PlanRun> {
        let all: Vec<usize> = (0..self.buckets().len()).collect();
        PlanRun::new(self, Place::Shared(arena), &all, false)
    }
}

/// `(reads, writes)` of a plan's carried buffers (indices of [`LaunchPlan::buffers`]; Python's `carried_uses`): the ones whose first use in the
/// steps of the first bucket is a read (a pointer of the entry that is `in` or `inout`, an operand of a library step, the source of a copy), and the
/// ones a step writes. The bindings and the access of every pointer are the same in every bucket.
fn carried_uses(plan: &LaunchPlan) -> (Vec<usize>, Vec<usize>) {
    let buffers = plan.buffers();
    let (mut reads, mut writes, mut seen) = (Vec::new(), Vec::new(), Vec::new());
    if !buffers.iter().any(|b| b.role == BufferRole::Carried) {
        return (reads, writes);
    }
    let Some(bucket) = plan.buckets().first() else { return (reads, writes) };
    for st in &bucket.steps {
        let access: Vec<Access> = match st.kind {
            StepKind::Copy => vec![Access::In, Access::Out],
            StepKind::Memset => vec![Access::Out],
            StepKind::Library => {
                st.args.iter().map(|a| if a.name == "out" { Access::Out } else { Access::In }).collect()
            }
            StepKind::Kernel => {
                let entry = plan.manifest().entry(&st.entry, plan.arch()).expect("the reader checked the entry");
                entry
                    .params
                    .iter()
                    .filter_map(|p| match &p.kind {
                        ParamKind::Pointer { access, .. } => Some(*access),
                        _ => None,
                    })
                    .collect()
            }
        };
        for (a, how) in st.args.iter().zip(access) {
            if buffers[a.buffer].role != BufferRole::Carried {
                continue;
            }
            if !seen.contains(&a.buffer) && how != Access::Out {
                reads.push(a.buffer);
            }
            seen.push(a.buffer);
            if how != Access::In && !writes.contains(&a.buffer) {
                writes.push(a.buffer);
            }
        }
    }
    (reads, writes)
}

fn in_step(e: Error, what: &str) -> Error {
    match e {
        Error::Precondition { kind, arg, message } => {
            Error::Precondition { kind, arg, message: format!("{what}: {message}") }
        }
        Error::Launch(m) => Error::Launch(format!("{what}: {m}")),
        Error::Unsupported(m) => Error::Unsupported(format!("{what}: {m}")),
        other => other,
    }
}

/// An execution on the arena (a launch, a replay, a step alone) on `stream`, under the arena's lock (the caller holds it: `arena`). The
/// externals (`tensors`) are ordered as the crate promises for any launch (`ffi::ordered`: refused while a stream captures, a written slice's own
/// stream waited for first, the slices' own streams made to wait for the end), and the execution is ordered with every other on the arena by
/// its order event ([`Order::around`]: the wait, unless the event's last record is on `stream`, and the record after); in between, [`tracked`].
fn execute(
    arena: &mut Arena,
    region: (u64, u64),
    stream: &Arc<CudaStream>,
    tensors: &mut [TensorArg<'_>],
    slots: &[Slot],
    work: impl FnOnce(&CudaStream) -> Result<()>,
) -> Result<()> {
    let Arena { staging, order, .. } = arena;
    if order.is_some() {
        // (`ffi::ordered` refuses it too when a tensor is cudarc memory; with regions only, this is the refusal)
        let status = stream.capture_status().map_err(Error::driver("cuStreamIsCapturing"))?;
        if status != CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
            return Err(Error::Launch(
                "an execution of a plan is refused while its stream captures a CUDA graph: its wait for the arena's order event and its record \
                 would be captured (PlanRun::capture captures a plan)"
                    .to_owned(),
            ));
        }
    }
    ffi::ordered(stream, tensors, |tensors, want_end| {
        let run = || tracked(stream, tensors, slots, region, staging.as_mut(), want_end, work);
        match order {
            Some(order) => order.around(stream, run),
            None => run(),
        }
    })
}

/// The work of an execution, inside `ffi::ordered` and the arena's order ([`execute`]): the device scalars into their slots of the arena
/// (`region`: its address and bytes), cudarc's tracking of every slice on `stream` (a wait for the earlier writes, and reads for a write; the
/// use recorded when the guards are dropped, after the work), the work, and the event after it when an owning stream is not `stream`.
fn tracked(
    stream: &Arc<CudaStream>,
    tensors: &mut [TensorArg<'_>],
    slots: &[Slot],
    region: (u64, u64),
    staging: Option<&mut ffi::plan::Staging>,
    want_end: bool,
    work: impl FnOnce(&CudaStream) -> Result<()>,
) -> Result<Option<CudaEvent>> {
    if !slots.is_empty() {
        let Some(staging) = staging else {
            return Err(Error::Launch("a plan with device scalars has no staging memory".to_owned()));
        };
        for slot in slots {
            staging.copy(stream, &slot.bytes, region, slot.offset)?;
        }
    }
    let mut guards = Vec::with_capacity(tensors.len());
    for tensor in tensors.iter_mut() {
        match &mut tensor.backing {
            Backing::Raw => {}
            Backing::Read(memory) => guards.push(memory.sync_read(stream)),
            Backing::Shared(slice) => guards.push(crate::memory::sealed::Read::sync_read(&**slice, stream)),
            Backing::Write(memory) => guards.push(memory.sync_write(stream)),
            Backing::Owned(slice) => guards.push(crate::memory::sealed::Write::sync_write(slice, stream)),
        }
    }
    work(stream)?;
    let end = if want_end {
        Some(
            stream
                .record_event(Some(CUevent_flags::CU_EVENT_DISABLE_TIMING))
                .map_err(Error::driver("cuEventRecord"))?,
        )
    } else {
        None
    };
    drop(guards);
    Ok(end)
}

impl PlanRun {
    fn new(plan: &LaunchPlan, place: Place<'_>, buckets: &[usize], probed: bool) -> Result<Self> {
        if probed && !plan.manifest().is_instrumented() {
            return Err(Error::Launch(format!(
                "the plan of graph '{}' is of a production export, whose binaries record no probes: instantiate_probed runs the plan of an \
                 instrumented export (LaunchPlan::load_instrumented)",
                plan.graph()
            )));
        }
        let ctx = match place {
            Place::Own(stream) => {
                // the arena is allocated and freed on this stream, and its order event first recorded there: it cannot be the per-thread
                // default stream (`ffi::refuse_per_thread`)
                ffi::refuse_per_thread(stream, std::iter::empty())?;
                let status = stream.capture_status().map_err(Error::driver("cuStreamIsCapturing"))?;
                if status != CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
                    return Err(Error::Launch(
                        "a plan is not instantiated while its stream captures a CUDA graph: its arena would be allocated inside the capture"
                            .to_owned(),
                    ));
                }
                Arc::clone(stream.context())
            }
            Place::Shared(arena) => {
                // only a plan the arena was sized for: the same graph and the same digest (so the same layout and arena_bytes)
                if arena.plan_digest(plan.graph()) != Some(plan.digest()) {
                    let graphs: Vec<&str> = arena.graphs().collect();
                    return Err(Error::Launch(format!(
                        "the plan of graph '{}' (digest {}) is not a plan this shared arena was made for: its plans are {graphs:?}{}",
                        plan.graph(),
                        plan.digest(),
                        match arena.plan_digest(plan.graph()) {
                            Some(d) => format!(", and its plan of graph '{}' has digest {d}", plan.graph()),
                            None => String::new(),
                        }
                    )));
                }
                if plan.arena_bytes() > arena.bytes() {
                    return Err(Error::Launch(format!(
                        "the plan of graph '{}' needs an arena of {} bytes, but the shared arena has {}",
                        plan.graph(),
                        plan.arena_bytes(),
                        arena.bytes()
                    )));
                }
                Arc::clone(arena.context())
            }
        };
        let arch = Arch::of_context(&ctx)?;
        if arch.to_string() != plan.arch() {
            return Err(Error::Unsupported(format!(
                "the plan of graph '{}' was built for {}, but the CUDA device {} of the stream is {arch}",
                plan.graph(),
                plan.arch(),
                ctx.ordinal()
            )));
        }
        if plan.dims().len() > MAX_DIMS {
            return Err(Error::Unsupported(format!(
                "the plan of graph '{}' has {} dimensions; this host binds at most {MAX_DIMS}",
                plan.graph(),
                plan.dims().len()
            )));
        }
        let buffers = plan.buffers();
        let mut syms = Symbols::default();
        for (name, _) in plan.dims() {
            syms.intern(name).map_err(Error::Unsupported)?;
        }
        let mut patterns = Vec::with_capacity(buffers.len());
        for b in buffers {
            let mut axes = Vec::new();
            if b.role.is_host_placed() {
                for (axis, d) in b.shape.iter().enumerate() {
                    axes.push(match d {
                        ShapeDim::Static(n) => Pattern::new(&n.to_string(), Expr::Num(i128::from(*n))),
                        ShapeDim::Expr(e) => {
                            Pattern::parse(e, &format!("the shape of '{}' axis {axis}", b.name), &mut syms)
                                .map_err(Error::Plan)?
                        }
                    });
                }
            }
            patterns.push(axes);
        }
        let by_name: HashMap<String, usize> = buffers.iter().enumerate().map(|(i, b)| (b.name.clone(), i)).collect();

        // -- batch-preload all unique library entries (GEMMs and convolutions) across the chosen buckets in one pass
        // (hits cache in O(1) when PlanSet::instantiate already preloaded them; pipelines async canaries when standalone)
        let mut lib_stems: Vec<&str> = Vec::new();
        let mut seen_lib: HashSet<&str> = HashSet::new();
        for &index in buckets {
            for st in &plan.buckets()[index].steps {
                if st.kind == StepKind::Library && seen_lib.insert(st.entry.as_str()) {
                    lib_stems.push(st.entry.as_str());
                }
            }
        }
        let _preloaded = plan.manifest().preload_library_entries_retained(&ctx, &lib_stems)?;

        // -- every entry of the chosen buckets, loaded once (and its function loaded now, not inside a capture)
        let mut ops: HashMap<(bool, String), Op> = HashMap::new();
        let mut zero_kernels: Option<Arc<ZeroKernels>> = None;
        let mut runs = Vec::with_capacity(buckets.len());
        for &index in buckets {
            let bucket = &plan.buckets()[index];
            let mut steps = Vec::with_capacity(bucket.steps.len());
            for st in &bucket.steps {
                let key = (st.kind == StepKind::Library, st.entry.clone());
                let op = match ops.get(&key) {
                    _ if st.kind == StepKind::Copy => Op::Copy, // a device-to-device copy: nothing to load
                    _ if st.kind == StepKind::Memset => {
                        let dst_arg = &st.args[0];
                        let dst_shape = match &dst_arg.view {
                            Some(v) => v.shape.as_slice(),
                            None => bucket.shapes[dst_arg.buffer].as_slice(),
                        };
                        let bytes = dst_shape.iter().product::<usize>() * buffers[dst_arg.buffer].dtype.size();
                        if bytes > 0 && bytes <= ZERO_KERNEL_MAX_BYTES {
                            let zk = match &zero_kernels {
                                Some(cached) => Arc::clone(cached),
                                None => {
                                    let loaded = ZeroKernels::load(&ctx)?;
                                    zero_kernels = Some(Arc::clone(&loaded));
                                    loaded
                                }
                            };
                            Op::Memset(Some(zk))
                        } else {
                            Op::Memset(None)
                        }
                    }
                    Some(op) => op.clone(),
                    None => {
                        let op = match st.kind {
                            StepKind::Kernel => {
                                let kernel = plan.manifest().kernel(&ctx, &st.entry, &[], arch)?;
                                kernel.ensure_loaded()?;
                                Op::Kernel(kernel)
                            }
                            StepKind::Library if plan.manifest().conv_entry(&st.entry, plan.arch()).is_some() => {
                                Op::Conv(plan.manifest().conv(&ctx, &st.entry, &[], arch)?)
                            }
                            StepKind::Library => Op::Gemm(plan.manifest().gemm(&ctx, &st.entry, &[], arch)?),
                            StepKind::Copy | StepKind::Memset => unreachable!("a copy or a memset step loads nothing"),
                        };
                        ops.insert(key, op.clone());
                        op
                    }
                };
                let args = st
                    .args
                    .iter()
                    .map(|a| {
                        let buffer = &buffers[a.buffer];
                        let (shape, view) = match &a.view {
                            Some(v) => (v.shape.clone(), Some((v.strides.clone(), v.offset))),
                            None => (bucket.shapes[a.buffer].clone(), None),
                        };
                        let access = if buffer.role.is_writable() { Access::InOut } else { Access::In };
                        ArgRun { buffer: a.buffer, shape, view, dtype: buffer.dtype, access }
                    })
                    .collect();
                let workspace = st.workspace_buffer.map(|w| (w, [bucket.shapes[w][0]]));
                // the buffers the step writes (what a tap without a step is copied after): a copy's dst, a GEMM's out, a kernel's out and
                // inout pointers (the reader checked the arguments are the entry's pointers, in order)
                let written: Vec<usize> = match st.kind {
                    StepKind::Copy => vec![st.args[1].buffer],
                    StepKind::Memset => vec![st.args[0].buffer],
                    StepKind::Library => st.args.last().map(|a| a.buffer).into_iter().collect(),
                    StepKind::Kernel => {
                        let entry =
                            plan.manifest().entry(&st.entry, plan.arch()).expect("the reader checked the entry");
                        let pointers = entry.params.iter().filter_map(|p| match &p.kind {
                            ParamKind::Pointer { access, .. } => Some(*access),
                            _ => None,
                        });
                        st.args
                            .iter()
                            .zip(pointers)
                            .filter(|(_, access)| *access != Access::In)
                            .map(|(a, _)| a.buffer)
                            .collect()
                    }
                };
                steps.push(StepRun { stem: st.entry.clone(), op, args, workspace, written, given: st.given.clone() });
            }
            runs.push(BucketRun { index, steps });
        }

        // -- the carried buffers the steps read first, and the ones they write (from the first bucket: the bindings, and the access of each
        // pointer, are the same in every bucket)
        let (carried_reads, carried_writes) = carried_uses(plan);

        // -- the arena, once (or the shared one): the plan's region, then the regions of its carried buffers
        let arena = match place {
            Place::Own(stream) => ArenaCore::allocate(
                stream,
                CarriedLayout::of(&[plan])?,
                buffers.iter().any(|b| b.role == BufferRole::Devscalar),
                Vec::new(),
            )?,
            Place::Shared(shared) => Arc::clone(&shared.core),
        };
        if let Some(b) =
            buffers.iter().find(|b| b.role == BufferRole::Carried && arena.carried.offset(&b.name).is_none())
        {
            return Err(Error::Launch(format!(
                "the arena has no region for the carried buffer '{}' of the plan of graph '{}'",
                b.name,
                plan.graph()
            )));
        }
        let arena_addr = arena.addr;
        let place_of = |i: usize, b: &PlanBuffer| match (b.offset, b.role) {
            (Some(offset), _) => arena_addr + offset,
            (None, BufferRole::Carried) => arena_addr + arena.carried.offset(&b.name).expect("checked above"),
            (None, _) => ((i as u64) + 1) << 44,
        };
        // -- every step's preconditions that no address can change, with made-up addresses for the externals (Python's virtual ones, distinct
        // per buffer): a refusal comes now, not at the first launch
        let bases: Vec<u64> = buffers.iter().enumerate().map(|(i, b)| place_of(i, b)).collect();
        let mut run = Self {
            inner: Arc::new(Instance {
                plan: plan.clone(),
                arena,
                probes: None,
                buckets: runs,
                by_name,
                syms,
                patterns,
                carried_reads,
                carried_writes,
            }),
        };
        // Validate every step's address-independent preconditions across all buckets without calling
        // `cuTensorMapEncodeTiled` on synthetic virtual addresses (real addresses are encoded at launch/capture).
        // Parallelize across buckets for standalone multi-bucket plans; `PlanSet::instantiate` already fans out across plans.
        let bucket_indices: Vec<usize> = (0..run.inner.buckets.len()).collect();
        let validate_one = |k: usize| -> Result<(Vec<Option<ProbeSlot>>, u64)> {
            let bucket = &run.inner.buckets[k];
            let ready = run
                .ready_for_validation(k, &bases)
                .map_err(|e| in_step(e, &format!("at {}", describe_values(&plan.buckets()[bucket.index].values))))?;
            if !probed {
                return Ok((Vec::new(), 0));
            }
            // where each instrumented step records at this bucket: its CUDA grid is the bucket's (the shapes of a bucket are exact)
            let mut offset = 0u64;
            let mut slots = Vec::with_capacity(ready.len());
            for r in &ready {
                let meta = match r {
                    Ready::Kernel(kernel, prepared) => kernel.probe_meta(prepared),
                    _ => None,
                };
                slots.push(match meta {
                    Some(meta) => {
                        let bytes = meta.bytes().ok_or_else(|| {
                            Error::Unsupported(format!(
                                "the records of a step of the plan of graph '{}' do not fit 64 bits",
                                plan.graph()
                            ))
                        })?;
                        let at = offset.div_ceil(256) * 256;
                        offset = at + bytes;
                        Some(ProbeSlot { offset: at, bytes, meta })
                    }
                    None => None,
                });
            }
            Ok((slots, offset))
        };
        let parallel_buckets = match place {
            Place::Own(_) => true,
            Place::Shared(arena) => arena.graphs().count() < 4,
        };
        let validated: Vec<(Vec<Option<ProbeSlot>>, u64)> = if parallel_buckets {
            par::map(&bucket_indices, |&k| validate_one(k))?
        } else {
            bucket_indices.iter().map(|&k| validate_one(k)).collect::<Result<_>>()?
        };
        let mut layouts: Vec<Vec<Option<ProbeSlot>>> = Vec::with_capacity(validated.len());
        let mut probe_bytes = 0u64;
        for (slots, offset) in validated {
            if probed {
                probe_bytes = probe_bytes.max(offset);
                layouts.push(slots);
            }
        }
        if probed {
            let home = match place {
                Place::Own(stream) => Arc::clone(stream),
                Place::Shared(shared) => Arc::clone(&shared.core.home),
            };
            let bytes = usize::try_from(probe_bytes.max(1))
                .map_err(|_| Error::Unsupported("the probe buffer does not fit the address space".to_owned()))?;
            let slice = home.alloc_zeros::<u8>(bytes).map_err(Error::driver("cuMemAllocAsync"))?;
            let addr = sealed::Memory::region(&slice).addr;
            let region = ProbeRegion { slice, home, addr, layouts, last: Mutex::new(None) };
            Arc::get_mut(&mut run.inner).expect("the only handle of a new instantiation").probes = Some(region);
        }
        Ok(run)
    }

    /// Whether the instantiation records probes ([`LaunchPlan::instantiate_probed`]).
    pub fn probed(&self) -> bool {
        self.inner.probes.is_some()
    }

    /// The records of the last launch or replay of an instantiation made with probes ([`LaunchPlan::instantiate_probed`], `docs/en/instrument.md`):
    /// one [`ProbeLaunch`] per instrumented step of its bucket, with the graph, the step and the bucket. Waits on the host for every execution on the
    /// arena (its order event), then reads the probe buffer back on the stream it was allocated on. Collect a run's records before the next run of
    /// the instantiation, which writes over them.
    pub fn collect_probes(&self) -> Result<Vec<ProbeLaunch>> {
        let inner = &*self.inner;
        let Some(region) = inner.probes.as_ref() else {
            return Err(Error::Launch(format!(
                "the plan of graph '{}' was instantiated without probes: instantiate the plan of an instrumented export with \
                 LaunchPlan::instantiate_probed",
                inner.plan.graph()
            )));
        };
        let Some(bucket) = *region.last.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) else {
            return Err(Error::Launch(format!(
                "no launch or replay of the plan of graph '{}' has recorded probes yet",
                inner.plan.graph()
            )));
        };
        {
            let arena = inner.lock_arena();
            match arena.order.as_ref() {
                Some(order) => order.synchronize()?,
                None => inner.arena.context.synchronize().map_err(Error::driver("cuCtxSynchronize"))?,
            }
        }
        let data = region.home.clone_dtoh(&region.slice).map_err(Error::driver("cuMemcpyDtoHAsync"))?;
        region.home.synchronize().map_err(Error::driver("cuStreamSynchronize"))?;
        let plan = &inner.plan;
        let values = plan.buckets()[inner.buckets[bucket].index].values.clone();
        let mut out = Vec::new();
        for (si, slot) in region.layouts[bucket].iter().enumerate() {
            let Some(slot) = slot else { continue };
            let (from, to) = (slot.offset as usize, (slot.offset + slot.bytes) as usize);
            let mut launch = slot.meta.decode(&data[from..to])?;
            launch.graph = Some(plan.graph().to_owned());
            launch.step = Some(si);
            launch.bucket = Some(values.clone());
            launch.manifest_digest = Some(plan.manifest_digest().to_owned());
            out.push(launch);
        }
        Ok(out)
    }

    /// Note that the execution of bucket `bucket` recorded probes (its records are the probe buffer's now).
    fn recorded(&self, bucket: usize) {
        if let Some(region) = &self.inner.probes {
            *region.last.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(bucket);
        }
    }

    /// The plan.
    pub fn plan(&self) -> &LaunchPlan {
        &self.inner.plan
    }

    /// The context the plan is instantiated in: a launch is on a stream of it.
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.inner.arena.context
    }

    /// The stream the arena was allocated on (and is freed on).
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.inner.arena.home
    }

    /// The bytes of the arena the run uses: the plan's `arena_bytes`, or the bytes of the [`SharedArena`] it was instantiated on.
    pub fn arena_bytes(&self) -> u64 {
        self.inner.arena.bytes
    }

    /// The [`SharedArena`] the run was instantiated on ([`LaunchPlan::instantiate_in`]), or `None` when it has an arena of its own.
    pub fn shared_arena(&self) -> Option<SharedArena> {
        self.inner.arena.shared().then(|| SharedArena { core: Arc::clone(&self.inner.arena) })
    }

    /// The bucket combinations the run was instantiated for.
    pub fn buckets(&self) -> Vec<&[(String, u64)]> {
        self.inner.buckets.iter().map(|b| self.inner.plan.buckets()[b.index].values.as_slice()).collect()
    }

    fn check_stream(&self, stream: &CudaStream) -> Result<()> {
        if **stream.context() != *self.inner.arena.context {
            return Err(Error::Launch(format!(
                "the stream is in another CUDA context than the one the plan of graph '{}' is instantiated in: use a stream of that context",
                self.inner.plan.graph()
            )));
        }
        Ok(())
    }

    /// Bind a call: the externals by name, the device scalars by name, the dimensions and the bucket, the address of every buffer. Every check
    /// of an external is made here (and none of a step): see [`PlanRun::launch`].
    fn bind(&self, externals: &[(&str, TensorArg<'_>)], devscalars: &[(&str, DevScalar)]) -> Result<Bound> {
        let inner = &*self.inner;
        let plan = &inner.plan;
        let buffers = plan.buffers();
        let graph = plan.graph();
        let list = |keep: &dyn Fn(BufferRole) -> bool| -> String {
            buffers
                .iter()
                .filter(|b| keep(b.role))
                .map(|b| format!("{} ({})", b.name, b.role))
                .collect::<Vec<_>>()
                .join(", ")
        };
        // -- the names
        let mut given: Vec<Option<usize>> = vec![None; buffers.len()];
        for (k, (name, _)) in externals.iter().enumerate() {
            // a returned value by its name, or by out<i> (`LaunchPlan::output_buffer`)
            let index = inner
                .by_name
                .get(*name)
                .copied()
                .or_else(|| plan.output_buffer(name).and_then(|b| inner.by_name.get(b).copied()));
            match index {
                None => {
                    return Err(Error::Launch(format!(
                        "'{name}' is not a buffer of the plan of graph '{graph}'; its externals are {}",
                        list(&|r| r.is_external())
                    )));
                }
                Some(i) if buffers[i].role == BufferRole::Devscalar => {
                    return Err(Error::Launch(format!(
                        "'{name}' is a device scalar: give its value with the device scalars, not a tensor (its slot is in the arena)"
                    )));
                }
                Some(i) if !buffers[i].role.is_external() => {
                    return Err(Error::Launch(format!(
                        "'{name}' is the {} '{name}' of the plan, which lives in its arena: a call gives the externals only ({})",
                        buffers[i].role,
                        list(&|r| r.is_external())
                    )));
                }
                Some(i) if given[i].is_some() => {
                    return Err(Error::Launch(format!("the external '{name}' is given twice")));
                }
                Some(i) => given[i] = Some(k),
            }
        }
        if let Some(missing) = (0..buffers.len()).find(|i| buffers[*i].role.is_external() && given[*i].is_none()) {
            return Err(Error::Launch(format!(
                "the external '{}' ({}) of graph '{graph}' is missing: a call gives every one of {}",
                buffers[missing].name,
                buffers[missing].role,
                list(&|r| r.is_external())
            )));
        }
        let mut values: Vec<Option<DevScalar>> = vec![None; buffers.len()];
        for (name, value) in devscalars {
            match inner.by_name.get(*name).copied() {
                Some(i) if buffers[i].role == BufferRole::Devscalar => {
                    if values[i].is_some() {
                        return Err(Error::Launch(format!("the device scalar '{name}' is given twice")));
                    }
                    values[i] = Some(*value);
                }
                _ => {
                    return Err(Error::Launch(format!(
                        "'{name}' is not a device scalar of the plan of graph '{graph}'; its device scalars are [{}]",
                        list(&|r| r == BufferRole::Devscalar)
                    )));
                }
            }
        }
        let mut slots = Vec::new();
        for (i, b) in buffers.iter().enumerate().filter(|(_, b)| b.role == BufferRole::Devscalar) {
            let Some(value) = values[i] else {
                return Err(Error::Launch(format!(
                    "the device scalar '{}' of graph '{graph}' has no value: a call gives every one of [{}]",
                    b.name,
                    list(&|r| r == BufferRole::Devscalar)
                )));
            };
            let offset = b.offset.expect("a device scalar lives in the arena");
            slots.push(Slot { name: b.name.clone(), offset, dtype: b.dtype, bytes: value.encode(b.dtype, &b.name)? });
        }

        // -- each external on its own: device, context, dtype, rank, density, and that the plan may write it
        let tensor = |i: usize| &externals[given[i].expect("checked above")].1;
        for (i, b) in buffers.iter().enumerate().filter(|(_, b)| b.role.is_external()) {
            self.check_external(b, tensor(i))?;
        }

        // -- the dimensions, bound from the shapes of the parameters (as a single launch binds them), and the bucket
        let mut dims: Vec<Option<i128>> = vec![None; inner.syms.len()];
        let mut pending: Vec<(usize, usize, i64)> = Vec::new();
        for (i, b) in buffers.iter().enumerate().filter(|(_, b)| b.role.is_parameter()) {
            for (axis, size) in tensor(i).shape.iter().enumerate() {
                let actual = i64::try_from(*size).map_err(|_| {
                    Error::precondition(PreconditionKind::Shape, Some(&b.name), "a size does not fit 64 bits")
                })?;
                pending.push((i, axis, actual));
            }
        }
        // a carried buffer the plan reads before it writes it: the shape the arena's carried buffer was last written with (an execution in between
        // that leaves another shape is refused under the arena's lock, before anything is enqueued)
        if !inner.carried_reads.is_empty() {
            let state = inner.lock_arena();
            for &i in &inner.carried_reads {
                if let Some(shape) = state.carried.get(&buffers[i].name).filter(|s| s.len() == inner.patterns[i].len())
                {
                    for (axis, size) in shape.iter().enumerate() {
                        pending.push((i, axis, *size as i64));
                    }
                }
            }
        }
        loop {
            let mut progress = false;
            let mut rest = Vec::with_capacity(pending.len());
            for (i, axis, actual) in pending {
                let pattern = &inner.patterns[i][axis];
                let solved = match pattern.expr.static_value() {
                    // an expression that folds to a constant (`4`, `M - M + 4`) is checked as one
                    Some(expected) if expected == i128::from(actual) => Ok(Solved::Checked),
                    Some(expected) => Err(Unsolvable::Mismatch { expected }),
                    None => pattern.solve_from(i128::from(actual), &dims, 1),
                };
                match solved {
                    Ok(Solved::Checked) => progress = true,
                    Ok(Solved::Bound(var, value)) => {
                        dims[var] = Some(value);
                        progress = true;
                    }
                    Ok(Solved::Stuck) => rest.push((i, axis, actual)),
                    Err(e) => return Err(self.unsolvable(i, axis, actual, e)),
                }
            }
            pending = rest;
            if pending.is_empty() || !progress {
                break;
            }
        }
        let mut chosen: Vec<(&str, u64)> = Vec::with_capacity(plan.dims().len());
        for (d, (name, allowed)) in plan.dims().iter().enumerate() {
            let Some(value) = dims[d] else {
                return Err(Error::precondition(
                    PreconditionKind::Bucket,
                    Some(name),
                    format!("the dimension {name} of graph '{graph}' is not determined by the externals"),
                ));
            };
            let Some(bucket) = u64::try_from(value).ok().filter(|v| *v >= 1 && allowed.contains(v)) else {
                return Err(Error::precondition(
                    PreconditionKind::Bucket,
                    Some(name),
                    format!(
                        "dimension {name} is {value}, which is not one of the buckets {allowed:?} of the plan of graph '{graph}'; a bucketed \
                         dimension must equal a bucket exactly (there is no padding: pad or slice in the host)"
                    ),
                ));
            };
            chosen.push((name.as_str(), bucket));
        }
        let Some(index) = plan.bucket_index(&chosen) else {
            let owned: Vec<(String, u64)> = chosen.iter().map(|(n, v)| ((*n).to_owned(), *v)).collect();
            let all: Vec<String> = plan.buckets().iter().map(|b| describe_values(&b.values)).collect();
            return Err(Error::precondition(
                PreconditionKind::Bucket,
                chosen.first().map(|(n, _)| *n),
                format!(
                    "the combination {} is not one of the buckets of the plan of graph '{graph}' (its buckets are {})",
                    describe_values(&owned),
                    all.join(", ")
                ),
            ));
        };
        let Some(bucket) = inner.buckets.iter().position(|b| b.index == index) else {
            let have: Vec<String> =
                inner.buckets.iter().map(|b| describe_values(&plan.buckets()[b.index].values)).collect();
            return Err(Error::precondition(
                PreconditionKind::Bucket,
                chosen.first().map(|(n, _)| *n),
                format!(
                    "the externals select the bucket {} of graph '{graph}', but this run was instantiated for {} only: instantiate the plan for it \
                     (LaunchPlan::instantiate, or instantiate_all)",
                    describe_values(&plan.buckets()[index].values),
                    have.join(", ")
                ),
            ));
        };
        let shapes = &plan.buckets()[index].shapes;

        // -- every external has its shape at the bucket; none overlaps the arena, and none that is written overlaps another
        let arena = inner.arena.range();
        let mut ranges: Vec<(usize, u128, u128)> = Vec::new();
        for (i, b) in buffers.iter().enumerate().filter(|(_, b)| b.role.is_external()) {
            let t = tensor(i);
            if t.shape() != shapes[i].as_slice() {
                return Err(Error::precondition(
                    PreconditionKind::Shape,
                    Some(&b.name),
                    format!(
                        "the external '{}' has shape {:?}, but at {} the plan has {:?}",
                        b.name,
                        t.shape(),
                        describe_values(&plan.buckets()[index].values),
                        shapes[i]
                    ),
                ));
            }
            let bytes = shapes[i].iter().fold(1u128, |acc, d| acc.saturating_mul(*d as u128)) * b.dtype.size() as u128;
            let (lo, hi) = (u128::from(t.ptr), u128::from(t.ptr) + bytes);
            if inner.arena.bytes > 0 && lo < arena.1 && arena.0 < hi {
                return Err(Error::precondition(
                    PreconditionKind::Alias,
                    Some(&b.name),
                    format!(
                        "'{}' overlaps the arena of the plan (the memory the plan keeps its intermediates, device scalars and workspace in): a \
                         tensor of the caller must not be in it{}",
                        b.name,
                        inner.arena.shared_note()
                    ),
                ));
            }
            ranges.push((i, lo, hi));
        }
        for &(w, lo, hi) in ranges.iter().filter(|(i, _, _)| buffers[*i].role.is_writable()) {
            if let Some(&(other, _, _)) = ranges.iter().find(|(o, olo, ohi)| *o != w && lo < *ohi && *olo < hi) {
                return Err(Error::precondition(
                    PreconditionKind::Alias,
                    Some(&buffers[w].name),
                    format!(
                        "'{}' is written by the plan but overlaps '{}': the tensors of a plan must not alias when one of them is written",
                        buffers[w].name, buffers[other].name
                    ),
                ));
            }
        }
        let bases = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| match (b.offset, b.role) {
                (Some(offset), _) => inner.arena.addr + offset,
                (None, BufferRole::Carried) => {
                    inner.arena.addr
                        + inner.arena.carried.offset(&b.name).expect("the arena has every carried buffer of the plan")
                }
                (None, _) => tensor(i).ptr,
            })
            .collect();
        Ok(Bound { bucket, bases, slots })
    }

    /// One external on its own: on the plan's device and in its context, of its buffer's dtype and rank, dense, and writable where the plan
    /// writes it.
    fn check_external(&self, b: &PlanBuffer, t: &TensorArg<'_>) -> Result<()> {
        let inner = &*self.inner;
        let name = b.name.as_str();
        if t.device != inner.arena.device
            || t.context
                .is_some_and(|c| !ffi::green::contexts_share_va(inner.arena.device, inner.arena.context.cu_ctx() as usize, c))
        {
            return Err(Error::precondition(
                PreconditionKind::Device,
                Some(name),
                format!(
                    "the external '{name}' is memory of device {} or of another CUDA context than the plan's (device {})",
                    t.device, inner.arena.device
                ),
            ));
        }
        if t.dtype != b.dtype {
            return Err(Error::precondition(
                PreconditionKind::Dtype,
                Some(name),
                format!("the external '{name}' has dtype {}, but the plan has {}", t.dtype.name(), b.dtype.name()),
            ));
        }
        if t.shape().len() != b.shape.len() {
            return Err(Error::precondition(
                PreconditionKind::Rank,
                Some(name),
                format!(
                    "the external '{name}' has rank {} (shape {:?}), but the plan has rank {} ({})",
                    t.shape().len(),
                    t.shape(),
                    b.shape.len(),
                    b.shape.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ")
                ),
            ));
        }
        if let Some(strides) = t.strides()
            && !dense(t.shape(), strides)
        {
            return Err(Error::precondition(
                PreconditionKind::Contiguous,
                Some(name),
                format!(
                    "the external '{name}' is not contiguous (shape {:?}, strides {strides:?}): a tensor of a plan is dense and row-major",
                    t.shape()
                ),
            ));
        }
        if b.role.is_writable() && t.access == Access::In {
            return Err(Error::precondition(
                PreconditionKind::Access,
                Some(name),
                format!(
                    "the external '{name}' is a read-only tensor, but the plan writes it ({}): give a TensorMut",
                    b.role
                ),
            ));
        }
        Ok(())
    }

    /// Bind the weights of the plan once: the returned [`WeightedRun`] launches and captures the plan with them, and takes the other externals
    /// (the inputs, the `inout` tensors and the outputs) and the device scalars at every call. Python: `tilefish.runtime.bind_weights`.
    ///
    /// The plan must declare its roles ([`LaunchPlan::roles_declared`]: the graph says which parameters are inputs and which weights; a plan whose
    /// roles were chosen from the shapes is refused, since a fully static graph labels its inputs weights). `weights` gives a tensor for every
    /// buffer of role `weight` and for nothing else, each read-only (a `TensorRef`: a weight is never written), and is checked now as an
    /// external is (device and context, dtype, rank, density, and the static sizes of its shape); what depends on the bucket (a dimension a
    /// weight's shape mentions, the overlaps) is checked at every launch, with everything else. The weights are borrowed for `'w`, so their
    /// memory outlives every launch and capture made through the [`WeightedRun`].
    pub fn bind_weights<'w>(&self, weights: Vec<(&str, TensorArg<'w>)>) -> Result<WeightedRun<'w>> {
        let inner = &*self.inner;
        let plan = &inner.plan;
        let graph = plan.graph();
        if !plan.roles_declared() {
            return Err(Error::Launch(format!(
                "the plan of graph '{graph}' does not declare which parameters are weights (its roles were chosen from the shapes, and a fully \
                 static graph labels its inputs weights): declare them with @tilefish.graph(inputs=..., weights=...) and export it again"
            )));
        }
        let buffers = plan.buffers();
        let all: Vec<&str> = plan.weights().collect();
        let mut given: Vec<Option<TensorArg<'w>>> = (0..buffers.len()).map(|_| None).collect();
        for (name, t) in weights {
            let Some(i) = inner.by_name.get(name).copied().filter(|i| buffers[*i].role == BufferRole::Weight) else {
                return Err(Error::Launch(format!(
                    "'{name}' is not a weight of the plan of graph '{graph}'; its weights are {all:?}"
                )));
            };
            let b = &buffers[i];
            if given[i].is_some() {
                return Err(Error::Launch(format!("the weight '{name}' is given twice")));
            }
            if t.access != Access::In {
                return Err(Error::precondition(
                    PreconditionKind::Access,
                    Some(name),
                    format!(
                        "the weight '{name}' is given as a tensor the plan may write: a weight is only read, give a TensorRef"
                    ),
                ));
            }
            self.check_external(b, &t)?;
            for (axis, (want, size)) in b.shape.iter().zip(t.shape()).enumerate() {
                if let ShapeDim::Static(n) = want
                    && *n != *size as u64
                {
                    return Err(Error::precondition(
                        PreconditionKind::StaticSize,
                        Some(name),
                        format!("the weight '{name}' has size {size} on axis {axis}, but the plan has {n} there"),
                    ));
                }
            }
            given[i] = Some(t);
        }
        if let Some(missing) = all.iter().find(|n| inner.by_name.get(**n).is_none_or(|i| given[*i].is_none())) {
            return Err(Error::Launch(format!(
                "the weight '{missing}' of graph '{graph}' is missing: bind_weights takes every one of {all:?}"
            )));
        }
        let weights = buffers
            .iter()
            .zip(given)
            .filter_map(|(b, t)| {
                t.map(|t| (b.name.clone(), t.into_read_only().expect("a weight is a read-only tensor")))
            })
            .collect();
        Ok(WeightedRun { run: self.clone(), weights })
    }

    fn unsolvable(&self, buffer: usize, axis: usize, actual: i64, e: Unsolvable) -> Error {
        let b = &self.inner.plan.buffers()[buffer];
        let pattern = &self.inner.patterns[buffer][axis];
        let head = if b.role == BufferRole::Carried {
            format!("the carried buffer '{}' was written with size {actual} on axis {axis}", b.name)
        } else {
            format!("the external '{}' has size {actual} on axis {axis}", b.name)
        };
        let name = Some(b.name.as_str());
        match e {
            Unsolvable::Mismatch { expected } if pattern.is_static => Error::precondition(
                PreconditionKind::StaticSize,
                name,
                format!("{head}, but the plan has {expected} there"),
            ),
            Unsolvable::Mismatch { expected } => Error::precondition(
                PreconditionKind::Shape,
                name,
                format!("{head}, but the plan has {} = {expected} there", pattern.text),
            ),
            Unsolvable::NotWhole { var, target, coefficient } => Error::precondition(
                PreconditionKind::Shape,
                name,
                format!(
                    "{head}, which cannot be {} (it would need {} = {target}/{coefficient})",
                    pattern.text,
                    self.inner.syms.name(var)
                ),
            ),
            Unsolvable::NotPositive { var, value } => Error::precondition(
                PreconditionKind::Shape,
                name,
                format!(
                    "{head}, which cannot be {} (it would need {} = {value})",
                    pattern.text,
                    self.inner.syms.name(var)
                ),
            ),
            Unsolvable::Eval(message) => Error::Launch(format!("{head}: {message}")),
        }
    }

    /// Validate every step of bucket `bucket` against synthetic addresses during instantiation without calling
    /// `cuTensorMapEncodeTiled` (every precondition, grid limit, workspace requirement, and TMA parameter is still checked).
    fn ready_for_validation(&self, bucket: usize, bases: &[u64]) -> Result<Vec<Ready<'_>>> {
        let steps = self.inner.buckets[bucket].steps.len();
        (0..steps).map(|si| self.ready_step_inner(bucket, si, bases, false)).collect()
    }

    /// Every step of the bound bucket checked with the addresses of the call, as a single launch is checked: the grid and the parameters of
    /// each kernel, the addresses of each GEMM. A refusal is the step's, and nothing is launched.
    fn ready(&self, bound: &Bound) -> Result<Vec<Ready<'_>>> {
        let steps = self.inner.buckets[bound.bucket].steps.len();
        let mut ready: Vec<Ready<'_>> =
            (0..steps).map(|si| self.ready_step(bound.bucket, si, &bound.bases)).collect::<Result<_>>()?;
        if let Some(region) = &self.inner.probes {
            // an instrumented step of an instantiation with probes: its region of the probe buffer is its profile scratch (the last slot)
            for (r, slot) in ready.iter_mut().zip(&region.layouts[bound.bucket]) {
                if let (Ready::Kernel(_, prepared), Some(slot)) = (r, slot) {
                    let at = prepared.count - 1;
                    prepared.values[at] = region.addr + slot.offset;
                }
            }
        }
        Ok(ready)
    }

    /// Step `si` of the instantiated bucket `bucket` checked with the addresses `bases` (one per buffer), as a single launch is checked.
    fn ready_step(&self, bucket: usize, si: usize, bases: &[u64]) -> Result<Ready<'_>> {
        self.ready_step_inner(bucket, si, bases, true)
    }

    fn ready_step_inner(&self, bucket: usize, si: usize, bases: &[u64], encode_maps: bool) -> Result<Ready<'_>> {
        let inner = &*self.inner;
        let plan = &inner.plan;
        let bucket = &inner.buckets[bucket];
        let combo = &plan.buckets()[bucket.index];
        let region_bytes =
            |i: usize| combo.shapes[i].iter().product::<usize>() as u64 * plan.buffers()[i].dtype.size() as u64;
        {
            let step = &bucket.steps[si];
            let stem = match step.op {
                Op::Copy => "copy",
                Op::Memset(_) => "memset",
                _ => step.stem.as_str(),
            };
            let what = || format!("step #{si} ({stem}) at {}", describe_values(&combo.values));
            let mut args: Vec<TensorArg<'_>> = Vec::with_capacity(step.args.len() + 1);
            for a in &step.args {
                let region = ffi::plan::check_region(bases[a.buffer], region_bytes(a.buffer), inner.arena.device);
                let arg = match &a.view {
                    Some((strides, offset)) => {
                        TensorArg::new_strided(region, &a.shape, strides, *offset, a.dtype, a.access)
                    }
                    None => TensorArg::new(region, &a.shape, a.dtype, a.access),
                };
                args.push(arg.map_err(|e| in_step(e, &what()))?);
            }
            Ok(match &step.op {
                Op::Kernel(kernel) => {
                    let given: Vec<(&str, i64)> = step.given.iter().map(|(n, v)| (n.as_str(), *v)).collect();
                    if let Some((w, shape)) = step.workspace.as_ref() {
                        // a kernel with a global scratch: the plan's workspace is its scratch (the steps run one after the other)
                        let region = ffi::plan::check_region(bases[*w], region_bytes(*w), inner.arena.device);
                        args.push(
                            TensorArg::new(region, shape, DType::U8, Access::InOut).map_err(|e| in_step(e, &what()))?,
                        );
                    }
                    let prepared = if encode_maps {
                        kernel.check_with(&args, &given)
                    } else {
                        kernel.check_without_maps(&args, &given)
                    };
                    Ready::Kernel(kernel, Box::new(prepared.map_err(|e| in_step(e, &what()))?))
                }
                Op::Gemm(gemm) => {
                    let (w, shape) = step.workspace.as_ref().expect("a library step has a workspace");
                    let region = ffi::plan::check_region(bases[*w], region_bytes(*w), inner.arena.device);
                    args.push(
                        TensorArg::new(region, shape, DType::U8, Access::InOut).map_err(|e| in_step(e, &what()))?,
                    );
                    Ready::Gemm(gemm, gemm.check_call(&args).map_err(|e| in_step(e, &what()))?)
                }
                Op::Conv(conv) => {
                    let (w, shape) = step.workspace.as_ref().expect("a library step has a workspace");
                    let region = ffi::plan::check_region(bases[*w], region_bytes(*w), inner.arena.device);
                    args.push(
                        TensorArg::new(region, shape, DType::U8, Access::InOut).map_err(|e| in_step(e, &what()))?,
                    );
                    Ready::Conv(conv, conv.check_call(&args).map_err(|e| in_step(e, &what()))?)
                }
                Op::Copy => {
                    // the dense bytes of src into dst: each was made a tensor of its region above (so it lies inside its buffer), and the
                    // reader checked that both are dense, of one dtype and one count; with the real addresses they must not overlap
                    let bytes = args[0].shape.iter().product::<usize>() * args[0].dtype.size();
                    let (src, dst) = (args[0].ptr, args[1].ptr);
                    if src < dst + bytes as u64 && dst < src + bytes as u64 {
                        return Err(Error::precondition(
                            PreconditionKind::Alias,
                            Some("dst"),
                            format!("{}: the source and the destination of the copy overlap", what()),
                        ));
                    }
                    Ready::Copy { src, dst, bytes }
                }
                Op::Memset(zero) => {
                    // the dense bytes of dst set to zero: made a tensor of its region above (so it lies inside its buffer), dense by the reader
                    let bytes = args[0].shape.iter().product::<usize>() * args[0].dtype.size();
                    Ready::Memset { dst: args[0].ptr, bytes, zero: zero.as_deref() }
                }
            })
        }
    }

    /// Launch step `step` of the bucket `bucket` (one value per dimension) on the caller's tensors: the binary of the step's entry in the plan's
    /// verified manifest (what the pin of the plan pins) and the binding the plan says, each argument the buffer and the view the step names,
    /// made of the tensor given for that buffer. A single-op replay under the plan's pin (Python: `tilefish.runtime.run_step`).
    ///
    /// `buffers` gives a tensor for every buffer the step binds, by name (a returned value also as `out<i>`), and nothing else: of the buffer's
    /// dtype and its shape at the bucket (a device scalar: one element), dense, on the plan's device and context, a `TensorMut` for a buffer the
    /// step writes. A GEMM's workspace is the plan's arena. Every check of the step is made with these addresses before the launch, and the
    /// tensors must not overlap the arena, nor each other where the step writes one. The launch is ordered as [`PlanRun::launch`] is.
    pub fn launch_step(
        &self,
        stream: &Arc<CudaStream>,
        bucket: &[(&str, u64)],
        step: usize,
        buffers: &mut [(&str, TensorArg<'_>)],
    ) -> Result<()> {
        self.check_stream(stream)?;
        let inner = &*self.inner;
        let plan = &inner.plan;
        let all = plan.buffers();
        let graph = plan.graph();
        let Some(index) = plan.bucket_index(bucket) else {
            return Err(Error::precondition(
                PreconditionKind::Bucket,
                None,
                format!("the plan of graph '{graph}' has no bucket {bucket:?}"),
            ));
        };
        let Some(b) = inner.buckets.iter().position(|r| r.index == index) else {
            return Err(Error::precondition(
                PreconditionKind::Bucket,
                None,
                format!("this run of the plan of graph '{graph}' was not instantiated for the bucket {bucket:?}"),
            ));
        };
        let run = &inner.buckets[b];
        let Some(st) = run.steps.get(step) else {
            return Err(Error::Launch(format!("the bucket has {} steps, not a step #{step}", run.steps.len())));
        };
        let shapes = &plan.buckets()[index].shapes;
        let mut given: Vec<Option<usize>> = vec![None; all.len()];
        for (k, (name, _)) in buffers.iter().enumerate() {
            let i = inner
                .by_name
                .get(*name)
                .copied()
                .or_else(|| plan.output_buffer(name).and_then(|o| inner.by_name.get(o).copied()))
                .filter(|i| all[*i].role != BufferRole::Workspace)
                .ok_or_else(|| {
                    Error::Launch(format!(
                        "'{name}' is not a buffer of the plan of graph '{graph}' (the workspace is the plan's own)"
                    ))
                })?;
            if given[i].replace(k).is_some() {
                return Err(Error::Launch(format!("the buffer '{}' is given twice", all[i].name)));
            }
        }
        let needed: Vec<usize> = st.args.iter().map(|a| a.buffer).collect();
        if let Some(missing) = needed.iter().find(|i| given[**i].is_none()) {
            return Err(Error::Launch(format!(
                "step #{step} binds the buffer '{}', which is not given",
                all[*missing].name
            )));
        }
        if let Some(extra) = (0..all.len()).find(|i| given[*i].is_some() && !needed.contains(i)) {
            return Err(Error::Launch(format!("step #{step} does not bind the buffer '{}'", all[extra].name)));
        }
        let mut bases = vec![0u64; all.len()];
        let mut ranges: Vec<(usize, u128, u128)> = Vec::new();
        for (i, k) in given.iter().enumerate().filter_map(|(i, k)| k.map(|k| (i, k))) {
            let (t, buf) = (&buffers[k].1, &all[i]);
            let name = buf.name.as_str();
            let refuse =
                |kind, why: String| Err(Error::precondition(kind, Some(name), format!("the buffer '{name}': {why}")));
            if t.device != inner.arena.device
            || t.context
                .is_some_and(|c| !ffi::green::contexts_share_va(inner.arena.device, inner.arena.context.cu_ctx() as usize, c))
        {
                return refuse(
                    PreconditionKind::Device,
                    "its tensor is not memory of the plan's device and context".to_owned(),
                );
            }
            if t.dtype != buf.dtype {
                return refuse(
                    PreconditionKind::Dtype,
                    format!("its tensor is {}, the buffer {}", t.dtype.name(), buf.dtype.name()),
                );
            }
            let scalar = buf.role == BufferRole::Devscalar && t.shape().iter().product::<usize>() == 1;
            if t.shape() != shapes[i].as_slice() && !scalar {
                return refuse(
                    PreconditionKind::Shape,
                    format!("its tensor has shape {:?}, the buffer at this bucket {:?}", t.shape(), shapes[i]),
                );
            }
            if t.strides().is_some_and(|s| !dense(t.shape(), s)) {
                return refuse(PreconditionKind::Contiguous, "its tensor is not contiguous".to_owned());
            }
            if st.written.contains(&i) && t.access == Access::In {
                return refuse(
                    PreconditionKind::Access,
                    "the step writes it, but its tensor is read-only: give a TensorMut".to_owned(),
                );
            }
            let bytes =
                shapes[i].iter().fold(1u128, |acc, d| acc.saturating_mul(*d as u128)) * buf.dtype.size() as u128;
            let (lo, hi) = (u128::from(t.ptr), u128::from(t.ptr) + bytes);
            let arena = inner.arena.range();
            if inner.arena.bytes > 0 && lo < arena.1 && arena.0 < hi {
                return refuse(
                    PreconditionKind::Alias,
                    format!("its tensor overlaps the arena of the plan{}", inner.arena.shared_note()),
                );
            }
            if let Some(&(o, _, _)) = ranges
                .iter()
                .find(|(o, olo, ohi)| lo < *ohi && *olo < hi && (st.written.contains(&i) || st.written.contains(o)))
            {
                return refuse(
                    PreconditionKind::Alias,
                    format!("its tensor overlaps the one of '{}', and the step writes one", all[o].name),
                );
            }
            ranges.push((i, lo, hi));
            bases[i] = t.ptr;
        }
        if let Some((w, _)) = st.workspace {
            bases[w] = inner.arena.addr + all[w].offset.expect("the workspace is in the arena");
        }
        let ready = [self.ready_step(b, step, &bases)?];
        let region = (inner.arena.addr, inner.arena.bytes);
        let mut arena = inner.lock_arena();
        let launched = {
            let mut tensors: Vec<TensorArg<'_>> = buffers.iter_mut().map(|(_, t)| t.reborrow()).collect();
            execute(&mut arena, region, stream, &mut tensors, &[], |stream| ffi::plan::enqueue_steps(stream, &ready))
        };
        // a step's workspace may lie over the device-scalar slots of another plan of a shared arena: the next replay of a graph writes its
        // slots again
        arena.slots_of = 0;
        launched
    }

    /// Check a call as [`PlanRun::launch`] does, and launch nothing.
    pub fn check(&self, externals: &[(&str, TensorArg<'_>)], devscalars: &[(&str, DevScalar)]) -> Result<()> {
        let bound = self.bind(externals, devscalars)?;
        self.ready(&bound)?;
        self.check_carried(&self.inner.lock_arena(), bound.bucket)
    }

    /// Refuse an execution of the instantiated bucket `bucket` (under the arena's lock, before anything is enqueued) that reads a carried buffer
    /// the executions issued before it on the arena have not left in the shape it reads.
    fn check_carried(&self, arena: &Arena, bucket: usize) -> Result<()> {
        let inner = &*self.inner;
        let shapes = &inner.plan.buckets()[inner.buckets[bucket].index].shapes;
        for &i in &inner.carried_reads {
            let name = &inner.plan.buffers()[i].name;
            let want = &shapes[i];
            match arena.carried.get(name) {
                Some(have) if have == want => {}
                have => {
                    let why = match have {
                        None => "no execution on this arena has written it (launch a plan that writes it first: one that stores into it, zeroes it \
                                 or updates it in place)"
                            .to_owned(),
                        Some(have) => format!("the execution on this arena that wrote it last left the shape {have:?}"),
                    };
                    return Err(Error::precondition(
                        PreconditionKind::Shape,
                        Some(name),
                        format!(
                            "the plan of graph '{}' reads the carried buffer '{name}' with the shape {want:?}, but {why}",
                            inner.plan.graph()
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    /// After an execution of the instantiated bucket `bucket` was enqueued (`done`) or failed: what the carried buffers it writes hold (its
    /// shapes; unknown after a failure).
    fn carried_written(&self, arena: &mut Arena, bucket: usize, done: bool) {
        let inner = &*self.inner;
        let shapes = &inner.plan.buckets()[inner.buckets[bucket].index].shapes;
        for &i in &inner.carried_writes {
            let name = inner.plan.buffers()[i].name.clone();
            if done {
                arena.carried.insert(name, shapes[i].clone());
            } else {
                arena.carried.remove(&name);
            }
        }
    }

    /// Run the plan on `stream`: the externals by name (`TensorRef` for a buffer the plan reads, `TensorMut` for one it writes: an `output` or
    /// an `inout`), a value for every device scalar.
    ///
    /// The checks, all before anything is enqueued (**a refusal launches nothing and writes nothing**, not even a device scalar): every external
    /// is given once and nothing else is; each is on the plan's device and in its context, has the dtype and the rank of its buffer, is dense,
    /// and may be written where the plan writes it; the dimensions are bound from the shapes of the parameters (`3*M` against 192 gives
    /// `M = 64`), every one is bound to one of its buckets, and the bucket is one the run was instantiated for; every external has its buffer's
    /// shape at the bucket, none overlaps the arena, and none that is written overlaps another; and every step is checked with the real
    /// addresses as a single launch of its entry is. Then the device scalars are written into their slots, on `stream`, and the steps are
    /// launched in order on `stream`: nothing is allocated.
    ///
    /// Ordering: as for [`Kernel::launch`], for every external made of a cudarc slice (cudarc's tracking on `stream`, the slice's own stream
    /// waiting for the end of the plan, a written slice's own stream waited for first), and for the arena, which every launch writes, by its
    /// order event: `stream` waits for the event's most recent record (unless that record was made on `stream`) and records it after the
    /// launch, so two launches of one run, or a launch and a replay, never overlap. A launch is refused while `stream`, or a stream an external
    /// is freed on, captures a CUDA graph ([`PlanRun::capture`] is how a plan is captured). An `Err` from a driver call may come after some
    /// steps were enqueued, as for a single launch.
    pub fn launch(
        &self,
        stream: &Arc<CudaStream>,
        externals: &mut [(&str, TensorArg<'_>)],
        devscalars: &[(&str, DevScalar)],
    ) -> Result<()> {
        self.launch_tapped(stream, externals, devscalars, &mut [])
    }

    /// [`PlanRun::launch`] with debug taps: each [`Tap`] copies a buffer of the plan (all of it, at the bucket) into the caller's tensor right after
    /// a step (`after`, or by default the last step of the bucket that writes the buffer), on the launch stream, before the next step may reuse the
    /// buffer's bytes. The intermediates of the very plan a product runs, with the plan and its digest unchanged (Python: `tilefish.run(...,
    /// taps=...)`). A tap is checked with everything else before anything is enqueued: a buffer of the plan (by name, or `out<i>`), not the
    /// workspace; a step of the bucket; a dense, writable tensor (a `TensorMut`) of the buffer's dtype and shape at the bucket, on the plan's device
    /// and context, that overlaps no external, no other tap and not the arena. Its memory is ordered as an external's that the plan writes.
    pub fn launch_tapped(
        &self,
        stream: &Arc<CudaStream>,
        externals: &mut [(&str, TensorArg<'_>)],
        devscalars: &[(&str, DevScalar)],
        taps: &mut [Tap<'_>],
    ) -> Result<()> {
        self.check_stream(stream)?;
        let bound = self.bind(externals, devscalars)?;
        let mut ready = self.ready(&bound)?;
        if !taps.is_empty() {
            let copies = self.resolve_taps(&bound, externals, taps)?;
            for (after, copy) in copies.into_iter().rev() {
                ready.insert(after + 1, copy); // from the last: an index is not moved by an insertion after it
            }
        }
        let region = (self.inner.arena.addr, self.inner.arena.bytes);
        let mut arena = self.inner.lock_arena();
        self.check_carried(&arena, bound.bucket)?;
        let launched = {
            let mut tensors: Vec<TensorArg<'_>> = externals.iter_mut().map(|(_, t)| t.reborrow()).collect();
            tensors.extend(taps.iter_mut().map(|t| t.into.reborrow()));
            execute(&mut arena, region, stream, &mut tensors, &bound.slots, |stream| {
                ffi::plan::enqueue_steps(stream, &ready)
            })
        };
        arena.slots_of = 0;
        self.carried_written(&mut arena, bound.bucket, launched.is_ok());
        if launched.is_ok() {
            self.recorded(bound.bucket);
        }
        launched
    }

    /// The copies of the taps of a launch, each with the index of the step it follows, in the order of the steps (see [`PlanRun::launch_tapped`]).
    fn resolve_taps(
        &self,
        bound: &Bound,
        externals: &[(&str, TensorArg<'_>)],
        taps: &[Tap<'_>],
    ) -> Result<Vec<(usize, Ready<'static>)>> {
        let inner = &*self.inner;
        let plan = &inner.plan;
        let buffers = plan.buffers();
        let bucket = &inner.buckets[bound.bucket];
        let combo = &plan.buckets()[bucket.index];
        let steps = bucket.steps.len();
        let elements = |shape: &[usize]| shape.iter().fold(1u128, |acc, d| acc.saturating_mul(*d as u128));
        let mut taken: Vec<(u128, u128, String)> = Vec::new();
        if inner.arena.bytes > 0 {
            let (start, end) = inner.arena.range();
            taken.push((start, end, format!("the arena of the plan{}", inner.arena.shared_note())));
        }
        for (name, t) in externals {
            let bytes = elements(t.shape()) * t.dtype.size() as u128;
            taken.push((u128::from(t.ptr), u128::from(t.ptr) + bytes, format!("the external '{name}'")));
        }
        let mut copies = Vec::with_capacity(taps.len());
        for tap in taps {
            let name = tap.buffer;
            let index = inner
                .by_name
                .get(name)
                .copied()
                .or_else(|| plan.output_buffer(name).and_then(|b| inner.by_name.get(b).copied()))
                .filter(|i| buffers[*i].role != BufferRole::Workspace);
            let Some(index) = index else {
                return Err(Error::Launch(format!(
                    "the tap '{name}' is not a buffer of the plan of graph '{}' (a tap is any buffer but the workspace, by name or out<i>)",
                    plan.graph()
                )));
            };
            let after = match tap.after {
                Some(step) => step,
                None => bucket.steps.iter().rposition(|s| s.written.contains(&index)).ok_or_else(|| {
                    Error::Launch(format!(
                        "the tap '{name}' names a buffer no step writes: give the step to copy it after"
                    ))
                })?,
            };
            if after >= steps {
                return Err(Error::Launch(format!(
                    "the tap '{name}' is to follow step {after}, but the bucket has {steps} steps"
                )));
            }
            let (t, b) = (&tap.into, &buffers[index]);
            let want = combo.shapes[index].as_slice();
            let refuse =
                |kind, why: String| Err(Error::precondition(kind, Some(name), format!("the tap '{name}': {why}")));
            if t.device != inner.arena.device
            || t.context
                .is_some_and(|c| !ffi::green::contexts_share_va(inner.arena.device, inner.arena.context.cu_ctx() as usize, c))
        {
                return refuse(
                    PreconditionKind::Device,
                    "its tensor is not memory of the plan's device and context".to_owned(),
                );
            }
            if t.dtype != b.dtype {
                return refuse(
                    PreconditionKind::Dtype,
                    format!("its tensor is {}, the buffer {}", t.dtype.name(), b.dtype.name()),
                );
            }
            if t.shape() != want {
                return refuse(
                    PreconditionKind::Shape,
                    format!("its tensor has shape {:?}, the buffer at this bucket {want:?}", t.shape()),
                );
            }
            if t.strides().is_some_and(|s| !dense(t.shape(), s)) {
                return refuse(PreconditionKind::Contiguous, "its tensor is not contiguous".to_owned());
            }
            if t.access == Access::In {
                return refuse(PreconditionKind::Access, "its tensor is read-only: give a TensorMut".to_owned());
            }
            let bytes = elements(want) * b.dtype.size() as u128;
            let (lo, hi) = (u128::from(t.ptr), u128::from(t.ptr) + bytes);
            if let Some((_, _, what)) = taken.iter().find(|(olo, ohi, _)| lo < *ohi && *olo < hi) {
                return refuse(PreconditionKind::Alias, format!("its tensor overlaps {what}"));
            }
            taken.push((lo, hi, format!("the tap '{name}'")));
            let bytes = usize::try_from(bytes)
                .map_err(|_| Error::Launch(format!("the tap '{name}' does not fit the address space")))?;
            copies.push((after, Ready::Copy { src: bound.bases[index], dst: t.ptr, bytes }));
        }
        copies.sort_by_key(|(after, _)| *after); // stable: taps after one step in the order given
        Ok(copies)
    }

    /// Capture the plan in a CUDA graph on `stream`, for the bucket the externals select: the returned [`CapturedPlan`] holds the graph and this
    /// instantiation (its arena), and **borrows the externals for `'ext`**, so the graph cannot be replayed after any memory it captured is
    /// gone: a slice an external is made of cannot be dropped, or moved, while the `CapturedPlan` lives.
    ///
    /// Everything [`PlanRun::launch`] checks is checked first (a refusal captures nothing); then the steps are captured on `stream`
    /// (`CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`), which must not be capturing already. Nothing runs, and nothing is allocated: the workspace and
    /// the device scalars are in the arena, every function and handle was loaded when the plan was instantiated. `devscalars` are the values the
    /// first replay reads (see [`CapturedPlan::set_devscalar`]). The capture begins under the arena's lock, so a launch or a replay of the arena
    /// on `stream` from another thread is refused (its stream captures) rather than captured into the graph; the rest of the capture does not
    /// hold the lock, since no execution enqueues anything on another stream than its own and its externals' (launches and replays on other
    /// streams go on meanwhile, and plans of a shared arena may be captured from several threads at once, each on a stream of its own).
    pub fn capture<'ext>(
        &self,
        stream: &Arc<CudaStream>,
        externals: Vec<(&str, TensorArg<'ext>)>,
        devscalars: &[(&str, DevScalar)],
    ) -> Result<CapturedPlan<'ext>> {
        self.capture_tapped(stream, externals, devscalars, Vec::new())
    }

    /// [`PlanRun::capture`] with debug taps (see [`PlanRun::launch_tapped`]): each tap's copy is a memcpy node of the graph, right after its step, so
    /// every replay copies the buffer into the tap's tensor again (Python: `tilefish.capture(..., taps=...)`). The taps are checked with everything
    /// else before the capture, and the [`CapturedPlan`] borrows their tensors for `'ext`, as it borrows the externals; [`CapturedPlan::tap`] is
    /// the memory of one, to read after a replay.
    pub fn capture_tapped<'ext>(
        &self,
        stream: &Arc<CudaStream>,
        externals: Vec<(&str, TensorArg<'ext>)>,
        devscalars: &[(&str, DevScalar)],
        taps: Vec<Tap<'ext>>,
    ) -> Result<CapturedPlan<'ext>> {
        self.check_stream(stream)?;
        ffi::refuse_per_thread(stream, externals.iter().map(|(_, t)| t).chain(taps.iter().map(|t| &t.into)))?;
        let status = stream.capture_status().map_err(Error::driver("cuStreamIsCapturing"))?;
        if status != CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
            return Err(Error::Launch(
                "the stream is capturing a CUDA graph already: a plan is captured on a stream that is not".to_owned(),
            ));
        }
        let bound = self.bind(&externals, devscalars)?;
        let mut ready = self.ready(&bound)?;
        if !taps.is_empty() {
            for (after, copy) in self.resolve_taps(&bound, &externals, &taps)?.into_iter().rev() {
                ready.insert(after + 1, copy); // from the last: an index is not moved by an insertion after it
            }
        }
        // The capture begins under the arena's lock: an execution on the arena takes the lock and is refused while its stream (or a stream an
        // external of it is freed on) captures (`ffi::ordered`), so one that comes after the beginning sees this stream capturing and is
        // refused, and one that came before was enqueued before it: no execution on the arena is enqueued into this capture. Nothing else of an
        // execution touches this stream (an execution enqueues on its own stream and on the streams its externals are freed on, never on the
        // arena's), so the lock is not held for the rest of the capture, and captures on other streams, from other threads, of any plans of the
        // arena run at the same time (a plan set's start-up).
        {
            let _arena = self.inner.lock_arena();
            stream
                .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                .map_err(Error::driver("cuStreamBeginCapture"))?;
        }
        let enqueued = ffi::plan::enqueue_steps(stream, &ready);
        // the capture is ended whatever happened, so that the stream is usable again (a graph of a failed capture is dropped)
        let ended = stream.end_capture(CUgraphInstantiate_flags(0)).map_err(Error::driver("cuStreamEndCapture"));
        enqueued?;
        let graph = ended?.ok_or_else(|| Error::Launch("the capture made no graph".to_owned()))?;
        drop(ready);
        let id = self.inner.arena.captures.fetch_add(1, Ordering::Relaxed) + 1;
        Ok(CapturedPlan {
            graph: ffi::plan::SendGraph(graph),
            captured_on: Arc::clone(stream),
            run: self.clone(),
            bucket: bound.bucket,
            externals: externals.into_iter().map(|(n, t)| (n.to_owned(), t)).collect(),
            taps: taps.into_iter().map(|t| (t.buffer.to_owned(), t.after, t.into)).collect(),
            slots: bound.slots,
            id,
            current: false,
        })
    }
}

/// A launch plan instantiated on a device with its **weights bound once** ([`PlanRun::bind_weights`]): every launch and capture takes the other
/// externals (inputs, `inout` tensors, outputs) and the device scalars only, and is otherwise exactly [`PlanRun::launch`] (and
/// [`PlanRun::capture`]) given the weights too: the same checks, the same order with every other run of the instantiation.
///
/// It borrows the weights for `'w` (a capture made through it borrows them for its own lifetime), and holds the instantiation.
pub struct WeightedRun<'w> {
    run: PlanRun,
    weights: Vec<(String, ReadTensorArg<'w>)>,
}

impl std::fmt::Debug for WeightedRun<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WeightedRun")
            .field("graph", &self.run.inner.plan.graph())
            .field("weights", &self.weights.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

impl<'w> WeightedRun<'w> {
    /// The instantiation.
    pub fn run(&self) -> &PlanRun {
        &self.run
    }

    /// The names of the weights bound, in the order of the plan.
    pub fn weights(&self) -> impl Iterator<Item = &str> {
        self.weights.iter().map(|(n, _)| n.as_str())
    }

    fn refuse_weights<'a>(&self, names: impl IntoIterator<Item = &'a str>) -> Result<()> {
        for name in names {
            if self.weights.iter().any(|(n, _)| n == name) {
                return Err(Error::Launch(format!(
                    "'{name}' is a weight of the plan, bound once by bind_weights: a launch gives the other externals only"
                )));
            }
        }
        Ok(())
    }

    fn shared(&self) -> impl Iterator<Item = (&str, TensorArg<'_>)> {
        self.weights.iter().map(|(n, t)| (n.as_str(), t.share()))
    }

    /// Check a call as [`WeightedRun::launch`] does, and launch nothing.
    pub fn check(&self, externals: &[(&str, TensorArg<'_>)], devscalars: &[(&str, DevScalar)]) -> Result<()> {
        self.refuse_weights(externals.iter().map(|(n, _)| *n))?;
        let mut all: Vec<(&str, TensorArg<'_>)> = self.weights.iter().map(|(n, t)| (n.as_str(), t.facts())).collect();
        all.extend(externals.iter().map(|(n, t)| (*n, t.facts())));
        self.run.check(&all, devscalars)
    }

    /// [`PlanRun::launch`] with the weights bound: `externals` are the inputs, the `inout` tensors and the outputs, by name.
    pub fn launch(
        &self,
        stream: &Arc<CudaStream>,
        externals: &mut [(&str, TensorArg<'_>)],
        devscalars: &[(&str, DevScalar)],
    ) -> Result<()> {
        self.launch_tapped(stream, externals, devscalars, &mut [])
    }

    /// [`PlanRun::launch_tapped`] with the weights bound.
    pub fn launch_tapped(
        &self,
        stream: &Arc<CudaStream>,
        externals: &mut [(&str, TensorArg<'_>)],
        devscalars: &[(&str, DevScalar)],
        taps: &mut [Tap<'_>],
    ) -> Result<()> {
        self.refuse_weights(externals.iter().map(|(n, _)| *n))?;
        let mut all: Vec<(&str, TensorArg<'_>)> = self.shared().collect();
        all.extend(externals.iter_mut().map(|(n, t)| (*n, t.reborrow())));
        self.run.launch_tapped(stream, &mut all, devscalars, taps)
    }

    /// [`PlanRun::capture`] with the weights bound: the [`CapturedPlan`] keeps the weights alive for `'ext` (where `'w: 'ext`, so a
    /// `WeightedRun<'static>` from [`crate::WeightArena::bind`] can capture without borrowing itself).
    pub fn capture<'ext>(
        &self,
        stream: &Arc<CudaStream>,
        externals: Vec<(&str, TensorArg<'ext>)>,
        devscalars: &[(&str, DevScalar)],
    ) -> Result<CapturedPlan<'ext>>
    where
        'w: 'ext,
    {
        self.capture_tapped(stream, externals, devscalars, Vec::new())
    }

    /// [`PlanRun::capture_tapped`] with the weights bound.
    pub fn capture_tapped<'ext>(
        &self,
        stream: &Arc<CudaStream>,
        externals: Vec<(&str, TensorArg<'ext>)>,
        devscalars: &[(&str, DevScalar)],
        taps: Vec<Tap<'ext>>,
    ) -> Result<CapturedPlan<'ext>>
    where
        'w: 'ext,
    {
        self.refuse_weights(externals.iter().map(|(n, _)| *n))?;
        let mut all: Vec<(&str, TensorArg<'ext>)> =
            self.weights.iter().map(|(n, t)| (n.as_str(), t.share_owned())).collect();
        all.extend(externals);
        self.run.capture_tapped(stream, all, devscalars, taps)
    }
}

/// Whether a tensor of this shape and these element strides is dense and row-major, the strides of its size-1 axes not looked at (torch's
/// `is_contiguous`).
fn dense(shape: &[usize], strides: &[usize]) -> bool {
    let mut expected = 1u128;
    for (n, s) in shape.iter().zip(strides).rev() {
        if *n == 1 {
            continue;
        }
        if *s as u128 != expected {
            return false;
        }
        expected = expected.saturating_mul(*n as u128);
    }
    true
}

/// A launch plan captured in a CUDA graph, for one bucket and one set of externals: replayed with [`CapturedPlan::replay`].
///
/// It owns the graph and the instantiation it was captured from (so the arena outlives the graph), and borrows the externals for `'ext` (so
/// their memory outlives it too). A graph holds addresses, not contents: write new contents into the externals between replays (through
/// [`CapturedPlan::external_mut`], for an external given as a `TensorMut`), and set the device scalars with [`CapturedPlan::set_devscalar`].
pub struct CapturedPlan<'ext> {
    // the graph first: it is destroyed before the instantiation it captured (and the borrows end after both)
    graph: ffi::plan::SendGraph,
    captured_on: Arc<CudaStream>,
    run: PlanRun,
    bucket: usize,
    externals: Vec<(String, TensorArg<'ext>)>,
    /// The tensors of the debug taps (buffer, the step it follows, the tensor), copied into at every replay.
    taps: Vec<(String, Option<usize>, TensorArg<'ext>)>,
    slots: Vec<Slot>,
    /// Distinct among the captures on one arena (of every plan of a shared one): whose device scalar values the arena's slots hold.
    id: u64,
    /// Whether the slots hold this graph's values (set by a replay, cleared by `set_devscalar`).
    current: bool,
}

impl std::fmt::Debug for CapturedPlan<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CapturedPlan")
            .field("graph", &self.run.inner.plan.graph())
            .field("bucket", &self.bucket())
            .field("externals", &self.externals.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

impl<'ext> CapturedPlan<'ext> {
    /// The instantiation the graph was captured from.
    pub fn run(&self) -> &PlanRun {
        &self.run
    }

    /// The bucket combination the graph runs.
    pub fn bucket(&self) -> &[(String, u64)] {
        let inner = &self.run.inner;
        &inner.plan.buckets()[inner.buckets[self.bucket].index].values
    }

    /// Replay the graph on `stream` (a stream of the plan's context; the one it was captured on, or another).
    ///
    /// The device scalars are written into their slots first, on `stream`, when the slots do not hold this graph's values (it was never
    /// replayed, a value was set, or a launch or another graph on the arena, of any of its plans, wrote them since). The externals and the
    /// arena are ordered exactly as for [`PlanRun::launch`]: a replay is refused while a stream captures, waits for the earlier uses of what it
    /// writes (and for the arena's order event, unless its last record is on `stream`), records the event, and the streams the externals are
    /// freed on wait for its end.
    pub fn replay(&mut self, stream: &Arc<CudaStream>) -> Result<()> {
        self.run.check_stream(stream)?;
        let inner = &*self.run.inner;
        let region = (inner.arena.addr, inner.arena.bytes);
        let mut arena = inner.lock_arena();
        self.run.check_carried(&arena, self.bucket)?;
        let write = !(self.current && arena.slots_of == self.id);
        let replayed = {
            let mut tensors: Vec<TensorArg<'_>> = self.externals.iter_mut().map(|(_, t)| t.reborrow()).collect();
            tensors.extend(self.taps.iter_mut().map(|(_, _, t)| t.reborrow()));
            let slots: &[Slot] = if write { &self.slots } else { &[] };
            let (graph, captured_on) = (&self.graph, &self.captured_on);
            execute(&mut arena, region, stream, &mut tensors, slots, |stream| {
                ffi::plan::launch_graph(graph, captured_on, stream)
            })
        };
        self.run.carried_written(&mut arena, self.bucket, replayed.is_ok());
        if replayed.is_ok() {
            self.run.recorded(self.bucket);
        }
        match replayed {
            Ok(()) => {
                if write {
                    arena.slots_of = self.id;
                    self.current = true;
                }
                Ok(())
            }
            Err(e) => {
                arena.slots_of = 0; // what the slots hold is not known: the next replay writes them
                Err(e)
            }
        }
    }

    /// Set the value of the device scalar `name` for the next replays. It is written into its slot of the arena by the next replay, on that
    /// replay's stream, before the graph.
    pub fn set_devscalar(&mut self, name: &str, value: impl Into<DevScalar>) -> Result<()> {
        let Some(slot) = self.slots.iter_mut().find(|s| s.name == name) else {
            let names: Vec<&str> = self.slots.iter().map(|s| s.name.as_str()).collect();
            return Err(Error::Launch(format!(
                "'{name}' is not a device scalar of the plan; its device scalars are {names:?}"
            )));
        };
        slot.bytes = value.into().encode(slot.dtype, name)?;
        self.current = false;
        Ok(())
    }

    /// The memory of the tap of buffer `buffer` (the whole cudarc slice or view its tensor was made of, as bytes): what the last replay copied
    /// into it, to read (ordered after the replays by cudarc's tracking). A buffer tapped after several steps: the first such tap.
    pub fn tap(&self, buffer: &str) -> Result<CudaView<'_, u8>> {
        let Some((_, _, t)) = self.taps.iter().find(|(n, _, _)| n == buffer) else {
            let names: Vec<&str> = self.taps.iter().map(|(n, _, _)| n.as_str()).collect();
            return Err(Error::Launch(format!("'{buffer}' is not a tap of the captured plan; its taps are {names:?}")));
        };
        let missing = || Error::Launch(format!("the memory of the tap '{buffer}' has no bytes to view"));
        match &t.backing {
            Backing::Write(memory) => memory.bytes().ok_or_else(missing),
            Backing::Owned(slice) => crate::memory::sealed::Write::bytes(slice).ok_or_else(missing),
            Backing::Read(memory) => memory.bytes_from(0).ok_or_else(missing),
            Backing::Shared(slice) => shared_bytes(slice, t).ok_or_else(missing),
            Backing::Raw => Err(Error::Launch(format!(
                "the tap '{buffer}' is a region the host vouched for (DevicePtr::from_raw): its memory is the host's"
            ))),
        }
    }

    fn external_arg(&self, name: &str) -> Result<&TensorArg<'ext>> {
        self.externals.iter().find(|(n, _)| n == name).map(|(_, t)| t).ok_or_else(|| {
            let names: Vec<&str> = self.externals.iter().map(|(n, _)| n.as_str()).collect();
            Error::Launch(format!("'{name}' is not an external of the captured plan; its externals are {names:?}"))
        })
    }

    /// The memory the external `name` was made of (the whole cudarc slice or view, as bytes), to read: an output after a replay, say. Reading
    /// it through cudarc on any stream is ordered after the replays by cudarc's tracking (the replays record their use on the slice).
    pub fn external(&self, name: &str) -> Result<CudaView<'_, u8>> {
        let missing = || Error::Launch(format!("the memory of the external '{name}' has no bytes to view"));
        let arg = self.external_arg(name)?;
        match &arg.backing {
            Backing::Read(memory) => memory.bytes_from(0).ok_or_else(missing),
            Backing::Shared(slice) => shared_bytes(slice, arg).ok_or_else(missing),
            Backing::Write(memory) => memory.bytes().ok_or_else(missing),
            Backing::Owned(slice) => crate::memory::sealed::Write::bytes(slice).ok_or_else(missing),
            Backing::Raw => Err(Error::Launch(format!(
                "the external '{name}' is a region the host vouched for (DevicePtr::from_raw): its memory is the host's"
            ))),
        }
    }

    /// The memory the external `name` was made of (the whole cudarc slice or view, as bytes), to write new contents into between replays: an
    /// input, say. Only an external given as a `TensorMut` (an exclusive borrow or owned buffer) can be written while the graph holds it. A
    /// write through cudarc is ordered after the replays that read the memory, and before the next one, by cudarc's tracking.
    pub fn external_mut(&mut self, name: &str) -> Result<CudaViewMut<'_, u8>> {
        self.external_arg(name)?;
        let position = self.externals.iter().position(|(n, _)| n == name).expect("an external");
        match &mut self.externals[position].1.backing {
            Backing::Write(memory) => memory
                .bytes_mut()
                .ok_or_else(|| Error::Launch(format!("the memory of the external '{name}' has no bytes to view"))),
            Backing::Owned(slice) => crate::memory::sealed::Write::bytes_mut(slice)
                .ok_or_else(|| Error::Launch(format!("the memory of the external '{name}' has no bytes to view"))),
            Backing::Read(_) | Backing::Shared(_) => Err(Error::Launch(format!(
                "the external '{name}' was given read-only (a TensorRef: a shared borrow, which other code may read too): give a TensorMut to \
                 write it between replays"
            ))),
            Backing::Raw => Err(Error::Launch(format!(
                "the external '{name}' is a region the host vouched for (DevicePtr::from_raw): its memory is the host's"
            ))),
        }
    }
}

/// The bytes of a `Backing::Shared` tensor inside its backing `CudaSlice<u8>`.
fn shared_bytes<'a>(slice: &'a CudaSlice<u8>, arg: &TensorArg<'_>) -> Option<CudaView<'a, u8>> {
    let start = usize::try_from(arg.byte_offset).ok()?;
    let len = usize::try_from(crate::tensor::reach(arg.shape(), arg.strides()).checked_mul(arg.dtype.size() as u128)?)
        .ok()?;
    slice.try_slice(start..start.checked_add(len)?)
}
