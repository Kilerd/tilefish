//! The Rust half of the byte-identity gate, on a real GPU: launch the cubins of a manifest through the generated launchers
//! and write what they computed, for `python/tests/rust_gate.py` to compare with what Python's `replay` computed.
//!
//! Built only with `--features gpu-gate`, and needs
//!
//! * `TILEFISH_GATE_GENERATED` (at compile time): the launchers `tilefish.hosts.rust.emit` wrote for the manifest (with `embed=True`);
//! * `TILEFISH_GATE_DIR` (at run time): the directory `rust_gate.py prepare` filled: `manifest/` (the manifest directory),
//!   `cases.json` (each case: the launcher, its stem, whether it is a kernel or a GEMM, its tensors, the files of its inputs and of the
//!   outputs Python's `replay` gave; a view has its element `strides` and `offset` and the files hold the storage it is a view of) and the
//!   raw bytes of every tensor; and `workspace_case/`, which `rust_workspace_case.py` writes (a GEMM whose algorithm needs a workspace).
//!
//! ```text
//! python rust_gate.py prepare $WORK
//! python rust_workspace_case.py $WORK
//! TILEFISH_GATE_GENERATED=$WORK/generated.rs TILEFISH_GATE_DIR=$WORK \
//!     cargo test -p tilefish --features gpu-gate --test gpu_gate -- --test-threads=1 --nocapture
//! python rust_gate.py compare $WORK
//! ```
//!
//! Without a GPU or a gate directory, the gate (with `tests/gpu_plan_gate.rs`) is built against the committed launchers of the `sm_103`
//! fixture, which embed it too (`python/tests/export_rust_fixtures.py` writes them with `embed=True`), from the root of the repository:
//!
//! ```text
//! TILEFISH_GATE_GENERATED=$PWD/crates/tilefish/tests/fixtures/generated.rs \
//!     cargo clippy -p tilefish --all-targets --features gpu-gate -- -D warnings
//! ```
//!
//! (`byte_identity` launches each case through its typed launcher where this file has an arm for it, and through `Manifest::kernel` or
//! `Manifest::gemm` and untyped `TensorArg`s otherwise: the strided kernels, the device scalars, the prebuilt binaries and the GEMMs are
//! generated launchers that compile with this file, and are run through the checked path of the crate.)
//!
//! The tests: `byte_identity` runs every case and writes every tensor after the launch (outputs, and the inputs, so that an `InOut`
//! tensor that was updated in place is compared too), through tensors made of cudarc slices (no `unsafe`) and the safe `launch` on a
//! cudarc stream; `refusals` shows that Rust refuses what Python refuses (a precondition, a tensor that does not fit its region, a
//! tampered cubin, a wrong pin, a manifest of another architecture) and what only Rust has (a read-only tensor for a parameter that
//! is written); `graph_capture` launches inside a CUDA graph capture, with the safe `launch` and with `unsafe launch_raw`, and runs the
//! graphs; `a_launch_on_another_stream_...` and the tests after it are the hazards of cudarc's event tracking between streams (a free
//! under a queued launch, a second reader, a writer after two readers), with the launch stream held back by a host callback; the two
//! `..._on_a_capturing_..._stream_...` tests are the refusal of a safe launch of slices while a stream captures a CUDA graph, in a
//! context that tracks events and in one that does not; `launch_raw_puts_back_the_current_context` is what it says. Schema 3 adds
//! `the_gate_has_a_case_for_every_feature_of_schema_3`, `refusals_of_schema_3`, `graph_capture_of_a_strided_kernel_and_of_a_gemm`,
//! `a_gemm_of_slices_on_a_capturing_stream_...`, the free of the slices of a GEMM and of a strided kernel on another stream,
//! `a_written_view_lands_at_its_offset_and_nowhere_else` and `a_gemm_whose_algorithm_needs_a_workspace_...`. M3.3 adds
//! `the_gate_has_a_case_for_every_feature_of_m3_3` and `views_that_share_a_stride_must_all_have_it`, and `the_gate_has_a_gluon_kernel`;
//! `the_gate_has_generated_ops` checks that it runs the generated ops of `tilefish.im2col1d` and `tilefish.col2im1d`. M3.4 adds
//! TMA descriptors: `the_gate_has_tma_descriptors`, `a_descriptor_of_a_tensor_the_driver_refuses_is_refused_before_the_launch` and
//! `graph_capture_of_kernels_with_tma_descriptors`. GEMMs with a cuBLASLt epilogue (`cublaslt.matmul`): `the_gate_has_gemms_with_an_epilogue` (their
//! loads and canaries, a capture of each, a forged canary refused) and `the_canary_of_a_gemm_is_never_on_the_null_stream`.

#[allow(dead_code)]
mod generated {
    include!(env!("TILEFISH_GATE_GENERATED"));
}

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use cudarc::driver::sys;
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr as _, result};
use serde_json::Value;
use tilefish::{
    Access, AlgoSource, Arch, Bf16, DType, DevicePtr, E4m3, E5m2, Element, Error, F16, F32, GemmLayout, I32, I64,
    LibraryImpl, Manifest, Pin, PreconditionKind, TensorArg, TensorMut, TensorRef, U8, elf::sha256_hex,
};

fn gate_dir() -> PathBuf {
    PathBuf::from(std::env::var("TILEFISH_GATE_DIR").expect("TILEFISH_GATE_DIR"))
}

fn cases() -> Value {
    let text = std::fs::read_to_string(gate_dir().join("cases.json")).expect("cases.json");
    serde_json::from_str(&text).expect("cases.json is JSON")
}

fn manifest() -> Manifest {
    // what production does: pin the digest of the manifest. Python's `export` returned it; the launchers carry it.
    Manifest::load(gate_dir().join(cases()["manifest"].as_str().unwrap()), Pin::Digest(generated::MANIFEST_DIGEST))
        .expect("the manifest loads with its pin")
}

struct Gpu {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
}

impl Gpu {
    fn new() -> Self {
        let ctx = CudaContext::new(0).expect("a CUDA context on device 0");
        let stream = ctx.new_stream().expect("a stream");
        Self { ctx, stream }
    }

    fn upload(&self, bytes: &[u8]) -> Buf {
        Buf { slice: self.stream.clone_htod(bytes).expect("upload"), shape: Vec::new(), view: None }
    }

    fn zeros(&self, nbytes: usize) -> Buf {
        Buf { slice: self.stream.alloc_zeros::<u8>(nbytes).expect("alloc"), shape: Vec::new(), view: None }
    }

    fn download(&self, buf: &Buf) -> Vec<u8> {
        self.stream.synchronize().expect("synchronize");
        self.stream.clone_dtoh(&buf.slice).expect("download")
    }

    /// The region of a buffer, as a raw pointer bound to the borrow of the buffer: only for what a safe constructor cannot do (a
    /// misaligned address, a tensor made before a graph capture without cudarc's event tracking). Nothing orders a launch on it against
    /// other streams: the tests that use it use the one stream.
    ///
    /// # Safety
    ///
    /// The buffer must outlive every launch that uses the region (the borrow says so), and nothing else may use it meanwhile.
    unsafe fn region<'a>(&self, buf: &'a Buf, len: u64) -> DevicePtr<'a> {
        // SAFETY: the address is the buffer's, on device 0, for the length given (its own unless the test says it lies).
        unsafe { DevicePtr::from_raw(buf.slice.device_ptr(&self.stream).0, len, 0) }
    }

    /// As [`Gpu::region`], with a lifetime that is not tied to the buffer: for a test that vouches falsely on purpose, or for two
    /// tensors over one buffer.
    ///
    /// # Safety
    ///
    /// As `region`, and the caller keeps the buffer alive and unused by anything else for as long as the region is.
    unsafe fn unbound_region(&self, buf: &Buf, len: u64) -> DevicePtr<'static> {
        // SAFETY: as above, with the lifetime the caller answers for.
        unsafe { DevicePtr::from_raw(buf.slice.device_ptr(&self.stream).0, len, 0) }
    }
}

/// A device buffer of bytes and the tensor it holds: a shape, and for a view of the buffer its element strides and the element offset of
/// its first element (the buffer is then the storage of a larger tensor, and the tensor a view of it).
struct Buf {
    slice: CudaSlice<u8>,
    shape: Vec<usize>,
    view: Option<(Vec<usize>, usize)>,
}

impl Buf {
    fn shaped(mut self, shape: &[usize]) -> Self {
        self.shape = shape.to_vec();
        self
    }

    /// The tensor is the view with these element strides, starting at this element of the buffer.
    fn viewed(mut self, strides: &[usize], offset: usize) -> Self {
        self.view = Some((strides.to_vec(), offset));
        self
    }

    fn nbytes(&self) -> u64 {
        self.slice.len() as u64
    }
}

/// A read-only tensor over a buffer, as cudarc sees it: no `unsafe`, and refused when the shape does not fit. A buffer that holds a view
/// is a view of it (`TensorRef::from_cuda_strided`).
fn r<T: Element>(b: &Buf) -> Result<TensorRef<'_, T>, Error> {
    match &b.view {
        Some((strides, offset)) => TensorRef::from_cuda_strided(&b.slice, &b.shape, strides, *offset),
        None => TensorRef::from_cuda(&b.slice, &b.shape),
    }
}

/// A tensor the kernel writes, over a buffer.
fn m<T: Element>(b: &mut Buf) -> Result<TensorMut<'_, T>, Error> {
    match &b.view {
        Some((strides, offset)) => TensorMut::from_cuda_strided(&mut b.slice, &b.shape, strides, *offset),
        None => TensorMut::from_cuda(&mut b.slice, &b.shape),
    }
}

/// The tensor of a case as a launch argument without a Rust element type: `dtype` is the name the manifest uses, `role` says whether the
/// kernel writes it.
fn arg_of<'a>(buf: &'a mut Buf, dtype: &str, role: &str) -> Result<TensorArg<'a>, Error> {
    macro_rules! typed {
        ($t:ty) => {
            if role == "in" { r::<$t>(buf)?.into_arg() } else { m::<$t>(buf)?.into_arg() }
        };
    }
    Ok(match dtype {
        "bf16" => typed!(Bf16),
        "f16" => typed!(F16),
        "f32" => typed!(F32),
        "i32" => typed!(I32),
        "i64" => typed!(I64),
        "u8" => typed!(U8),
        "e4m3" => typed!(E4m3),
        "e5m2" => typed!(E5m2),
        other => panic!("the gate does not know the dtype {other}"),
    })
}

fn read(path: &Path) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Launch the launcher a case names, on typed tensors made of cudarc slices: a launcher whose signature changed does not compile.
/// `bufs` are the tensors of the case in the order of the launcher's parameters. A case that no typed arm below knows (the library
/// operations among them, which have a workspace the typed arms would also need) goes through `Manifest::kernel` or `Manifest::gemm` and
/// untyped `TensorArg`s of the same slices (`launch_generic`).
fn launch(gpu: &Gpu, manifest: &Manifest, case: &Value, bufs: &mut [Buf]) -> Result<(), Error> {
    use generated::*;
    let s: &CudaStream = &gpu.stream;
    let launcher = case["launcher"].as_str().expect("the case names its launcher");
    if case["kind"] == "gemm" || case["kind"] == "conv" {
        return launch_generic(gpu, manifest, case, bufs);
    }
    match (launcher, &mut *bufs) {
        ("Softmax", [x, o]) => Softmax::load(manifest, &gpu.ctx)?.launch(s, r::<F32>(x)?, m::<F32>(o)?),
        ("Layernorm", [x, w, b, o]) => {
            Layernorm::load(manifest, &gpu.ctx)?.launch(s, r::<Bf16>(x)?, r::<Bf16>(w)?, r::<Bf16>(b)?, m::<Bf16>(o)?)
        }
        ("ResidualAddRmsnorm", [x, res, w, o]) => ResidualAddRmsnorm::load(manifest, &gpu.ctx)?.launch(
            s,
            r::<Bf16>(x)?,
            m::<F32>(res)?,
            r::<Bf16>(w)?,
            m::<Bf16>(o)?,
        ),
        ("GeluExact", [x, o]) => GeluExact::load(manifest, &gpu.ctx)?.launch(s, r::<Bf16>(x)?, m::<Bf16>(o)?),
        ("Swiglu", [g, u, o]) => {
            Swiglu::load(manifest, &gpu.ctx)?.launch(s, r::<Bf16>(g)?, r::<Bf16>(u)?, m::<Bf16>(o)?)
        }
        ("BucketedRmsDb96", [x, w, o]) => {
            BucketedRmsDb96::load(manifest, &gpu.ctx)?.launch(s, r::<Bf16>(x)?, r::<Bf16>(w)?, m::<Bf16>(o)?)
        }
        ("BucketedRmsDb512", [x, w, o]) => {
            BucketedRmsDb512::load(manifest, &gpu.ctx)?.launch(s, r::<Bf16>(x)?, r::<Bf16>(w)?, m::<Bf16>(o)?)
        }
        ("BucketedRmsDb1000", [x, w, o]) => {
            BucketedRmsDb1000::load(manifest, &gpu.ctx)?.launch(s, r::<Bf16>(x)?, r::<Bf16>(w)?, m::<Bf16>(o)?)
        }
        ("Rmsnorm", [x, w, y]) => {
            Rmsnorm::load(manifest, &gpu.ctx)?.launch(s, r::<Bf16>(x)?, r::<Bf16>(w)?, m::<Bf16>(y)?)
        }
        ("GeluErf", [x, y]) => GeluErf::load(manifest, &gpu.ctx)?.launch(s, r::<Bf16>(x)?, m::<Bf16>(y)?),
        ("Axpy", [x, y]) => Axpy::load(manifest, &gpu.ctx)?.launch(s, r::<F32>(x)?, m::<F32>(y)?),
        ("Mm", [a, b, c]) => Mm::load(manifest, &gpu.ctx)?.launch(s, r::<F16>(a)?, r::<F16>(b)?, m::<F32>(c)?),
        _ => launch_generic(gpu, manifest, case, bufs),
    }
}

/// The same launch through `Manifest::kernel` (or `Manifest::gemm`, with a workspace of the entry's size) and `TensorArg`s.
fn launch_generic(gpu: &Gpu, manifest: &Manifest, case: &Value, bufs: &mut [Buf]) -> Result<(), Error> {
    let s: &CudaStream = &gpu.stream;
    let stem = case["stem"].as_str().expect("the case names its stem");
    let arch = Arch::of_context(&gpu.ctx)?;
    let mut args: Vec<TensorArg<'_>> = Vec::new();
    for (t, buf) in case["tensors"].as_array().unwrap().iter().zip(bufs.iter_mut()) {
        args.push(arg_of(buf, t["dtype"].as_str().unwrap(), t["role"].as_str().unwrap())?);
    }
    if case["kind"] == "gemm" {
        let gemm = manifest.gemm(&gpu.ctx, stem, &[], arch)?;
        let mut workspace = gemm.alloc_workspace(&gpu.stream)?;
        let shape = [workspace.len()];
        args.push(TensorMut::<U8>::from_cuda(&mut workspace, &shape)?.into_arg());
        gemm.launch(s, &mut args)?;
        // the workspace is freed after the launch: cudarc orders its free behind the GEMM that used it
        return Ok(());
    }
    if case["kind"] == "conv" {
        let conv = manifest.conv(&gpu.ctx, stem, &[], arch)?;
        let mut workspace = conv.alloc_workspace(&gpu.stream)?;
        let shape = [workspace.len()];
        args.push(TensorMut::<U8>::from_cuda(&mut workspace, &shape)?.into_arg());
        conv.launch(s, &mut args)?;
        return Ok(());
    }
    // a prebuilt binary's fixed arguments per call: the values the case gave
    let given: Vec<(String, i64)> = case
        .get("given")
        .and_then(Value::as_object)
        .map(|m| m.iter().map(|(n, v)| (n.clone(), v.as_i64().expect("a given value is an integer"))).collect())
        .unwrap_or_default();
    let given: Vec<(&str, i64)> = given.iter().map(|(n, v)| (n.as_str(), *v)).collect();
    // a kernel with a global scratch: the last tensor, as many bytes as the launch needs (cudarc's allocations start on 256 bytes); freed after the
    // launch, which cudarc orders behind the kernel
    let mut scratch = case
        .get("global_scratch")
        .and_then(Value::as_u64)
        .map(|bytes| gpu.stream.alloc_zeros::<u8>(bytes as usize).expect("a global scratch"));
    let scratch_shape = [scratch.as_ref().map_or(0, |s| s.len())];
    if let Some(s) = scratch.as_mut() {
        args.push(TensorMut::<U8>::from_cuda(s, &scratch_shape)?.into_arg());
    }
    manifest.kernel(&gpu.ctx, stem, &[], arch)?.launch_with(s, &mut args, &given)
}

/// Fixed arguments given per call: the gate's `scale_add` cases (five pairs of values, `i32` and `i64`, either sign, at the edges) are launched by
/// `byte_identity` through one entry of the manifest, which has `k` and `c` as `given` parameters and no value; here a launch that gives no value,
/// one that names an argument the binary does not have, and an `i32` value that does not fit are refused, and write nothing.
#[test]
fn one_binary_serves_the_values_each_call_gives() {
    let (gpu, manifest, cases) = (Gpu::new(), manifest(), cases());
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let given = cases_where(&cases, |c| c["stem"] == "scale_add");
    let values: std::collections::BTreeSet<String> = given.iter().map(|c| c["given"].to_string()).collect();
    assert!(given.len() >= 10 && values.len() >= 5, "the gate's cases of values given per call: {values:?}");
    let entry = manifest.entry("scale_add", &arch.to_string()).expect("one entry serves every value");
    let kinds: Vec<bool> = entry.params.iter().map(|p| matches!(p.kind, tilefish::ParamKind::Given { .. })).collect();
    assert_eq!(kinds, [false, false, false, true, true]);
    let kernel = manifest.kernel(&gpu.ctx, "scale_add", &[], arch).unwrap();
    let x = gpu.upload(&vec![0u8; 64 * 4]);
    let mut y = gpu.zeros(64 * 4);
    let shape = [64usize];
    for (given, why) in [
        (&[][..], "is a fixed argument per call"),
        (&[("k", 1), ("c", 0), ("z", 2)][..], "has no fixed argument per call 'z'"),
        (&[("k", 1i64 << 31), ("c", 0)][..], "does not fit the i32"),
    ] {
        let mut args = [
            TensorRef::<F32>::from_cuda(&x.slice, &shape).unwrap().into_arg(),
            TensorMut::<F32>::from_cuda(&mut y.slice, &shape).unwrap().into_arg(),
        ];
        let e = kernel.launch_with(&gpu.stream, &mut args, given).unwrap_err();
        assert!(e.to_string().contains(why), "{why}: {e}");
    }
    assert!(gpu.download(&y).iter().all(|b| *b == 0), "a refused launch wrote");
    println!(
        "rust gate: {} cases of one binary with values given per call ({} pairs of values)",
        given.len(),
        values.len()
    );
}

/// Upload the tensors of a case: the inputs from their files, the outputs as zeros. In the order of the launcher's ABI.
fn tensors_of(gpu: &Gpu, case: &Value) -> Vec<(String, Buf)> {
    case["tensors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| {
            let shape: Vec<usize> =
                t["shape"].as_array().unwrap().iter().map(|d| d.as_u64().unwrap() as usize).collect();
            let nbytes = t["nbytes"].as_u64().unwrap() as usize;
            let mut buf = if t["role"] == "out" {
                gpu.zeros(nbytes)
            } else {
                gpu.upload(&read(&gate_dir().join(t["input"].as_str().unwrap())))
            };
            assert_eq!(buf.slice.len(), nbytes);
            if let Some(strides) = t.get("strides") {
                // a view: the buffer is the storage of a larger tensor, and the tensor starts `offset` elements into it
                let strides: Vec<usize> =
                    strides.as_array().unwrap().iter().map(|d| d.as_u64().unwrap() as usize).collect();
                buf = buf.viewed(&strides, t["offset"].as_u64().unwrap() as usize);
            }
            (t["name"].as_str().unwrap().to_owned(), buf.shaped(&shape))
        })
        .collect()
}

/// Run every case of the gate through the launchers, with the kernels of `manifest`, and write what they computed to `<gate>/<subdir>`.
fn run_cases(gpu: &Gpu, manifest: &Manifest, subdir: &str) -> usize {
    let cases = cases();
    let out_dir = gate_dir().join(subdir);
    let _ = std::fs::remove_dir_all(&out_dir);
    let mut ran = 0;
    for case in cases["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let (names, mut bufs): (Vec<String>, Vec<Buf>) = tensors_of(gpu, case).into_iter().unzip();
        launch(gpu, manifest, case, &mut bufs).unwrap_or_else(|e| panic!("{id}: {e}"));
        let case_dir = out_dir.join(id);
        std::fs::create_dir_all(&case_dir).unwrap();
        for (name, buf) in names.iter().zip(&bufs) {
            std::fs::write(case_dir.join(format!("{name}.bin")), gpu.download(buf)).unwrap();
        }
        ran += 1;
    }
    assert_eq!(ran, cases["cases"].as_array().unwrap().len());
    ran
}

#[test]
fn byte_identity() {
    let (gpu, manifest) = (Gpu::new(), manifest());
    let ran = run_cases(&gpu, &manifest, "rust");
    println!("rust gate: launched {ran} cases through the generated launchers");
    assert_no_nvrtc();
}

/// Loading a cubin goes through cudarc's `load_module`, which is behind its `nvrtc` feature: with `dynamic-loading` the NVRTC library
/// must still not be opened, since nothing here compiles anything. (On Linux, where the libraries a process has mapped are listed.)
fn assert_no_nvrtc() {
    if let Ok(maps) = std::fs::read_to_string("/proc/self/maps") {
        let nvrtc: Vec<&str> = maps.lines().filter(|l| l.contains("nvrtc")).collect();
        assert!(nvrtc.is_empty(), "libnvrtc is mapped in this process: {nvrtc:?}");
        let cuda = maps.lines().filter(|l| l.contains("libcuda")).count();
        assert!(cuda > 0, "the driver (libcuda) is expected to be mapped after a launch");
        println!("rust gate: libcuda is mapped, libnvrtc is not (after the launches)");
    }
}

/// The same cases, with the manifest and the cubins that the generated module embeds with `include_bytes!`.
#[test]
fn byte_identity_of_the_embedded_manifest() {
    let gpu = Gpu::new();
    let manifest = generated::load_embedded().expect("the embedded manifest verifies and is pinned");
    assert_eq!(manifest.digest(), generated::MANIFEST_DIGEST);
    assert_eq!(manifest.label(), "<embedded>");
    let ran = run_cases(&gpu, &manifest, "rust_embedded");
    println!("rust gate: launched {ran} cases with the embedded manifest");
}

/// A kernel that needs more than the default 48 KiB of dynamic shared memory is loaded with `cuFuncSetAttribute`: the gate has one
/// (`mm`, a `tl.dot` kernel), and its cases are compared with `replay` like the others.
#[test]
fn a_kernel_with_more_than_48_kib_of_dynamic_shared_memory_is_in_the_gate() {
    let (gpu, manifest) = (Gpu::new(), manifest());
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let entry = manifest.entry("mm", &arch.to_string()).expect("the gate's manifest has mm");
    assert!(
        entry.shared > 48 * 1024,
        "mm needs more than 48 KiB of dynamic shared memory for this to test the opt-in: {}",
        entry.shared
    );
    let _ = generated::Mm::load(&manifest, &gpu.ctx).expect("it loads: the opt-in is within the device's maximum");
    assert!(cases()["cases"].as_array().unwrap().iter().any(|c| c["launcher"] == "Mm"));
    drop(gpu);
    println!("rust gate: mm needs {} bytes of dynamic shared memory", entry.shared);
}

fn kind(e: &Error) -> PreconditionKind {
    e.precondition_kind().unwrap_or_else(|| panic!("not a precondition error: {e:?}"))
}

#[test]
fn refusals() {
    let (gpu, manifest) = (Gpu::new(), manifest());
    let s: &CudaStream = &gpu.stream;
    let mut refused = 0;
    let mut check = |what: &str, ok: bool| {
        assert!(ok, "{what}");
        refused += 1;
        println!("rust gate: refused: {what}");
    };

    // a tensor whose shape needs more bytes than its region has is refused when it is made, whatever the launch would have done
    let small = gpu.zeros(64);
    // SAFETY: the region is the buffer's own, and it outlives the (refused) constructions.
    let region = unsafe { gpu.region(&small, small.nbytes()) };
    let e = TensorRef::<F32>::new(region, &[2_200_000, 1000]).unwrap_err();
    check(
        "a tensor larger than its region (raw pointer)",
        matches!(&e, Error::Launch(m) if m.contains("needs 8800000000 bytes")),
    );
    let e = TensorRef::<F32>::from_cuda(&small.slice, &[17]).unwrap_err();
    check(
        "a tensor larger than its slice (cudarc)",
        matches!(&e, Error::Launch(m) if m.contains("needs 68 bytes, but its region has 64")),
    );
    check(
        "a sub-region that does not fit",
        region.offset(65).is_err() && region.slice(32, 33).is_err() && region.slice(32, 32).is_ok(),
    );

    // a misaligned pointer (8 bytes past a 16-byte boundary): nothing is launched, the output stays untouched
    let x = gpu.upload(&vec![1u8; 2 * 4096 + 64]);
    let mut y = gpu.upload(&vec![0xAAu8; 2 * 4096]).shaped(&[4096]);
    // SAFETY: the region is the buffer's own, shifted inside it; both outlive the call.
    let shifted = unsafe { gpu.region(&x, x.nbytes()) }.offset(8).unwrap();
    let xs = [4096usize];
    let misaligned = TensorRef::<Bf16>::new(shifted, &xs).unwrap();
    let launcher = generated::GeluErf::load(&manifest, &gpu.ctx).unwrap();
    let e = launcher.launch(s, misaligned, m::<Bf16>(&mut y).unwrap()).unwrap_err();
    check(
        "a misaligned pointer",
        kind(&e) == PreconditionKind::PointerAlignment && e.to_string().contains("not aligned to 16 bytes"),
    );
    check("... and nothing was written", gpu.download(&y).iter().all(|b| *b == 0xAA));

    // a size the binary has baked in
    let mut rows = gpu.zeros(3 * 2000 * 2).shaped(&[3, 2000]);
    let w = gpu.zeros(2000 * 2).shaped(&[2000]);
    let x2 = gpu.zeros(3 * 2000 * 2).shaped(&[3, 2000]);
    let e = generated::Rmsnorm::load(&manifest, &gpu.ctx)
        .unwrap()
        .launch(s, r::<Bf16>(&x2).unwrap(), r::<Bf16>(&w).unwrap(), m::<Bf16>(&mut rows).unwrap())
        .unwrap_err();
    check("a wrong static size", kind(&e) == PreconditionKind::StaticSize && e.to_string().contains("requires 2048"));

    // a bucketed dimension that is not the bucket: there is no padding
    let (x, w, mut o) = (
        gpu.zeros(3 * 100 * 2).shaped(&[3, 100]),
        gpu.zeros(100 * 2).shaped(&[100]),
        gpu.zeros(3 * 100 * 2).shaped(&[3, 100]),
    );
    let e = generated::BucketedRmsDb96::load(&manifest, &gpu.ctx)
        .unwrap()
        .launch(s, r::<Bf16>(&x).unwrap(), r::<Bf16>(&w).unwrap(), m::<Bf16>(&mut o).unwrap())
        .unwrap_err();
    check("a wrong bucket", kind(&e) == PreconditionKind::Bucket && e.to_string().contains("no padding"));

    // more elements than a generated kernel's 32-bit offsets reach. A safe constructor cannot make this tensor over a small buffer,
    // so the test vouches falsely on purpose, with two regions far apart (they would be refused as an alias first): the call is
    // refused before the driver sees it, and not a byte past the buffers is touched.
    let big = [2_200_000usize, 1000];
    let a = gpu.zeros(64);
    // SAFETY: deliberately false lengths; the launch below is refused by `max_elements` before anything reaches the device.
    let (ra, rb) = unsafe {
        (
            DevicePtr::from_raw(a.slice.device_ptr(s).0, 8_800_000_000, 0),
            DevicePtr::from_raw((1 << 36) + a.slice.device_ptr(s).0, 8_800_000_000, 0),
        )
    };
    let e = generated::Softmax::load(&manifest, &gpu.ctx)
        .unwrap()
        .launch(s, TensorRef::<F32>::new(ra, &big).unwrap(), TensorMut::<F32>::new(rb, &big).unwrap())
        .unwrap_err();
    check("max_elements", kind(&e) == PreconditionKind::MaxElements);

    // a runtime dimension that is not a multiple of 16, and a written tensor that aliases another
    let a = gpu.zeros(64 * 2).shaped(&[60]);
    let mut b = gpu.zeros(64 * 2).shaped(&[60]);
    let e = generated::GeluErf::load(&manifest, &gpu.ctx)
        .unwrap()
        .launch(s, r::<Bf16>(&a).unwrap(), m::<Bf16>(&mut b).unwrap())
        .unwrap_err();
    check("divisible_by", kind(&e) == PreconditionKind::Divisible);
    let a = gpu.zeros(4096 * 4).shaped(&[4096]);
    // SAFETY: two tensors over one buffer is the point of the test (it is refused as an alias before any launch); the buffer outlives it.
    let (same, same_again) = unsafe { (gpu.unbound_region(&a, a.nbytes()), gpu.unbound_region(&a, a.nbytes())) };
    let sh = [4096usize];
    let e = generated::Axpy::load(&manifest, &gpu.ctx)
        .unwrap()
        .launch(s, TensorRef::<F32>::new(same, &sh).unwrap(), TensorMut::<F32>::new(same_again, &sh).unwrap())
        .unwrap_err();
    check("an in-place tensor that aliases another", kind(&e) == PreconditionKind::Alias);

    // a read-only tensor where the kernel writes: the raw `Kernel::launch` refuses it (the generated launchers cannot be given one)
    let (x, y) = (gpu.zeros(4096 * 2).shaped(&[4096]), gpu.zeros(4096 * 2).shaped(&[4096]));
    let gelu = generated::GeluErf::load(&manifest, &gpu.ctx).unwrap();
    let e = gelu
        .kernel()
        .launch(s, &mut [r::<Bf16>(&x).unwrap().into_arg(), r::<Bf16>(&y).unwrap().into_arg()])
        .unwrap_err();
    check(
        "a read-only tensor for a parameter that is written",
        kind(&e) == PreconditionKind::Access && e.to_string().contains("y_ptr"),
    );
    let x_arg = r::<Bf16>(&x).unwrap().into_arg();
    check("... and that tensor is read-only", x_arg.access() == Access::In);

    // a dimension that is not a multiple of what the binary assumes (mm: MmM is a multiple of 128, and so is the 2-D grid's x)
    let (a, b, mut c) = (
        gpu.zeros(100 * 64 * 2).shaped(&[100, 64]),
        gpu.zeros(64 * 128 * 2).shaped(&[64, 128]),
        gpu.zeros(100 * 128 * 4).shaped(&[100, 128]),
    );
    let e = generated::Mm::load(&manifest, &gpu.ctx)
        .unwrap()
        .launch(s, r::<F16>(&a).unwrap(), r::<F16>(&b).unwrap(), m::<F32>(&mut c).unwrap())
        .unwrap_err();
    check(
        "divisible_by of a dimension (MmM = 100)",
        kind(&e) == PreconditionKind::Divisible && e.to_string().contains("MmM"),
    );
    // tensors that disagree about a dimension (mm: the K of a is 64, the K of b is 128)
    let (a, b, mut c) = (
        gpu.zeros(128 * 64 * 2).shaped(&[128, 64]),
        gpu.zeros(128 * 128 * 2).shaped(&[128, 128]),
        gpu.zeros(128 * 128 * 4).shaped(&[128, 128]),
    );
    let e = generated::Mm::load(&manifest, &gpu.ctx)
        .unwrap()
        .launch(s, r::<F16>(&a).unwrap(), r::<F16>(&b).unwrap(), m::<F32>(&mut c).unwrap())
        .unwrap_err();
    check(
        "tensors that disagree about a dimension",
        kind(&e) == PreconditionKind::Shape && e.to_string().contains("MmK"),
    );

    // a tampered cubin: the manifest is intact, so a pin accepts it; the digest of the file does not
    let dir = gate_dir().join(cases()["manifest"].as_str().unwrap());
    let tmp = std::env::temp_dir().join(format!("tilefish-gate-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    for f in std::fs::read_dir(&dir).unwrap() {
        let f = f.unwrap();
        if f.file_type().unwrap().is_dir() {
            continue; // the trace of a traced export (trace/), which no host reads
        }
        std::fs::copy(f.path(), tmp.join(f.file_name())).unwrap();
    }
    let cubin = tmp.join(format!("softmax.{}.cubin", cases()["arch"].as_str().unwrap()));
    let mut bytes = std::fs::read(&cubin).unwrap();
    let before = sha256_hex(&bytes);
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xFF;
    std::fs::write(&cubin, &bytes).unwrap();
    let e = Manifest::load(&tmp, Pin::Digest(generated::MANIFEST_DIGEST)).unwrap_err();
    check(
        "a tampered cubin",
        matches!(&e, Error::Manifest(m) if m.contains(&before) && m.contains("not the one that was built")),
    );
    let _ = std::fs::remove_dir_all(&tmp);

    // a wrong pin
    let e = Manifest::load(&dir, Pin::Digest(&"0".repeat(64))).unwrap_err();
    check("a wrong pin", matches!(e, Error::PinMismatch { .. }));

    // a manifest of another architecture only: the committed fixture of the architecture that is not this device's
    let here = Arch::of_context(&gpu.ctx).unwrap();
    let elsewhere = other_arch(here);
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join(elsewhere.to_string());
    let other = Manifest::load(&fixtures, Pin::TrustDirectory).unwrap();
    let e = other.kernel(&gpu.ctx, "softmax", &[], here).unwrap_err();
    check(
        "a manifest of another architecture only, on this device",
        matches!(&e, Error::NoBinary(m) if m.contains(&format!("no binary for 'softmax' on {here}")) && m.contains(&elsewhere.to_string())),
    );
    // ... and a launcher typed from one manifest refuses another, whatever it holds
    let e = generated::Softmax::load(&other, &gpu.ctx).unwrap_err();
    check("a launcher refuses a manifest it was not generated from", matches!(e, Error::PinMismatch { .. }));
    // a manifest that has the kernel, but not for this architecture, asked for explicitly
    let e = manifest.kernel(&gpu.ctx, "softmax", &[], elsewhere).unwrap_err();
    check("an explicit architecture the manifest does not have", matches!(e, Error::NoBinary(_)));
    // an architecture that is not the device's
    let e = other.kernel(&gpu.ctx, "softmax", &[], elsewhere).unwrap_err();
    check(
        "an architecture that is not the current device's",
        matches!(&e, Error::Unsupported(m) if m.contains("of the context")),
    );
    println!("rust gate: {refused} refusals checked");
}

/// Launch inside a CUDA graph capture, and run the graph: with the safe `launch` on the cudarc stream and with `unsafe launch_raw`
/// on its raw handle. The tensors are regions made before the capture: cudarc's event tracking of its own slices is not meant for
/// capture (it records and waits on events), and a region has none.
#[test]
fn graph_capture() {
    let (gpu, manifest, cases) = (Gpu::new(), manifest(), cases());
    // the first gelu_erf case of the gate: its inputs, and the bytes Python's replay computed
    let case = cases["cases"].as_array().unwrap().iter().find(|c| c["launcher"] == "GeluErf").expect("a GeluErf case");
    let mut tensors = tensors_of(&gpu, case).into_iter();
    let ((x_name, x), (y_name, mut y)) = (tensors.next().unwrap(), tensors.next().unwrap());
    assert_eq!((x_name.as_str(), y_name.as_str()), ("x_ptr", "y_ptr"));
    let expect = read(&gate_dir().join(case["tensors"][1]["expect"].as_str().unwrap()));
    let launcher = generated::GeluErf::load(&manifest, &gpu.ctx).unwrap(); // loads the module: not allowed during capture
    gpu.stream.synchronize().unwrap();
    let stream = gpu.stream.cu_stream();

    for raw in [false, true] {
        // the tensors are made before the capture: cudarc's `device_ptr` (which gives the address of a slice) waits on the slice's
        // events, which a capturing stream may not do
        // SAFETY: the buffers outlive the graph's launches (they are used until the end of this function), and nothing else
        // uses them while the graph is captured or run.
        let (xr, yr) = unsafe { (gpu.region(&x, x.nbytes()), gpu.region(&y, y.nbytes())) };
        let (xt, yt) = (TensorRef::<Bf16>::new(xr, &x.shape).unwrap(), TensorMut::<Bf16>::new(yr, &y.shape).unwrap());
        let mut graph: sys::CUgraph = std::ptr::null_mut();
        // SAFETY (the driver calls below): `stream` is a live stream of the current context; the graph handles come from the driver.
        unsafe {
            let begin =
                sys::cuStreamBeginCapture_v2(stream, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
            assert_eq!(begin, sys::CUresult::CUDA_SUCCESS, "cuStreamBeginCapture");
        }
        let launched = if raw {
            // SAFETY: `stream` is the handle of a stream of the kernel's context; the buffers outlive the graph.
            unsafe { launcher.launch_raw(stream, xt, yt) }
        } else {
            launcher.launch(&gpu.stream, xt, yt)
        };
        unsafe {
            let end = sys::cuStreamEndCapture(stream, &mut graph);
            assert_eq!(end, sys::CUresult::CUDA_SUCCESS, "cuStreamEndCapture");
        }
        launched.expect("the launch is captured");
        assert!(gpu.download(&y).iter().all(|b| *b == 0), "a captured launch runs nothing: the output is untouched");

        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0),
                sys::CUresult::CUDA_SUCCESS,
                "cuGraphInstantiate"
            );
        }
        for run in 0..3 {
            // the graph computes the output again each time: clear it first
            gpu.stream.memset_zeros(&mut y.slice).unwrap();
            unsafe {
                assert_eq!(sys::cuGraphLaunch(exec, stream), sys::CUresult::CUDA_SUCCESS, "cuGraphLaunch");
            }
            let got = gpu.download(&y);
            assert_eq!(
                got, expect,
                "launch_raw {raw}, run {run}: the graph's output is Python's replay, byte for byte"
            );
        }
        unsafe {
            let _ = sys::cuGraphExecDestroy(exec);
            let _ = sys::cuGraphDestroy(graph);
        }
        gpu.stream.memset_zeros(&mut y.slice).unwrap();
    }
    println!(
        "rust gate: a launch captured in a CUDA graph (launch, and launch_raw) ran 3 times each and matched Python's replay"
    );
}

static RELEASE: AtomicBool = AtomicBool::new(false);

/// A host function for a stream: it returns when `RELEASE` is set, so everything queued behind it on the stream waits.
unsafe extern "C" fn hold_until_released(_: *mut c_void) {
    while !RELEASE.load(Ordering::Acquire) {
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// What the tests of launches on other streams share. Everything is allocated on `s1` and freed there (as cudarc frees a slice on the
/// stream it was allocated on, with `cuMemFreeAsync`); the launch under test is on `s2`, which is held back by a host function as a busy
/// stream would be; `s3` and `s4` are streams with other work. The launch is `y = gelu(x)` over bf16 1.5s (`ones`), and one of the two is freed
/// while it is queued and allocated again: the new memory for `x` is filled with 3.0s (`threes`), so a kernel that reads it by mistake
/// writes `gelu(3.0)` into `y`, which is compared with what it must be; the new memory for `y` is filled with `ones`, so a kernel that
/// writes it by mistake changes it. A kernel that read zeros, or wrote zeros over zeros, would hide the hazard.
struct Race {
    gpu: Gpu,
    s1: Arc<CudaStream>,
    s2: Arc<CudaStream>,
    s3: Arc<CudaStream>,
    s4: Arc<CudaStream>,
    launcher: generated::GeluErf,
    ones: Vec<u8>,
    threes: Vec<u8>,
    /// `gelu(ones)`, computed on one stream with nothing else going on.
    expect: Vec<u8>,
    shape: [usize; 1],
}

/// Which of the two slices of a launch is freed (and allocated again) while the launch is queued.
#[derive(Clone, Copy, Debug)]
enum Free {
    /// The input: the kernel must still read 1.5s.
    Input,
    /// The output: the kernel must not write into what is allocated in its place.
    Output,
}

impl Race {
    const N: usize = 4096;

    fn new() -> Self {
        let (gpu, manifest) = (Gpu::new(), manifest());
        let launcher = generated::GeluErf::load(&manifest, &gpu.ctx).unwrap();
        let (s1, s2, s3, s4) = (
            gpu.stream.clone(),
            gpu.ctx.new_stream().unwrap(),
            gpu.ctx.new_stream().unwrap(),
            gpu.ctx.new_stream().unwrap(),
        );
        let fill = |bits: u16| (0..Self::N).flat_map(move |_| bits.to_le_bytes()).collect::<Vec<u8>>();
        let (ones, threes) = (fill(0x3FC0), fill(0x4040)); // bf16 1.5 and 3.0
        let mut race = Self { gpu, s1, s2, s3, s4, launcher, ones, threes, expect: Vec::new(), shape: [Self::N] };
        let (x, mut y) = race.pair();
        race.gelu(&race.s1, &x, &mut y).unwrap();
        race.s1.synchronize().unwrap();
        race.expect = race.s1.clone_dtoh(&y).unwrap();
        assert!(race.expect != race.ones && race.expect != race.threes);
        race
    }

    /// A slice of `ones`, and a slice of zeros, on `s1`.
    fn pair(&self) -> (CudaSlice<u8>, CudaSlice<u8>) {
        let (x, y) = (self.s1.clone_htod(&self.ones).unwrap(), self.s1.alloc_zeros::<u8>(Self::N * 2).unwrap());
        self.s1.synchronize().unwrap();
        (x, y)
    }

    /// Hold `s2` back: nothing queued on it from now runs until the returned thread has released it (after 150 ms).
    fn hold(&self) -> std::thread::JoinHandle<()> {
        RELEASE.store(false, Ordering::Release);
        // SAFETY: the function only waits for an atomic and takes no argument.
        unsafe { result::stream::launch_host_function(self.s2.cu_stream(), hold_until_released, std::ptr::null_mut()) }
            .expect("a host function on the second stream");
        std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(150));
            RELEASE.store(true, Ordering::Release);
        })
    }

    /// `y = gelu(x)` on `stream`, through the safe launcher, with tensors made of the slices.
    fn gelu(&self, stream: &CudaStream, x: &CudaSlice<u8>, y: &mut CudaSlice<u8>) -> Result<(), Error> {
        self.gelu_of(stream, x, y, &self.shape)
    }

    fn gelu_of(
        &self,
        stream: &CudaStream,
        x: &CudaSlice<u8>,
        y: &mut CudaSlice<u8>,
        shape: &[usize],
    ) -> Result<(), Error> {
        self.launcher.launch(stream, TensorRef::<Bf16>::from_cuda(x, shape)?, TensorMut::<Bf16>::from_cuda(y, shape)?)
    }

    /// Free one of `x` and `y`, and `others`, on `s1` while the held-back launch has not run, allocate memory again in their place,
    /// release the stream, and say whether what the kernel did was not what it must have done.
    fn freed_and_reused(
        &self,
        free: Free,
        x: CudaSlice<u8>,
        y: CudaSlice<u8>,
        others: Vec<CudaSlice<u8>>,
        releaser: std::thread::JoinHandle<()>,
    ) -> bool {
        match free {
            Free::Input => {
                drop((x, others));
                let again = (0..3).map(|_| self.s1.clone_htod(&self.threes).unwrap()).collect::<Vec<_>>();
                releaser.join().unwrap();
                self.gpu.ctx.synchronize().unwrap();
                drop(again);
                self.s1.clone_dtoh(&y).unwrap() != self.expect // the kernel read what x held, not what was put there
            }
            Free::Output => {
                drop((y, others));
                let again = (0..3).map(|_| self.s1.clone_htod(&self.ones).unwrap()).collect::<Vec<_>>();
                releaser.join().unwrap();
                self.gpu.ctx.synchronize().unwrap();
                again.iter().any(|z| self.s1.clone_dtoh(z).unwrap() != self.ones) // the kernel wrote into what was put there
            }
        }
    }

    /// Run `round` 20 times with the input freed and 20 times with the output freed; none may have gone wrong.
    fn rounds(&self, what: &str, round: impl Fn(&Race, Free) -> bool) {
        let counts = [Free::Input, Free::Output].map(|free| (0..20).filter(|_| round(self, free)).count());
        println!(
            "rust gate: {what}: {} of 20 rounds wrong with the input freed, {} of 20 with the output freed",
            counts[0], counts[1]
        );
        assert_eq!(counts, [0, 0], "{what}: a kernel read or wrote memory that had been freed and allocated again");
    }
}

/// cudarc frees a `CudaSlice` on the stream it was allocated on, and orders the free after the launches that used it by the events it
/// records. A launch of slices allocated on `s1` and launched on `s2` (held back): the slices are freed on `s1` while the kernel has not
/// run, and allocated again. The launch makes `s1` wait for the kernel, so the new memory is not touched.
#[test]
fn a_launch_on_another_stream_is_ordered_against_the_free_of_its_slices() {
    let race = Race::new();
    race.rounds("a launch on a held-back second stream, its slices freed on the first", |r, free| {
        let (x, mut y) = r.pair();
        let releaser = r.hold();
        r.gelu(&r.s2, &x, &mut y).unwrap();
        r.freed_and_reused(free, x, y, vec![], releaser)
    });
}

/// (1) Making a tensor over the slice, and throwing it away, while the launch is queued. Making a tensor used to record on the slice's
/// single `read` event, replacing the record of the queued launch: the free then waited for the wrong point.
#[test]
fn a_tensor_made_and_thrown_away_while_a_launch_is_queued_changes_nothing() {
    let race = Race::new();
    race.rounds("a tensor over the slices, made and discarded while the launch is queued", |r, free| {
        let (x, mut y) = r.pair();
        let releaser = r.hold();
        r.gelu(&r.s2, &x, &mut y).unwrap();
        // (a tensor over `y`, which the queued launch writes, would make `s1` wait for that launch, as cudarc's own `device_ptr` does
        // when it gives the address of a slice that has a write pending: harmless, but it would hide what this is about)
        for _ in 0..3 {
            let _ = TensorRef::<Bf16>::from_cuda(&x, &r.shape).unwrap();
        }
        r.freed_and_reused(free, x, y, vec![], releaser)
    });
}

/// (2) A second launch on the same slices that a precondition refuses (a size that is not a multiple of 16), while the first is queued.
#[test]
fn a_second_launch_that_is_refused_while_a_launch_is_queued_changes_nothing() {
    let race = Race::new();
    race.rounds("a refused second launch while the first is queued", |r, free| {
        let (x, mut y) = r.pair();
        let mut y2 = r.s1.alloc_zeros::<u8>(Race::N * 2).unwrap();
        let releaser = r.hold();
        r.gelu(&r.s2, &x, &mut y).unwrap();
        // the refused launch reads the same x, and writes another slice (not `y`, which the first launch writes: see above)
        let e = r.gelu_of(&r.s2, &x, &mut y2, &[60]).unwrap_err();
        assert_eq!(e.precondition_kind(), Some(PreconditionKind::Divisible), "{e}");
        r.freed_and_reused(free, x, y, vec![y2], releaser)
    });
}

/// (3) A second reader of the same slice on a third stream, which runs at once: cudarc keeps one `read` event per slice, so its record
/// replaces the queued launch's, and a free that waited only for that one would not wait for the first.
#[test]
fn a_second_reader_on_a_third_stream_does_not_hide_the_first() {
    let race = Race::new();
    race.rounds("a second reader of the slice on a third stream", |r, free| {
        let (x, mut y) = r.pair();
        // the second reader's output is on its own stream: a kernel that writes a slice of another stream waits for what is on that
        // stream (see (5)), which would make this launch wait for the first
        let mut y3 = r.s3.alloc_zeros::<u8>(Race::N * 2).unwrap();
        r.s3.synchronize().unwrap();
        let releaser = r.hold();
        r.gelu(&r.s2, &x, &mut y).unwrap(); // queued behind the held-back stream
        r.gelu(&r.s3, &x, &mut y3).unwrap(); // runs at once, and is recorded on x after the first
        r.s3.synchronize().unwrap();
        r.freed_and_reused(free, x, y, vec![y3], releaser)
    });
}

/// (4) A writer of the slice on another stream while a reader is queued: building a `TensorMut` over the slice used to replace the
/// record of the queued reader, so the writer did not wait for it and the reader read what the writer wrote.
#[test]
fn a_writer_on_another_stream_waits_for_the_reader_that_is_queued() {
    let race = Race::new();
    let expect = race.expect.clone();
    let wrong = (0..20)
        .filter(|_| {
            let (mut x, mut y) = race.pair();
            let w = race.s1.clone_htod(&race.threes).unwrap();
            let releaser = race.hold();
            race.gelu(&race.s2, &x, &mut y).unwrap(); // the reader of x, queued
            race.gelu(&race.s3, &w, &mut x).unwrap(); // the writer of x, on another stream: it must wait for the reader
            releaser.join().unwrap();
            race.gpu.ctx.synchronize().unwrap();
            race.s1.clone_dtoh(&y).unwrap() != expect // the reader read what the writer wrote
        })
        .count();
    println!(
        "rust gate: a writer on a third stream while the reader on the second is queued: {wrong} of 20 rounds wrong"
    );
    assert_eq!(wrong, 0, "a writer on another stream did not wait for the reader that was queued");
}

/// (5) Two readers of the slice on two streams, then a writer on a third. cudarc's writer waits for the slice's last `read` record, which
/// is the second reader's (done by the time the writer is launched): it did not wait for the first reader, still queued on the
/// held-back stream, and the reader then read what the writer wrote. The first reader's output is on `s1` and the second's on its own
/// stream, so that the second runs at once.
#[test]
fn a_writer_on_a_third_stream_waits_for_both_readers_and_not_only_the_last() {
    let race = Race::new();
    // what the writer writes into `x`: gelu of the 3.0s, computed on one stream with nothing else going on
    let written = {
        let w_in = race.s1.clone_htod(&race.threes).unwrap();
        let mut w_out = race.s1.alloc_zeros::<u8>(Race::N * 2).unwrap();
        race.gelu(&race.s1, &w_in, &mut w_out).unwrap();
        race.s1.synchronize().unwrap();
        race.s1.clone_dtoh(&w_out).unwrap()
    };
    let wrong = (0..20)
        .filter(|_| {
            let (mut x, mut y1) = race.pair();
            let mut y2 = race.s3.alloc_zeros::<u8>(Race::N * 2).unwrap();
            let w = race.s1.clone_htod(&race.threes).unwrap();
            race.s1.synchronize().unwrap();
            race.s3.synchronize().unwrap();
            let releaser = race.hold();
            race.gelu(&race.s2, &x, &mut y1).unwrap(); // reader 1 of x, queued
            race.gelu(&race.s3, &x, &mut y2).unwrap(); // reader 2 of x, runs at once: cudarc's `read` record of x is now this one
            race.s3.synchronize().unwrap();
            race.gelu(&race.s4, &w, &mut x).unwrap(); // the writer of x: it must wait for reader 1 as well
            releaser.join().unwrap();
            race.gpu.ctx.synchronize().unwrap();
            let read_what_was_written = race.s1.clone_dtoh(&y1).unwrap() != race.expect;
            let writer_did_not_write = race.s1.clone_dtoh(&x).unwrap() != written;
            read_what_was_written || writer_did_not_write
        })
        .count();
    println!("rust gate: a writer on a third stream after two readers on two streams: {wrong} of 20 rounds wrong");
    assert_eq!(wrong, 0, "a writer did not wait for a reader that was not the last one recorded on the slice");
}

/// A safe `launch` (or `launch_raw`) of tensors made of cudarc slices on a stream that is capturing is an error, in a context that
/// tracks events (it has made a stream of its own): nothing is captured and nothing is launched, and the stream works afterwards.
/// The alternative is a graph that holds the slices' addresses and nothing that keeps them alive.
#[test]
fn a_safe_launch_of_slices_on_a_capturing_stream_is_an_error_and_not_a_graph() {
    let (gpu, manifest, cases) = (Gpu::new(), manifest(), cases());
    assert!(gpu.ctx.is_in_multi_stream_mode(), "this context has made a stream of its own: cudarc tracks events");
    let case = cases["cases"].as_array().unwrap().iter().find(|c| c["launcher"] == "GeluErf").expect("a GeluErf case");
    let expect = read(&gate_dir().join(case["tensors"][1]["expect"].as_str().unwrap()));
    let mut tensors = tensors_of(&gpu, case).into_iter();
    let ((_, x), (_, mut y)) = (tensors.next().unwrap(), tensors.next().unwrap());
    let mut again = tensors_of(&gpu, case).into_iter();
    let ((_, x2), (_, mut y2)) = (again.next().unwrap(), again.next().unwrap());
    let launcher = generated::GeluErf::load(&manifest, &gpu.ctx).unwrap();
    gpu.stream.synchronize().unwrap();

    // the tensors are made before the capture begins: making one is not what is under test
    let (xt, yt) = (r::<Bf16>(&x).unwrap(), m::<Bf16>(&mut y).unwrap());
    let (xt2, yt2) = (r::<Bf16>(&x2).unwrap(), m::<Bf16>(&mut y2).unwrap());
    gpu.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
    let refused = launcher.launch(&gpu.stream, xt, yt);
    // SAFETY: the stream is the kernel's, and the call is refused before it does anything (slices on a capturing stream).
    let refused_raw = unsafe { launcher.launch_raw(gpu.stream.cu_stream(), xt2, yt2) };
    let ended = gpu.stream.end_capture(sys::CUgraphInstantiate_flags(0));
    let e = refused.expect_err("the launch of slices was captured");
    assert!(matches!(&e, Error::Launch(why) if why.contains("capturing") && why.contains("launch_raw")), "{e:?}");
    let e_raw = refused_raw.expect_err("the raw launch of slices was captured");
    assert!(matches!(&e_raw, Error::Launch(why) if why.contains("capturing")), "{e_raw:?}");
    if let Ok(Some(graph)) = ended {
        graph.launch().unwrap(); // whatever was captured (nothing) runs
    }

    // nothing was captured, nothing was launched, and the stream works
    assert!(gpu.download(&y).iter().all(|b| *b == 0) && gpu.download(&y2).iter().all(|b| *b == 0));
    launcher.launch(&gpu.stream, r::<Bf16>(&x).unwrap(), m::<Bf16>(&mut y).unwrap()).unwrap();
    assert_eq!(gpu.download(&y), expect, "and the next launch on the stream is Python's replay, byte for byte");
    println!("rust gate: a safe launch of slices on a capturing stream: {e}");
}

/// The same in a context that never made a stream of its own and uses `ctx.per_thread_stream()`: cudarc does not track events there, so
/// no wait of its can make the driver refuse the launch, and the kernel used to be captured with the slices' addresses. `CudaGraph::launch`
/// is safe, so a replay after the slices are freed wrote into memory that something else had been given. (Since the review of M3.2 the
/// per-thread default stream is refused by every safe launch, captured or not: both launches below are refused, for that reason.)
#[test]
fn a_safe_launch_of_slices_on_a_capturing_per_thread_stream_is_an_error_and_not_a_graph() {
    let manifest = manifest();
    let ctx = CudaContext::new(0).expect("a CUDA context on device 0");
    let s = ctx.per_thread_stream();
    assert!(!ctx.is_in_multi_stream_mode(), "this context never made a stream of its own: cudarc tracks nothing in it");
    let launcher = generated::GeluErf::load(&manifest, &ctx).unwrap();
    let n = Race::N;
    let ones = (0..n).flat_map(|_| 0x3FC0u16.to_le_bytes()).collect::<Vec<u8>>(); // bf16 1.5
    let shape = [n];
    let x = s.clone_htod(&ones).unwrap();
    let mut y = s.alloc_zeros::<u8>(n * 2).unwrap();
    s.synchronize().unwrap();

    // outside a capture the launch is refused too: the per-thread default stream is refused by every safe launch
    let (xt, yt) =
        (TensorRef::<Bf16>::from_cuda(&x, &shape).unwrap(), TensorMut::<Bf16>::from_cuda(&mut y, &shape).unwrap());
    let e = launcher.launch(&s, xt, yt).expect_err("a launch on the per-thread default stream");
    assert!(e.to_string().contains("per-thread default stream"), "{e}");

    let (xt, yt) =
        (TensorRef::<Bf16>::from_cuda(&x, &shape).unwrap(), TensorMut::<Bf16>::from_cuda(&mut y, &shape).unwrap());
    s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
    let refused = launcher.launch(&s, xt, yt);
    let ended = s.end_capture(sys::CUgraphInstantiate_flags(0));

    // free the slices, allocate memory in their place (filled with values the kernel would change), and replay what was captured
    drop((x, y));
    let reused = (0..4).map(|_| s.clone_htod(&ones).unwrap()).collect::<Vec<_>>();
    s.synchronize().unwrap();
    if let Ok(Some(graph)) = ended {
        graph.launch().unwrap();
    }
    s.synchronize().unwrap();
    let changed = reused.iter().filter(|z| s.clone_dtoh(*z).unwrap() != ones).count();
    println!(
        "rust gate: a safe launch of slices on a capturing per-thread stream: {refused:?}; the replay changed {changed} of 4 reused buffers"
    );
    assert_eq!(
        changed, 0,
        "a graph captured from a launch of slices wrote into memory allocated after they were freed"
    );
    let e = refused.expect_err("the launch of slices was captured");
    assert!(matches!(&e, Error::Launch(why) if why.contains("per-thread default stream")), "{e:?}");
}

/// The per-thread default stream is refused by every safe launch (the review of M3.2): its handle, `CU_STREAM_PER_THREAD`, is 0x2 in every
/// thread and names another stream in each, so a slice allocated on thread A's per-thread stream and launched on thread B's looked like a
/// slice of the launch stream, neither the wait of A's stream for the kernel nor the wait of the writer for A's stream was made, and the slice
/// was freed (and its memory reused) under the kernel: the reviewer's repro wrote into reallocated memory in 10 of 10 rounds. Here it is
/// refused and writes nothing, and so is every other use of the handle: as the launch stream on one thread, as the owner of a slice launched
/// on a stream of `new_stream`, for a GEMM. The legacy default stream (`ctx.default_stream()`) launches.
#[test]
fn the_per_thread_default_stream_is_refused() {
    let (gpu, manifest) = (Gpu::new(), manifest());
    let launcher = generated::GeluErf::load(&manifest, &gpu.ctx).unwrap();
    let n = Race::N;
    let ones = (0..n).flat_map(|_| 0x3FC0u16.to_le_bytes()).collect::<Vec<u8>>(); // bf16 1.5
    let shape = [n];
    let per_thread = |e: Result<(), Error>, what: &str| {
        let e = e.expect_err(what);
        assert!(matches!(&e, Error::Launch(why) if why.contains("per-thread default stream")), "{what}: {e:?}");
    };
    // -- the repro: the slices are thread A's (allocated on its per-thread stream), the launch is thread B's, on its per-thread stream
    let a = gpu.ctx.per_thread_stream();
    let x = a.clone_htod(&ones).unwrap();
    let mut y = a.alloc_zeros::<u8>(n * 2).unwrap();
    a.synchronize().unwrap();
    let launched = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let b = gpu.ctx.per_thread_stream();
                launcher.launch(
                    &b,
                    TensorRef::<Bf16>::from_cuda(&x, &shape)?,
                    TensorMut::<Bf16>::from_cuda(&mut y, &shape)?,
                )
            })
            .join()
            .unwrap()
    });
    per_thread(launched, "a launch on thread B's per-thread stream of thread A's slices");
    // -- on one thread: the per-thread stream as the launch stream, and as the owner of slices launched elsewhere
    let (xs, mut ys) = (gpu.stream.clone_htod(&ones).unwrap(), gpu.stream.alloc_zeros::<u8>(n * 2).unwrap());
    let refused = launcher.launch(
        &a,
        TensorRef::<Bf16>::from_cuda(&xs, &shape).unwrap(),
        TensorMut::<Bf16>::from_cuda(&mut ys, &shape).unwrap(),
    );
    per_thread(refused, "a launch on the per-thread stream of slices of a stream of new_stream");
    let refused = launcher.launch(
        &gpu.stream,
        TensorRef::<Bf16>::from_cuda(&x, &shape).unwrap(),
        TensorMut::<Bf16>::from_cuda(&mut y, &shape).unwrap(),
    );
    per_thread(refused, "a launch on a stream of new_stream of slices of the per-thread stream");
    gpu.ctx.synchronize().unwrap();
    assert!(a.clone_dtoh(&y).unwrap().iter().all(|b| *b == 0), "a refused launch wrote its output");
    assert!(gpu.stream.clone_dtoh(&ys).unwrap().iter().all(|b| *b == 0), "a refused launch wrote its output");
    // -- a GEMM (the same ordering, `enqueue_gemm`)
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let cases = cases();
    let case =
        cases_where(&cases, |c| is_bf16_gemm(c) && tensors_json(c).len() == 3).into_iter().next().expect("a GEMM case");
    let gemm = manifest.gemm(&gpu.ctx, case["stem"].as_str().unwrap(), &[], arch).unwrap();
    let mut workspace = gemm.alloc_workspace(&gpu.stream).unwrap();
    let mut tensors = tensors_of(&gpu, &case);
    let ws_shape = [workspace.len()];
    let mut args: Vec<TensorArg<'_>> = Vec::new();
    let last = tensors.len() - 1;
    for (i, (_, buf)) in tensors.iter_mut().enumerate() {
        args.push(if i == last { m::<Bf16>(buf).unwrap().into_arg() } else { r::<Bf16>(buf).unwrap().into_arg() });
    }
    args.push(TensorMut::<U8>::from_cuda(&mut workspace, &ws_shape).unwrap().into_arg());
    per_thread(gemm.launch(&a, &mut args), "a GEMM on the per-thread stream");
    drop(args);
    // -- the legacy default stream is one stream per context: it launches
    let legacy = gpu.ctx.default_stream();
    launcher
        .launch(
            &legacy,
            TensorRef::<Bf16>::from_cuda(&xs, &shape).unwrap(),
            TensorMut::<Bf16>::from_cuda(&mut ys, &shape).unwrap(),
        )
        .expect("the legacy default stream launches");
    gpu.ctx.synchronize().unwrap();
    assert!(gpu.stream.clone_dtoh(&ys).unwrap() != vec![0u8; n * 2]);
    println!(
        "rust gate: the per-thread default stream is refused (across threads, as the launch stream, as a slice's owner, for a GEMM)"
    );
}

/// `launch_raw` makes the kernel's context current for the call, and puts back what was current: nothing, on a thread that had no
/// context; and another device's context, when there is one.
#[test]
fn launch_raw_puts_back_the_current_context() {
    let (gpu, manifest) = (Gpu::new(), manifest());
    let launcher = generated::GeluErf::load(&manifest, &gpu.ctx).unwrap();
    let case = cases()["cases"].as_array().unwrap().iter().find(|c| c["launcher"] == "GeluErf").cloned().unwrap();
    let mut tensors = tensors_of(&gpu, &case).into_iter();
    let ((_, x), (_, y)) = (tensors.next().unwrap(), tensors.next().unwrap());
    let expect = read(&gate_dir().join(case["tensors"][1]["expect"].as_str().unwrap()));
    let stream = gpu.stream.cu_stream() as usize;
    let devices = CudaContext::device_count().unwrap();

    // the regions are made here, on the thread that has the context: `device_ptr` binds it, and the thread below must start with none
    // SAFETY: the buffers outlive the launches, which are waited for below; nothing else uses them meanwhile.
    let (xr, yr) = unsafe { (gpu.region(&x, x.nbytes()), gpu.region(&y, y.nbytes())) };
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                assert!(result::ctx::get_current().unwrap().is_none(), "a new thread has no current context");
                let args = |xr, yr| {
                    [
                        TensorRef::<Bf16>::new(xr, &x.shape).unwrap().into_arg(),
                        TensorMut::<Bf16>::new(yr, &y.shape).unwrap().into_arg(),
                    ]
                };
                // SAFETY: the stream is the kernel's; the memory is what the regions say, and stays until the join.
                unsafe { launcher.kernel().launch_raw(stream as sys::CUstream, &args(xr, yr)) }.unwrap();
                assert!(
                    result::ctx::get_current().unwrap().is_none(),
                    "nothing was current before, and nothing is after"
                );

                // a call that is refused (a read-only tensor where the kernel writes) leaves the current context alone as well
                let read_only = [
                    TensorRef::<Bf16>::new(xr, &x.shape).unwrap().into_arg(),
                    TensorRef::<Bf16>::new(yr, &y.shape).unwrap().into_arg(),
                ];
                // SAFETY: as above (nothing is launched: the call is refused first).
                let e = unsafe { launcher.kernel().launch_raw(stream as sys::CUstream, &read_only) }.unwrap_err();
                assert_eq!(e.precondition_kind(), Some(PreconditionKind::Access));
                assert!(result::ctx::get_current().unwrap().is_none());

                if devices > 1 {
                    let other = CudaContext::new(1).unwrap(); // makes device 1's context current on this thread
                    let before = result::ctx::get_current().unwrap();
                    assert_eq!(before, Some(other.cu_ctx()));
                    // SAFETY: as above.
                    unsafe { launcher.kernel().launch_raw(stream as sys::CUstream, &args(xr, yr)) }.unwrap();
                    assert_eq!(
                        result::ctx::get_current().unwrap(),
                        before,
                        "the other device's context is current again"
                    );
                }
                // the kernel's own context current: it stays
                gpu.ctx.bind_to_thread().unwrap();
                let own = result::ctx::get_current().unwrap();
                // SAFETY: as above.
                unsafe { launcher.kernel().launch_raw(stream as sys::CUstream, &args(xr, yr)) }.unwrap();
                assert_eq!(result::ctx::get_current().unwrap(), own);
            })
            .join()
            .unwrap();
    });
    assert_eq!(gpu.download(&y), expect, "and the launches computed what Python's replay did");
    println!("rust gate: launch_raw restores the current context ({devices} device(s))");
}

/// `Manifest::kernel`, `Manifest::gemm`, and `Manifest::conv` bind `ctx` on a thread with no current context and restore `None` afterwards.
#[test]
fn manifest_load_binds_and_restores_current_context() {
    let gpu = Gpu::new();
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let manifest_dir = gate_dir().join(cases()["manifest"].as_str().unwrap());
    let fresh = Manifest::load(&manifest_dir, Pin::Digest(generated::MANIFEST_DIGEST)).unwrap();
    let first_kernel =
        fresh.entries().iter().find(|e| e.arch == arch.to_string()).expect("manifest has a kernel").stem.clone();
    let first_gemm = fresh.library().iter().find(|e| e.arch == arch.to_string()).map(|e| e.stem.clone());
    let first_conv = fresh.convolutions().iter().find(|e| e.arch == arch.to_string()).map(|e| e.stem.clone());

    // Keep loaded handles alive until the cold thread finishes its assertions: dropping a `Gemm`/`Conv`
    // drops cudarc streams/events whose destructors bind the context without restoring it.
    let (_k, _g, _c) = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                assert!(result::ctx::get_current().unwrap().is_none(), "a new thread has no current context");
                let k = fresh
                    .kernel(&gpu.ctx, &first_kernel, &[], arch)
                    .expect("Manifest::kernel binds ctx on cold thread");
                assert!(result::ctx::get_current().unwrap().is_none(), "Manifest::kernel restores no current context");
                let g = first_gemm.as_deref().map(|stem| {
                    let g = fresh.gemm(&gpu.ctx, stem, &[], arch).expect("Manifest::gemm binds ctx on cold thread");
                    assert!(
                        result::ctx::get_current().unwrap().is_none(),
                        "Manifest::gemm restores no current context"
                    );
                    g
                });
                let c = first_conv.as_deref().map(|stem| {
                    let c = fresh.conv(&gpu.ctx, stem, &[], arch).expect("Manifest::conv binds ctx on cold thread");
                    assert!(
                        result::ctx::get_current().unwrap().is_none(),
                        "Manifest::conv restores no current context"
                    );
                    c
                });
                assert!(fresh.kernel(&gpu.ctx, "no_such_kernel_stem", &[], arch).is_err());
                assert!(result::ctx::get_current().unwrap().is_none(), "error path also preserves no current context");
                (k, g, c)
            })
            .join()
            .unwrap()
    });
    println!("rust gate: Manifest::kernel/gemm/conv bind and restore current context on a cold thread");
}

// -- manifest schema 3: views, device scalars, prebuilt binaries and the library section ---------------------------------------------------

fn cases_where(cases: &Value, keep: impl Fn(&Value) -> bool) -> Vec<Value> {
    cases["cases"].as_array().unwrap().iter().filter(|c| keep(c)).cloned().collect()
}

fn tensors_json(case: &Value) -> &Vec<Value> {
    case["tensors"].as_array().unwrap()
}

fn has_view(case: &Value) -> bool {
    tensors_json(case).iter().any(|t| t.get("strides").is_some())
}

fn has_device_scalar(case: &Value) -> bool {
    tensors_json(case).iter().any(|t| t["shape"].as_array().is_some_and(|s| s.is_empty()))
}

fn is_gemm(case: &Value) -> bool {
    case["kind"] == "gemm"
}

/// A GEMM of the form of tilefish 0.0.5 (bf16 in and out, TN): the tests that build their own bf16 operands take one of these.
fn is_bf16_gemm(case: &Value) -> bool {
    is_gemm(case)
        && tensors_json(case).iter().all(|t| t["dtype"] == "bf16")
        && tensors_json(case)[1]["shape"][1] == tensors_json(case)[0]["shape"][1]
}

fn element_size(dtype: &str) -> u64 {
    match dtype {
        "bf16" | "f16" => 2,
        "f32" | "i32" => 4,
        "i64" => 8,
        _ => 1,
    }
}

/// What the gate holds, by the feature of schema 3 each case is about: the claim is that every one of them is launched by Rust and the bytes it
/// leaves are the bytes Python's replay left (that is `byte_identity`), so a gate that does not hold them says so here.
#[test]
fn the_gate_has_a_case_for_every_feature_of_schema_3() {
    let cases = cases();
    let all = cases_where(&cases, |_| true);
    let views = cases_where(&cases, has_view);
    let device_scalars = cases_where(&cases, has_device_scalar);
    let gemms = cases_where(&cases, is_gemm);
    let biased = cases_where(&cases, |c| is_gemm(c) && tensors_json(c).len() == 4);
    // an unaligned view: one whose first element is not on a 16-byte boundary
    let unaligned = cases_where(&cases, |c| {
        tensors_json(c).iter().any(|t| {
            t.get("offset")
                .is_some_and(|o| !(o.as_u64().unwrap() * element_size(t["dtype"].as_str().unwrap())).is_multiple_of(16))
        })
    });
    let ms: std::collections::BTreeSet<u64> =
        gemms.iter().map(|c| tensors_json(c)[0]["shape"][0].as_u64().unwrap()).collect();
    println!(
        "rust gate: {} cases: {} of views ({} of them starting off a 16-byte boundary), {} of device scalars, {} of GEMMs ({} with a bias; M in {:?})",
        all.len(),
        views.len(),
        unaligned.len(),
        device_scalars.len(),
        gemms.len(),
        biased.len(),
        ms
    );
    assert!(views.len() >= 30 && !unaligned.is_empty(), "the strided cases of the gate");
    assert!(device_scalars.len() >= 7, "the device scalar cases of the gate");
    assert!(
        !gemms.is_empty() && !biased.is_empty() && [32, 64, 320].iter().all(|m| ms.contains(m)),
        "the GEMM cases of the gate"
    );
    // the prebuilt binaries: PTX with fixed arguments of each type, and a cubin
    let stems: std::collections::BTreeSet<String> =
        all.iter().map(|c| c["stem"].as_str().unwrap().to_owned()).collect();
    for stem in ["gelu_ptx", "softmax_ptx", "axpy_ptx", "strided_copy", "axpy_cubin"] {
        assert!(stems.contains(stem), "the gate has no case of the prebuilt binary {stem}: {stems:?}");
    }
}

/// What M3.3 added is in the gate: one hand-written kernel compiled without and with FMA contraction (`enable_fp_fusion` of its
/// declaration, in the options of its entry), a kernel that reads three views with one stride pair (`StrideOf(("q", "k", "v"), axis)`),
/// given the q, k and v of one fused tensor and three tensors of their own, and a `[B]` mask made from a device scalar whose `B` only the
/// `Out` tensor determines; `byte_identity` holds their bytes to Python's.
#[test]
fn the_gate_has_a_case_for_every_feature_of_m3_3() {
    let cases = cases();
    let arch = cases["arch"].as_str().unwrap().to_owned();
    let stems: std::collections::BTreeSet<String> =
        cases_where(&cases, |_| true).iter().map(|c| c["stem"].as_str().unwrap().to_owned()).collect();
    let manifest = manifest();
    for (stem, fused) in [("fma_plain", false), ("fma_fused", true)] {
        assert!(stems.contains(stem), "the gate has no case of {stem}: {stems:?}");
        let entry = manifest.entry(stem, &arch).expect("the gate's manifest has the entry");
        assert_eq!(entry.enable_fp_fusion, Some(fused), "{stem}: the contraction its binary was compiled with");
    }
    for stem in ["qkv_sum", "qkv_sum16"] {
        let shared = cases_where(&cases, |c| {
            c["stem"] == stem
                && tensors_json(c)[..3].iter().all(|t| t["strides"] == serde_json::json!([768, 64, 1]))
                && tensors_json(c)[..3].iter().map(|t| t["offset"].as_u64().unwrap()).collect::<Vec<_>>()
                    == [0, 256, 512]
        });
        assert!(shared.len() >= 3, "{stem}: the gate has no case of the q, k and v of one fused tensor");
        let entry = manifest.entry(stem, &arch).expect("the gate's manifest has the entry");
        let carried = entry
            .params
            .iter()
            .filter_map(|p| match &p.kind {
                tilefish::ParamKind::Scalar { stride_of, .. } if !stride_of.is_empty() => Some(stride_of.len()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(carried, [3, 3], "{stem}: two stride scalars, each the stride of three views");
    }
    for (stem, sizes) in [("key_mask", &[8u64, 24][..]), ("key_mask_any", &[1, 130, 1000][..])] {
        let masks: std::collections::BTreeSet<u64> = cases_where(&cases, |c| c["stem"] == stem)
            .iter()
            .map(|c| tensors_json(c)[0]["shape"][0].as_u64().unwrap())
            .collect();
        assert!(
            sizes.iter().all(|b| masks.contains(b)),
            "{stem}: the gate has masks of {masks:?} keys, not every one of {sizes:?}"
        );
        // no tensor the kernel reads has B: the mask is the first tensor, the device scalar the second
        let entry = manifest.entry(stem, &arch).expect("the gate's manifest has the entry");
        let reads_b = entry.params.iter().any(
            |p| matches!(&p.kind, tilefish::ParamKind::Pointer { access: Access::In, shape, .. } if !shape.is_empty()),
        );
        assert!(!reads_b, "{stem}: the kernel reads no tensor that has B");
    }
}

/// A Gluon kernel (`@tilefish.extern(gluon=...)`, `python/tests/gluon_kernels.py`) is a `triton` entry like any other, whose source digest is of
/// the TTGIR Gluon's frontend builds (`tilefish.gluon-ir.v1`). The gate runs `row_dot` and `row_dot_fma` (a layout-pinned row reduction, without and
/// with FMA contraction) for each bucket of their columns, over the two halves of one tensor (two views read with one `i32` row stride) and over two
/// tensors of their own; `byte_identity` holds their bytes to Python's. A committed fixture has no Gluon kernel: with one as the manifest there is
/// nothing to check here.
#[test]
fn the_gate_has_a_gluon_kernel() {
    let cases = cases();
    if cases["manifest"] != "manifest" {
        eprintln!("the gate runs a committed fixture, which has no Gluon kernel");
        return;
    }
    let arch = cases["arch"].as_str().unwrap().to_owned();
    let manifest = manifest();
    for op in ["row_dot", "row_dot_fma"] {
        for c in [128u64, 256] {
            let stem = format!("{op}.Cb{c}");
            let entry = manifest.entry(&stem, &arch).unwrap_or_else(|| panic!("the gate's manifest has no {stem}"));
            assert_eq!(entry.kind, tilefish::EntryKind::Triton, "{stem}");
            assert_eq!(entry.source_digest_kind.as_deref(), Some("tilefish.gluon-ir.v1"), "{stem}");
            assert_eq!(entry.enable_fp_fusion, Some(op == "row_dot_fma"), "{stem}");
            match &entry.param("s_row").expect("the row stride").kind {
                tilefish::ParamKind::Scalar { ty, stride_of, .. } => {
                    assert_eq!(
                        (*ty, stride_of.len()),
                        (tilefish::ScalarType::I32, 2),
                        "{stem}: one i32 stride of two views"
                    )
                }
                other => panic!("{stem}: s_row is {other:?}"),
            }
            let halves = cases_where(&cases, |cs| {
                cs["stem"] == stem.as_str()
                    && tensors_json(cs)[..2].iter().all(|t| t["strides"] == serde_json::json!([2 * c, 1]))
                    && tensors_json(cs)[..2].iter().map(|t| t["offset"].as_u64().unwrap()).collect::<Vec<_>>() == [0, c]
            });
            assert!(halves.len() >= 3, "{stem}: the gate has no case of the two halves of one tensor");
        }
    }
}

/// An operator with an implementation per architecture (`@tilefish.extern(by_arch=...)`, `python/tests/per_arch_kernels.py`): its entry in the gate's
/// manifest is the implementation the device's architecture selects (`"sm_103"` on sm_103, `"sm_120"` on sm_120, `"fallback"` elsewhere), read
/// into `Entry::implementation`; it is launched like any entry (`byte_identity` holds its bytes to Python's, which `rust_gate.py` holds to those of
/// that tiling declared alone). A committed fixture has none.
#[test]
fn the_gate_has_an_implementation_per_architecture() {
    let cases = cases();
    if cases["manifest"] != "manifest" {
        eprintln!("the gate runs a committed fixture, which has no operator with an implementation per architecture");
        return;
    }
    let arch = cases["arch"].as_str().unwrap().to_owned();
    let entry = manifest().entry("row_sum", &arch).cloned().expect("the gate's manifest has row_sum");
    let want = if arch == "sm_103" || arch == "sm_120" { arch.as_str() } else { tilefish::IMPLEMENTATION_FALLBACK };
    assert_eq!(entry.implementation.as_deref(), Some(want));
    let ran = cases_where(&cases, |c| c["stem"] == "row_sum").len();
    assert!(ran >= 5, "the gate has {ran} cases of row_sum");
    println!(
        "rust gate: row_sum on {arch} is the implementation {want:?} ({} warps, grid {}): {ran} cases",
        entry.num_warps.unwrap_or(0),
        entry.grid
    );
}

/// Generated ops (`tilefish.im2col1d` in its two column orders and `tilefish.col2im1d` in its two column orders and layouts, whose Triton tilefish
/// writes from a template: `python/tests/host_ops.py`, `generated_ops`) are strided externs to the Rust host: their entries carry the sha256 of the
/// generated source, and `byte_identity` launches them over views like any entry (`rust_gate.py` holds Python's bytes to the patches computed on
/// the bits, and those of `col2im1d` to `F.fold` on CUDA and to its torch reference). `col2im1d` adds, and its entries record that Triton was asked
/// for no FMA contraction (`enable_fp_fusion` false). A committed fixture has none.
#[test]
fn the_gate_has_generated_ops() {
    let cases = cases();
    if cases["manifest"] != "manifest" {
        eprintln!("the gate runs a committed fixture, which has no generated op");
        return;
    }
    let arch = cases["arch"].as_str().unwrap().to_owned();
    let manifest = manifest();
    let stems = [
        "im2col1d_bf16_k7_s1_d3_p18x0_tap_c256",
        "im2col1d_bf16_k3_s2_d1_p2x5_channel",
        "col2im1d_f32_k4_s2_d1_p1x1_op0_channel_ncl_bias",
        "col2im1d_bf16_k7_s3_d2_p2x5_op1_tap_nlc_c64",
    ];
    for stem in stems {
        let entry = manifest.entry(stem, &arch).unwrap_or_else(|| panic!("the gate's manifest has no {stem}"));
        assert!(entry.source_sha256.is_some(), "{stem}: the sha256 of the generated source");
        if stem.starts_with("col2im1d") {
            assert_eq!(entry.enable_fp_fusion, Some(false), "{stem}: compiled without FMA contraction");
        }
        let of_stem = cases_where(&cases, |c| c["stem"] == stem);
        let views = of_stem.iter().filter(|c| has_view(c)).count();
        assert!(of_stem.len() >= 3 && views >= 3, "{stem}: {} cases, {views} of them over views", of_stem.len());
        println!("rust gate: the generated op {stem}: {} cases, {views} of them over views", of_stem.len());
    }
}

/// Lowered kernels that read an operand broadcast along an axis that is not a leading one (`python/tests/broadcast_cases.py`, `host_ops.broadcast_ops`):
/// a `[4, 1, L]` mask of the keys over `[4, L, L]` scores, a `[K, 1, D]` row over `[K, T, D]` and a causal mask from the lane's coordinates. The lane's
/// offset in the operand needs the sizes of the kernel's axes, which the binary takes as runtime scalars of the dimensions (`size_L` is the
/// dimension `L`): the Rust host derives them from the shapes like any dimension scalar, and `byte_identity` holds the bytes to Python's (which
/// `rust_gate.py` holds to torch's broadcasting). A committed fixture has none.
#[test]
fn the_gate_has_broadcasts_along_any_axis() {
    let cases = cases();
    if cases["manifest"] != "manifest" {
        eprintln!("the gate runs a committed fixture, which has no broadcast along a middle axis");
        return;
    }
    let arch = cases["arch"].as_str().unwrap().to_owned();
    let manifest = manifest();
    for (stem, sizes) in [
        ("key_mask_heads", &["size_L"][..]),
        ("middle_rows", &["size_T", "size_D"][..]),
        ("causal_heads", &["size_L"][..]),
    ] {
        let entry = manifest.entry(stem, &arch).unwrap_or_else(|| panic!("the gate's manifest has no {stem}"));
        for name in sizes {
            match &entry.param(name).unwrap_or_else(|| panic!("{stem}: no {name}")).kind {
                tilefish::ParamKind::Scalar { ty, dim, count_of, stride_of } => {
                    assert_eq!(
                        (*ty, dim.as_str()),
                        (tilefish::ScalarType::I32, &name[5..]),
                        "{stem}: {name} is the dimension"
                    );
                    assert!(
                        count_of.is_none() && stride_of.is_empty(),
                        "{stem}: {name} is a dimension, not a count or a stride"
                    );
                }
                other => panic!("{stem}: {name} is {other:?}"),
            }
        }
        let n = cases_where(&cases, |c| c["stem"] == stem).len();
        assert!(n >= 3, "{stem}: {n} cases");
        println!("rust gate: the broadcast along a middle axis {stem}: {n} cases");
    }
}

/// Lowered kernels in IEEE math (`python/tests/ieee_cases.py`, `host_ops.ieee_ops`; note 13 of `tilefish.lower`): their binaries hold inline PTX
/// (CUDA's `expf`, `sqrtf`, `rsqrtf`, IEEE division, torch's silu) and are entries like any other, with the sha256 of the generated source; a
/// row kernel in IEEE math without contraction has one per bucket. `byte_identity` holds their bytes to Python's (which `rust_gate.py` holds to
/// torch's). A committed fixture has none.
#[test]
fn the_gate_has_kernels_in_ieee_math() {
    let cases = cases();
    if cases["manifest"] != "manifest" {
        eprintln!("the gate runs a committed fixture, which has no kernel in IEEE math");
        return;
    }
    let arch = cases["arch"].as_str().unwrap().to_owned();
    let manifest = manifest();
    for stem in ["math_ieee", "div_ieee", "periodic.Db96", "periodic.Db1000"] {
        let entry = manifest.entry(stem, &arch).unwrap_or_else(|| panic!("the gate's manifest has no {stem}"));
        assert!(entry.source_sha256.is_some(), "{stem}: the sha256 of the generated source");
        let n = cases_where(&cases, |c| c["stem"] == stem).len();
        assert!(n >= 2, "{stem}: {n} cases");
        println!("rust gate: the kernel in IEEE math {stem}: {n} cases");
    }
    let periodic = manifest.entry("periodic.Db96", &arch).unwrap();
    assert_eq!(periodic.enable_fp_fusion, Some(false), "periodic: no contraction");
}

/// Lowered kernels of `tilefish.tanh` (`python/tests/tanh_cases.py`, `host_ops.tanh_ops`; note 14 of `tilefish.lower`): libdevice's `tanhf`, inlined
/// into the binary (built with flush to zero), elementwise on random bit patterns and as a row kernel of bf16 activations in IEEE math. Entries
/// like any other; `byte_identity` holds their bytes to Python's (which `rust_gate.py` holds to torch's `tanh`, a subnormal argument aside in the
/// default math). A committed fixture has none.
#[test]
fn the_gate_has_tanh() {
    let cases = cases();
    if cases["manifest"] != "manifest" {
        eprintln!("the gate runs a committed fixture, which has no tanh");
        return;
    }
    let arch = cases["arch"].as_str().unwrap().to_owned();
    let manifest = manifest();
    for stem in ["tanh_fast", "tanh_rows"] {
        let entry = manifest.entry(stem, &arch).unwrap_or_else(|| panic!("the gate's manifest has no {stem}"));
        assert!(entry.source_sha256.is_some(), "{stem}: the sha256 of the generated source");
        let n = cases_where(&cases, |c| c["stem"] == stem).len();
        assert!(n >= 3, "{stem}: {n} cases");
        println!("rust gate: the tanh kernel {stem}: {n} cases");
    }
}

/// Lowered kernels of the primitives of notes 15 to 17 of `tilefish.lower` (`python/tests/primitive_cases.py`, `host_ops.primitive_ops`): CUDA's
/// `erff` in IEEE math, an `fma`, CUDA's negation and an rmsnorm whose sum of squares is an ordered `fma` sum; `byte_identity` holds their bytes to
/// Python's (which `rust_gate.py` holds to the exact reference). The export records the CUDA math functions of its generated kernels (section 4.7 of
/// the manifest schema): `erf_ieee` copies CUDA's `erff`, which CUDA 13.2 changed, so `check_cuda_math` refuses that release and takes 12.8.
#[test]
fn the_gate_has_the_numerics_primitives_and_their_cuda_math() {
    let cases = cases();
    if cases["manifest"] != "manifest" {
        eprintln!("the gate runs a committed fixture, which has no primitives");
        return;
    }
    let arch = cases["arch"].as_str().unwrap().to_owned();
    let manifest = manifest();
    for stem in ["erf_ieee", "fma3", "neg_f32", "rmsnorm_ordered"] {
        let entry = manifest.entry(stem, &arch).unwrap_or_else(|| panic!("the gate's manifest has no {stem}"));
        assert!(entry.source_sha256.is_some(), "{stem}: the sha256 of the generated source");
        let n = cases_where(&cases, |c| c["stem"] == stem).len();
        assert!(n >= 2, "{stem}: {n} cases");
        println!("rust gate: the primitive {stem}: {n} cases");
    }
    let erf = manifest.entry("erf_ieee", &arch).unwrap().cuda_math.clone().expect("erf_ieee records its CUDA math");
    assert_eq!(erf.functions, ["erff"]);
    assert!(erf.cuda.iter().any(|r| r == "12.8") && !erf.cuda.iter().any(|r| r == "13.2"), "{:?}", erf.cuda);
    assert!(manifest.entry("fma3", &arch).unwrap().cuda_math.is_none(), "an fma copies no library function");
    let tanh = manifest.entry("tanh_fast", &arch).unwrap().cuda_math.clone().expect("tanh_fast records its CUDA math");
    assert_eq!(tanh.functions, ["tanhf"]);
    assert!(tanh.libdevice.is_some(), "tanh_fast links libdevice");
    manifest.check_cuda_math("12.8").expect("every function of the gate's kernels was measured on CUDA 12.8");
    let refused = manifest.check_cuda_math("13.2").expect_err("CUDA 13.2 changed erff").to_string();
    assert!(refused.contains("'erf_ieee'"), "{refused}");
}

/// The GEMMs of the forms of section 9.2 of the manifest schema (on a fresh export): f16 operands in TN (with 64 MiB of workspace) and in NN (with a
/// bias, under the torch posture), an f32 result of f16 operands and of bf16 ones in NN, f16 operands pinned for a partition of 16 SMs
/// (`sm_count_target`: the Rust host sets it on every launch, and a host on a partition takes only the pins chosen for it), and f32 operands with
/// TF32 off (TN, TN with a bias, NN with a bias and TN under the torch posture with `allow_f32_reduction`), and `a` stored `[K, M]` (bf16 in TT
/// under the torch posture, f16 in NT with a bias, f32 in TT with K = 8 under the torch posture, f32 in NT with a bias). Rust reads each form from its entry, and loads,
/// vets and runs it (`byte_identity` holds its bytes to Python's replay); here each is also captured in a CUDA graph with `launch_raw` and
/// matches Python's bytes.
#[test]
fn the_gate_has_gemms_of_every_form() {
    let cases = cases();
    if cases["manifest"] != "manifest" {
        eprintln!("the gate runs a committed fixture, which has only bf16 GEMMs of the layout TN");
        return;
    }
    let (gpu, manifest) = (Gpu::new(), manifest());
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let forms = [
        ("gemm_f16_tn", DType::F16, DType::F16, GemmLayout::Tn, false, None),
        ("gemm_f16_nn_bias", DType::F16, DType::F16, GemmLayout::Nn, true, None),
        ("gemm_f16_f32", DType::F16, DType::F32, GemmLayout::Tn, false, None),
        ("gemm_bf16_nn_f32", DType::Bf16, DType::F32, GemmLayout::Nn, false, None),
        ("gemm_f16_t16", DType::F16, DType::F16, GemmLayout::Tn, false, Some(16)),
        ("gemm_f32_tn", DType::F32, DType::F32, GemmLayout::Tn, false, None),
        ("gemm_f32_tn_bias", DType::F32, DType::F32, GemmLayout::Tn, false, None),
        ("gemm_f32_nn_bias", DType::F32, DType::F32, GemmLayout::Nn, true, None),
        ("gemm_f32_tn_torch", DType::F32, DType::F32, GemmLayout::Tn, true, None),
        ("gemm_bf16_tt", DType::Bf16, DType::Bf16, GemmLayout::Tt, true, None),
        ("gemm_f16_nt_bias", DType::F16, DType::F16, GemmLayout::Nt, false, None),
        ("gemm_f32_tt_k8", DType::F32, DType::F32, GemmLayout::Tt, true, None),
        ("gemm_f32_nt", DType::F32, DType::F32, GemmLayout::Nt, false, None),
    ];
    for (op, dtype, out_dtype, layout, opted, target) in forms {
        let of_op = cases_where(&cases, |c| c["stem"].as_str().unwrap().starts_with(&format!("{op}.M")));
        assert_eq!(of_op.len(), 3, "{op}: a case per bucket of M");
        for case in &of_op {
            let stem = case["stem"].as_str().unwrap();
            let entry = manifest.library_entry(stem, &arch.to_string()).unwrap();
            // the opt-in is the operands' type's: allow_f32_reduction for f32 operands, allow_f16_reduction for f16 ones, allow_bf16_reduction for
            // bf16 ones
            let opt_in = match dtype {
                DType::F32 => entry.allow_f32_reduction,
                DType::Bf16 => entry.allow_bf16_reduction,
                _ => entry.allow_f16_reduction,
            };
            assert_eq!(
                (entry.dtype, entry.out_dtype, entry.layout, opt_in),
                (dtype, out_dtype, layout, opted),
                "{stem}"
            );
            assert_eq!(entry.allows_output_type_reduction(), opted, "{stem}");
            assert_eq!(entry.sm_count_target, target, "{stem}");
            let gemm = manifest.gemm(&gpu.ctx, stem, &[], arch).unwrap();
            assert_eq!((gemm.dtype(), gemm.out_dtype(), gemm.layout()), (dtype, out_dtype, layout), "{stem}");
            assert_eq!(gemm.sm_count_target(), target, "{stem}");
            // a host on a partition takes the pins chosen for it, and refuses the others
            let partition = target.unwrap_or(entry.sm_count);
            assert!(manifest.with_sm_partition(Some(partition)).gemm(&gpu.ctx, stem, &[], arch).is_ok(), "{stem}");
            let other = if partition == 16 { entry.sm_count } else { 16 };
            let refused = manifest.with_sm_partition(Some(other)).gemm(&gpu.ctx, stem, &[], arch);
            assert!(
                matches!(&refused, Err(Error::Manifest(m)) if m.contains("but this host runs it on a partition of")),
                "{stem}"
            );
        }
        // the largest bucket, captured in a CUDA graph with launch_raw and regions, three times
        let case = of_op.iter().max_by_key(|c| tensors_json(c)[0]["shape"][0].as_u64().unwrap()).unwrap();
        let stem = case["stem"].as_str().unwrap().to_owned();
        let gemm = manifest.gemm(&gpu.ctx, &stem, &[], arch).unwrap();
        let mut workspace = gemm.alloc_workspace(&gpu.stream).unwrap();
        let mut tensors = tensors_of(&gpu, case);
        let last = tensors.len() - 1;
        let expect = read(&gate_dir().join(case["tensors"][last]["expect"].as_str().unwrap()));
        let shapes: Vec<Vec<usize>> = tensors_json(case).iter().map(|t| usizes(&t["shape"])).collect();
        let dtypes: Vec<DType> =
            tensors_json(case).iter().map(|t| DType::from_name(t["dtype"].as_str().unwrap()).unwrap()).collect();
        let ws_shape = [workspace.len()];
        gpu.stream.synchronize().unwrap();
        // SAFETY: the buffers outlive the graph; nothing else uses them meanwhile.
        let regions: Vec<DevicePtr<'static>> =
            unsafe { tensors.iter().map(|(_, b)| gpu.unbound_region(b, b.nbytes())).collect() };
        let ws = unsafe { DevicePtr::from_raw(workspace.device_ptr(&gpu.stream).0, workspace.len() as u64, 0) };
        let stream = gpu.stream.cu_stream();
        let launch = || {
            let mut args: Vec<TensorArg<'_>> = Vec::new();
            for (i, shape) in shapes.iter().enumerate() {
                let access = if i == last { Access::InOut } else { Access::In };
                args.push(TensorArg::new(regions[i], shape, dtypes[i], access)?);
            }
            args.push(TensorArg::new(ws, &ws_shape, DType::U8, Access::InOut)?);
            // SAFETY: the stream is the GEMM's; the regions are the buffers' own, which outlive the graph.
            unsafe { gemm.launch_raw(stream, &args) }
        };
        capture_and_run(&gpu, &launch, &mut tensors[last].1.slice, &expect);
        let _ = &mut workspace;
        println!(
            "rust gate: {op}: {} cases; {stem} captured in a CUDA graph ran 3 times and matched Python's replay",
            of_op.len()
        );
    }
}

/// The cases of the gate's GEMMs with a cuBLASLt epilogue (`impl: "cublaslt.matmul"`, `rust_gate.MATMUL_FORMS`).
fn matmul_cases(cases: &Value, manifest: &Manifest, arch: &str) -> Vec<Value> {
    cases_where(cases, |c| {
        is_gemm(c)
            && manifest
                .library_entry(c["stem"].as_str().unwrap(), arch)
                .is_some_and(|e| e.implementation == LibraryImpl::Matmul)
    })
}

/// GEMMs with a cuBLASLt epilogue (`impl: "cublaslt.matmul"`, `rust_gate.MATMUL_FORMS`, `docs/en/manifest-schema-3.md`, section 9.5): every epilogue,
/// `beta` 0 and 1 (`c` the tensor before `out`), bf16 and f16, the four layouts, an opt-in, an SM count target, three buckets of `M`, with
/// a canary and without. Rust reads each entry and loads it (the epilogue on the descriptor of every check and run; the canary, run before the
/// pin is used, gives the digest Python's export recorded, and runs again); `byte_identity` holds each case to Python's replay; the largest bucket
/// of each is captured in a CUDA graph with `launch_raw` and regions and replays to Python's bytes; and a manifest whose canary was changed, pinned
/// with its own digest recomputed, is refused at the load (an entry without a canary loads).
#[test]
fn the_gate_has_gemms_with_an_epilogue() {
    use tilefish::GemmEpilogue;
    let cases = cases();
    if cases["manifest"] != "manifest" {
        eprintln!("the gate runs a committed fixture, which has no GEMM with an epilogue");
        return;
    }
    let (gpu, manifest) = (Gpu::new(), manifest());
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let archs = arch.to_string();
    let matmuls = matmul_cases(&cases, &manifest, &archs);
    assert!(matmuls.len() >= 24, "{} cases of GEMMs with an epilogue", matmuls.len());
    let mut forms = std::collections::BTreeSet::new();
    let mut ms = std::collections::BTreeSet::new();
    let mut ops = std::collections::BTreeMap::new();
    for case in &matmuls {
        let stem = case["stem"].as_str().unwrap();
        let entry = manifest.library_entry(stem, &archs).unwrap();
        let gemm = manifest.gemm(&gpu.ctx, stem, &[], arch).unwrap();
        assert_eq!(
            (gemm.implementation(), gemm.epilogue(), gemm.beta(), gemm.has_c(), gemm.has_bias()),
            (LibraryImpl::Matmul, entry.epilogue, entry.beta, entry.has_c(), entry.has_bias()),
            "{stem}"
        );
        assert_eq!((gemm.contract(), gemm.canary()), (entry.contract, entry.canary.as_ref()), "{stem}");
        assert_eq!(
            entry.verification.as_ref().map(|v| (v.formula.clone(), v.elements)),
            Some((entry.epilogue.formula(entry.beta), 2 * entry.m * entry.n)),
            "{stem}: the verification export ran"
        );
        // the tensors of the case are the entry's: a, b, [bias], [c], out
        let names: Vec<&str> = tensors_json(case).iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(names, entry.params.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), "{stem}");
        // the canary again, as the load ran it (on a stream of its own)
        gemm.check_canary().unwrap_or_else(|e| panic!("{stem}: {e}"));
        forms.insert((
            entry.epilogue.as_str(),
            entry.beta,
            entry.dtype.name(),
            entry.layout.as_str(),
            entry.canary.is_some(),
        ));
        ms.insert(entry.m);
        ops.entry(entry.op.clone()).or_insert_with(Vec::new).push(case.clone());
    }
    for epilogue in GemmEpilogue::ALL {
        for beta in [0, 1] {
            assert!(
                forms.iter().any(|f| f.0 == epilogue.as_str() && f.1 == beta),
                "no case of {epilogue} with beta {beta}: {forms:?}"
            );
        }
    }
    for (what, ok) in [
        ("bf16", forms.iter().any(|f| f.2 == "bf16")),
        ("f16", forms.iter().any(|f| f.2 == "f16")),
        ("NN", forms.iter().any(|f| f.3 == "NN")),
        ("TT", forms.iter().any(|f| f.3 == "TT")),
        ("NT", forms.iter().any(|f| f.3 == "NT")),
        ("a canary", forms.iter().any(|f| f.4)),
        ("no canary", forms.iter().any(|f| !f.4)),
    ] {
        assert!(ok, "the GEMMs with an epilogue have no case of {what}: {forms:?}");
    }
    assert_eq!(ms.into_iter().collect::<Vec<_>>(), [32, 64, 320], "a case per bucket of M");
    assert_eq!(
        cublaslt_version_of(&cases),
        tilefish::cublaslt_version(),
        "the process maps the cuBLASLt that chose the pins"
    );
    // the largest bucket of each, captured in a CUDA graph with launch_raw and regions, three times
    for (op, of_op) in &ops {
        let case = of_op.iter().max_by_key(|c| tensors_json(c)[0]["shape"][0].as_u64().unwrap()).unwrap();
        let stem = case["stem"].as_str().unwrap().to_owned();
        let gemm = manifest.gemm(&gpu.ctx, &stem, &[], arch).unwrap();
        let mut workspace = gemm.alloc_workspace(&gpu.stream).unwrap();
        let mut tensors = tensors_of(&gpu, case);
        let last = tensors.len() - 1;
        let expect = read(&gate_dir().join(case["tensors"][last]["expect"].as_str().unwrap()));
        let shapes: Vec<Vec<usize>> = tensors_json(case).iter().map(|t| usizes(&t["shape"])).collect();
        let dtypes: Vec<DType> =
            tensors_json(case).iter().map(|t| DType::from_name(t["dtype"].as_str().unwrap()).unwrap()).collect();
        let ws_shape = [workspace.len()];
        gpu.stream.synchronize().unwrap();
        // SAFETY: the buffers outlive the graph; nothing else uses them meanwhile.
        let regions: Vec<DevicePtr<'static>> =
            unsafe { tensors.iter().map(|(_, b)| gpu.unbound_region(b, b.nbytes())).collect() };
        let ws = unsafe { DevicePtr::from_raw(workspace.device_ptr(&gpu.stream).0, workspace.len() as u64, 0) };
        let stream = gpu.stream.cu_stream();
        let launch = || {
            let mut args: Vec<TensorArg<'_>> = Vec::new();
            for (i, shape) in shapes.iter().enumerate() {
                let access = if i == last { Access::InOut } else { Access::In };
                args.push(TensorArg::new(regions[i], shape, dtypes[i], access)?);
            }
            args.push(TensorArg::new(ws, &ws_shape, DType::U8, Access::InOut)?);
            // SAFETY: the stream is the GEMM's; the regions are the buffers' own, which outlive the graph.
            unsafe { gemm.launch_raw(stream, &args) }
        };
        capture_and_run(&gpu, &launch, &mut tensors[last].1.slice, &expect);
        let _ = &mut workspace;
        println!(
            "rust gate: {op}: {} cases; {stem} captured in a CUDA graph ran 3 times and matched Python's replay",
            of_op.len()
        );
    }
    // a forged canary: the digest of one entry changed and the manifest pinned with its digest recomputed (what a writer of the file can do): the
    // load runs the canary and refuses the pin; the same with another seed; and the entry without a canary loads
    let case = matmuls
        .iter()
        .find(|c| manifest.library_entry(c["stem"].as_str().unwrap(), &archs).unwrap().canary.is_some())
        .unwrap();
    let stem = case["stem"].as_str().unwrap();
    let tmp = copy_of_the_manifest("matmul-canary");
    let original = read_json(&tmp.join("manifest.json"));
    let forge = |change: &dyn Fn(&mut Value)| {
        let mut doc = original.clone();
        for e in doc["library"].as_array_mut().unwrap() {
            if e["stem"] == stem && e["arch"] == archs.as_str() {
                change(e);
            }
        }
        write_json(&tmp.join("manifest.json"), &doc);
        let digest = tilefish::manifest_digest(&doc).unwrap();
        let forged = Manifest::load(&tmp, Pin::Digest(&digest)).expect("the forged manifest loads with its own digest");
        forged.gemm(&gpu.ctx, stem, &[], arch)
    };
    let zeros = "0".repeat(32);
    let refused = forge(&|e| e["canary"]["out_digest"] = Value::from(zeros.clone()));
    assert!(
        matches!(&refused, Err(Error::Manifest(m)) if m.contains(&format!("the canary of the cuBLASLt matmul '{stem}' ({archs}, algorithm id "))
            && m.contains(&format!("and the manifest recorded {zeros} (seed 1)"))),
        "{refused:?}"
    );
    println!("rust gate: a forged canary of {stem} is refused at the load: {}", refused.as_ref().unwrap_err());
    let refused = forge(&|e| e["canary"]["seed"] = Value::from(2));
    assert!(
        matches!(&refused, Err(Error::Manifest(m)) if m.contains("(seed 2)")),
        "another seed gives another digest: {refused:?}"
    );
    let plain = forge(&|e| {
        e.as_object_mut().unwrap().remove("canary");
    });
    assert!(plain.is_ok_and(|g| g.canary().is_none()), "an entry without a canary loads");
    let _ = std::fs::remove_dir_all(&tmp);
}

/// The canary of a GEMM with an epilogue is on a stream of its own, never on the NULL stream, as a convolution's: with the NULL stream held by a host
/// function for four seconds, the canary of every GEMM of the gate that has one runs again ([`tilefish::Gemm::check_canary`], the code of the load:
/// the zeroed buffers, the fills, the GEMM, the digest, the copy back, the frees) and passes, and the NULL stream is still busy when they return.
#[test]
fn the_canary_of_a_gemm_is_never_on_the_null_stream() {
    extern "C" fn hold(_: *mut c_void) {
        std::thread::sleep(Duration::from_secs(4));
    }
    let cases = cases();
    if cases["manifest"] != "manifest" {
        eprintln!("the gate runs a committed fixture, which has no GEMM with an epilogue");
        return;
    }
    let (gpu, manifest) = (Gpu::new(), manifest());
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let loaded: Vec<_> = matmul_cases(&cases, &manifest, &arch.to_string())
        .iter()
        .map(|c| manifest.gemm(&gpu.ctx, c["stem"].as_str().unwrap(), &[], arch).unwrap())
        .filter(|g| g.canary().is_some())
        .collect();
    assert!(loaded.len() >= 20, "{} GEMMs with a canary", loaded.len());
    gpu.ctx.bind_to_thread().unwrap();
    // SAFETY: the context is current; the null stream is its legacy default stream; `hold` takes no data.
    let held = unsafe { sys::cuLaunchHostFunc(std::ptr::null_mut(), Some(hold), std::ptr::null_mut()) };
    assert_eq!(held, sys::CUresult::CUDA_SUCCESS, "cuLaunchHostFunc");
    let began = std::time::Instant::now();
    let checked: Vec<_> = loaded.iter().map(|g| (g.stem().to_owned(), g.check_canary())).collect();
    let took = began.elapsed();
    // SAFETY (the two calls below): the context is current; the null stream is its legacy default stream.
    let busy = unsafe { sys::cuStreamQuery(std::ptr::null_mut()) } == sys::CUresult::CUDA_ERROR_NOT_READY;
    let _ = unsafe { sys::cuStreamSynchronize(std::ptr::null_mut()) };
    for (stem, check) in &checked {
        assert!(check.is_ok(), "{stem}: {:?}", check.as_ref().err());
    }
    assert!(
        busy,
        "the {} canaries took {took:?}, and the NULL stream was done when they returned: one of them waited for it",
        checked.len()
    );
    println!(
        "rust gate: {} canaries of GEMMs ran in {took:?} with the NULL stream held, and none of them waited for it",
        checked.len()
    );
}

/// The cuBLASLt version `rust_gate.py prepare` recorded (the one the pins were chosen with).
fn cublaslt_version_of(cases: &Value) -> Option<u64> {
    cases["cublaslt_version"].as_u64()
}

/// The cuDNN convolutions (`conv_kernels.py`: a backend pin and legacy ones, NHWC and NCHW, one and two spatial axes, f16, bf16 and f32): Rust reads each
/// entry (the problem it describes is the one Python posed), loads it (the cuDNN version, the device, the pin vetted as Python vets it), runs it
/// (`byte_identity` holds its bytes to Python's replay), refuses a host on another partition and a process with `NVIDIA_TF32_OVERRIDE` set, and
/// captures the largest bucket of each in a CUDA graph with `launch_raw`, which replays to Python's bytes.
#[test]
fn the_gate_has_cudnn_convolutions() {
    let cases = cases();
    if cases["manifest"] != "manifest" {
        eprintln!("the gate runs a committed fixture, which has no convolution");
        return;
    }
    let (gpu, manifest) = (Gpu::new(), manifest());
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let convs = cases_where(&cases, |c| c["kind"] == "conv");
    assert!(convs.len() >= 8, "{} convolution cases", convs.len());
    assert_eq!(
        tilefish::cudnn_version(),
        cases["cudnn_version"].as_u64(),
        "the process maps the cuDNN that chose the pins"
    );
    let mut apis = std::collections::BTreeSet::new();
    for case in &convs {
        let stem = case["stem"].as_str().unwrap();
        let entry = manifest.conv_entry(stem, &arch.to_string()).unwrap_or_else(|| panic!("{stem}: no entry"));
        apis.insert(entry.pin.api());
        let conv = manifest.conv(&gpu.ctx, stem, &[], arch).unwrap();
        assert_eq!((conv.problem(), conv.pin()), (&entry.problem, &entry.pin), "{stem}");
        assert!(conv.workspace_required() <= conv.workspace_bytes(), "{stem}");
        if entry.pin.api() == "legacy" {
            assert_eq!(
                conv.workspace_required(),
                entry.workspace_bytes,
                "{stem}: a legacy call is given the whole limit"
            );
        }
        // a host on a partition takes the pins chosen for it, and refuses the others
        assert!(manifest.with_sm_partition(Some(entry.sm_count)).conv(&gpu.ctx, stem, &[], arch).is_ok(), "{stem}");
        let refused = manifest.with_sm_partition(Some(entry.sm_count / 2)).conv(&gpu.ctx, stem, &[], arch);
        assert!(
            matches!(&refused, Err(Error::Manifest(m)) if m.contains("but this host runs it on a partition of")),
            "{stem}"
        );
    }
    assert_eq!(apis.into_iter().collect::<Vec<_>>(), ["backend", "legacy"]);
    // a process with NVIDIA_TF32_OVERRIDE set (any value) is refused at the load, before anything of cuDNN is asked
    let first = convs[0]["stem"].as_str().unwrap();
    let fresh = Manifest::load(gate_dir().join("manifest"), tilefish::Pin::TrustDirectory).unwrap();
    // SAFETY: the gate runs with --test-threads=1, and the variable is removed before anything else reads the environment.
    unsafe { std::env::set_var("NVIDIA_TF32_OVERRIDE", "0") };
    let refused = fresh.conv(&gpu.ctx, first, &[], arch);
    // SAFETY: as above.
    unsafe { std::env::remove_var("NVIDIA_TF32_OVERRIDE") };
    assert!(matches!(&refused, Err(Error::Manifest(m)) if m.contains("NVIDIA_TF32_OVERRIDE is set")), "{refused:?}");
    // every entry has the canary its export ran, which each load above ran again; a canary of other bytes is refused, and an entry without one loads
    for case in &convs {
        let stem = case["stem"].as_str().unwrap();
        let canary = manifest.conv_entry(stem, &arch.to_string()).unwrap().canary.clone();
        assert!(canary.is_some_and(|c| c.seed == 1 && c.y_digest.len() == 32), "{stem}: export records a canary");
    }
    let tmp = copy_of_the_manifest("canary");
    let mut doc = read_json(&tmp.join("manifest.json"));
    for e in doc["library"].as_array_mut().unwrap() {
        if e["impl"] == "cudnn.conv_fwd" {
            e["canary"]["y_digest"] = Value::from("0".repeat(32));
        }
    }
    write_json(&tmp.join("manifest.json"), &doc);
    let refused = Manifest::load(&tmp, Pin::TrustDirectory).unwrap().conv(&gpu.ctx, first, &[], arch);
    assert!(
        matches!(&refused, Err(Error::Manifest(m)) if m.contains("the canary of the cuDNN convolution") && m.contains(&format!("the manifest recorded {}", "0".repeat(32)))),
        "{refused:?}"
    );
    for e in doc["library"].as_array_mut().unwrap() {
        if e["impl"] == "cudnn.conv_fwd" {
            e.as_object_mut().unwrap().remove("canary");
        }
    }
    write_json(&tmp.join("manifest.json"), &doc);
    let plain = Manifest::load(&tmp, Pin::TrustDirectory).unwrap();
    assert!(plain.conv_entry(first, &arch.to_string()).unwrap().canary.is_none());
    assert!(plain.conv(&gpu.ctx, first, &[], arch).is_ok(), "an entry without a canary loads");
    let _ = std::fs::remove_dir_all(&tmp);
    // the largest bucket of each, captured in a CUDA graph with launch_raw and regions, three times: in the global mode, on the gate's stream (a
    // non-blocking one), so that nothing of a call on the NULL stream or another goes unnoticed (it would run during the capture, which the check of an
    // untouched output sees, or be refused by it)
    for case in &convs {
        let stem = case["stem"].as_str().unwrap();
        if stem.ends_with(".T64") {
            continue;
        }
        let conv = manifest.conv(&gpu.ctx, stem, &[], arch).unwrap();
        let mut workspace = conv.alloc_workspace(&gpu.stream).unwrap();
        let mut tensors = tensors_of(&gpu, case);
        let last = tensors.len() - 1;
        let expect = read(&gate_dir().join(case["tensors"][last]["expect"].as_str().unwrap()));
        let shapes: Vec<Vec<usize>> = tensors_json(case).iter().map(|t| usizes(&t["shape"])).collect();
        let dtypes: Vec<DType> =
            tensors_json(case).iter().map(|t| DType::from_name(t["dtype"].as_str().unwrap()).unwrap()).collect();
        let ws_shape = [workspace.len()];
        gpu.stream.synchronize().unwrap();
        // SAFETY: the buffers outlive the graph; nothing else uses them meanwhile.
        let regions: Vec<DevicePtr<'static>> =
            unsafe { tensors.iter().map(|(_, b)| gpu.unbound_region(b, b.nbytes())).collect() };
        let ws = unsafe { DevicePtr::from_raw(workspace.device_ptr(&gpu.stream).0, workspace.len() as u64, 0) };
        let stream = gpu.stream.cu_stream();
        let launch = || {
            let mut args: Vec<TensorArg<'_>> = Vec::new();
            for (i, shape) in shapes.iter().enumerate() {
                let access = if i == last { Access::InOut } else { Access::In };
                args.push(TensorArg::new(regions[i], shape, dtypes[i], access)?);
            }
            args.push(TensorArg::new(ws, &ws_shape, DType::U8, Access::InOut)?);
            // SAFETY: the stream is the convolution's; the regions are the buffers' own, which outlive the graph.
            unsafe { conv.launch_raw(stream, &args) }
        };
        capture_and_run_in(
            &gpu,
            &launch,
            &mut tensors[last].1.slice,
            &expect,
            sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_GLOBAL,
        );
        let _ = &mut workspace;
        println!(
            "rust gate: {stem} ({}): captured in a CUDA graph (global mode), ran 3 times and matched Python's replay",
            conv.pin().api()
        );
    }
}

/// The canary of a convolution is on a stream of its own, never on the NULL stream (the legacy default stream, which a green context does not order
/// against another stream): every convolution of the gate loaded, then, with the NULL stream held by a host function for four seconds, each canary runs
/// again ([`tilefish::Conv::check_canary`], the code of the load: its copies, its zeroed buffers, the convolution, the copy back, the frees) and passes,
/// and the NULL stream is still busy when they have (a canary copy there would wait for it, or run after the convolution read the operands, and the
/// canary would fail). Every convolution of the context shares one cuDNN handle, a manifest loaded afterwards too; `cudnnCreate` waits for the NULL
/// stream, so only the context's first load does: the loads of another manifest, which share the handle (their descriptors, plans and canaries), run
/// with the NULL stream held and return while it is still held.
#[test]
fn the_canary_of_a_load_is_never_on_the_null_stream() {
    extern "C" fn hold(_: *mut c_void) {
        std::thread::sleep(Duration::from_secs(4));
    }
    let cases = cases();
    if cases["manifest"] != "manifest" {
        eprintln!("the gate runs a committed fixture, which has no convolution");
        return;
    }
    let gpu = Gpu::new();
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let convs = cases_where(&cases, |c| c["kind"] == "conv");
    let manifest = manifest();
    let loaded: Vec<_> =
        convs.iter().map(|c| manifest.conv(&gpu.ctx, c["stem"].as_str().unwrap(), &[], arch).unwrap()).collect();
    assert!(loaded.iter().all(|c| c.canary().is_some()));
    assert!(loaded.iter().all(|c| c.shares_cudnn_handle(&loaded[0])), "one cuDNN handle per context");
    let hold_null = || {
        gpu.ctx.bind_to_thread().unwrap();
        // SAFETY: the context is current; the null stream is its legacy default stream; `hold` takes no data.
        let held = unsafe { sys::cuLaunchHostFunc(std::ptr::null_mut(), Some(hold), std::ptr::null_mut()) };
        assert_eq!(held, sys::CUresult::CUDA_SUCCESS, "cuLaunchHostFunc");
    };
    // SAFETY (the two calls below): the context is current; the null stream is its legacy default stream.
    let null_busy = || unsafe { sys::cuStreamQuery(std::ptr::null_mut()) } == sys::CUresult::CUDA_ERROR_NOT_READY;
    let null_wait = || unsafe { sys::cuStreamSynchronize(std::ptr::null_mut()) };
    hold_null();
    let began = std::time::Instant::now();
    let checked: Vec<_> = loaded.iter().map(|c| (c.stem().to_owned(), c.check_canary())).collect();
    let took = began.elapsed();
    let busy = null_busy();
    null_wait();
    for (stem, check) in &checked {
        assert!(check.is_ok(), "{stem}: {:?}", check.as_ref().err());
    }
    assert!(
        busy,
        "the {} canaries took {took:?}, and the NULL stream was done when they returned: one of them waited for it",
        checked.len()
    );
    println!(
        "rust gate: {} canaries ran in {took:?} with the NULL stream held, and none of them waited for it",
        checked.len()
    );
    // the loads of another manifest (which has loaded nothing: its own descriptors, plans and canaries) share the context's handle: no cudnnCreate
    let fresh = Manifest::load(gate_dir().join("manifest"), Pin::TrustDirectory).unwrap();
    hold_null();
    let began = std::time::Instant::now();
    let loads: Vec<_> = convs.iter().map(|c| fresh.conv(&gpu.ctx, c["stem"].as_str().unwrap(), &[], arch)).collect();
    let took = began.elapsed();
    let busy = null_busy();
    null_wait();
    for load in &loads {
        let conv = load.as_ref().unwrap();
        assert!(conv.shares_cudnn_handle(&loaded[0]), "{}: the context's handle", conv.stem());
    }
    assert!(
        busy,
        "the {} loads took {took:?}, and the NULL stream was done when they returned: one of them waited for it",
        loads.len()
    );
    println!(
        "rust gate: {} loads of another manifest with the NULL stream held took {took:?}, sharing the context's cuDNN handle, and none waited for it",
        loads.len()
    );
}

/// `cudnnCreate` waits for all the work on the device, not only the NULL stream's: a `CudnnHandle` made while a non-blocking stream of the
/// context is held by a host function returns only when that stream is done. Kept, it is the handle every convolution loaded in the context
/// shares, also once every convolution was dropped: loads of a manifest that has loaded nothing, with the stream held again, return before it is
/// done (no load makes a handle). Without it, the first load after every convolution and the handle were dropped makes a handle, and waits.
/// (The convolutions are loaded once with nothing held first: the first run of a cuDNN engine in a context, a load's canary, may wait for the
/// device too, while CUDA loads its kernels lazily; measured for one of the gate's ten convolutions.)
#[test]
fn a_cudnn_handle_made_first_spares_the_loads_the_wait_of_cudnn_create() {
    extern "C" fn hold(_: *mut c_void) {
        std::thread::sleep(Duration::from_secs(2));
    }
    let cases = cases();
    if cases["manifest"] != "manifest" {
        eprintln!("the gate runs a committed fixture, which has no convolution");
        return;
    }
    let gpu = Gpu::new();
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let convs = cases_where(&cases, |c| c["kind"] == "conv");
    let busy = gpu.ctx.new_stream().unwrap(); // non-blocking: ordered with no other stream, the NULL stream included
    let hold_busy = || {
        gpu.ctx.bind_to_thread().unwrap();
        // SAFETY: the context is current; the stream is a live stream of it; `hold` takes no data.
        let held = unsafe { sys::cuLaunchHostFunc(busy.cu_stream(), Some(hold), std::ptr::null_mut()) };
        assert_eq!(held, sys::CUresult::CUDA_SUCCESS, "cuLaunchHostFunc");
    };
    // SAFETY: the stream is a live stream of the context, which is current.
    let busy_now = || unsafe { sys::cuStreamQuery(busy.cu_stream()) } == sys::CUresult::CUDA_ERROR_NOT_READY;
    gpu.stream.synchronize().unwrap();
    hold_busy();
    let began = std::time::Instant::now();
    let handle = tilefish::CudnnHandle::new(&gpu.ctx).expect("a cuDNN handle");
    let made = began.elapsed();
    let waited = !busy_now();
    busy.synchronize().unwrap();
    let load_all = |m: &Manifest| -> Vec<tilefish::Conv> {
        convs.iter().map(|c| m.conv(&gpu.ctx, c["stem"].as_str().unwrap(), &[], arch).unwrap()).collect()
    };
    // every convolution run once (nothing held), then dropped: only the CudnnHandle holds the context's handle
    drop(load_all(&Manifest::load(gate_dir().join("manifest"), Pin::TrustDirectory).unwrap()));
    // loads of a manifest that has loaded nothing, the stream held: no handle is made, and nothing waits for the stream
    let fresh = Manifest::load(gate_dir().join("manifest"), Pin::TrustDirectory).unwrap();
    hold_busy();
    let began = std::time::Instant::now();
    let loads = load_all(&fresh);
    let took = began.elapsed();
    let still_busy = busy_now();
    busy.synchronize().unwrap();
    // without it: every convolution and the handle dropped, the next load makes a handle, and waits for the held stream
    drop(loads);
    drop(handle);
    let other = Manifest::load(gate_dir().join("manifest"), Pin::TrustDirectory).unwrap();
    hold_busy();
    let began = std::time::Instant::now();
    let one = other.conv(&gpu.ctx, convs[0]["stem"].as_str().unwrap(), &[], arch).unwrap();
    let remade = began.elapsed();
    let waited_again = !busy_now();
    busy.synchronize().unwrap();
    drop(one);
    println!(
        "rust gate: a cuDNN handle made with a non-blocking stream held took {made:?} (the stream done when it returned: {waited}); {} loads with \
         the handle kept and the stream held again took {took:?} (the stream still held: {still_busy}); without it, a load that made a handle \
         took {remade:?} (the stream done: {waited_again})",
        convs.len()
    );
    assert!(
        waited,
        "cudnnCreate returned in {made:?} with the non-blocking stream still held: it did not wait for the device"
    );
    assert!(
        still_busy,
        "the loads took {took:?}, and the held stream was done when they returned: a load made a handle"
    );
    assert!(waited_again, "a load that made a handle returned in {remade:?} with the stream still held");
}

/// The bf16 nearest to an f32 (round to nearest, ties to even), as Triton's `.to(tl.bfloat16)` rounds a finite value.
fn bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
}

/// One stride pair for three views (`StrideOf(("q", "k", "v"), axis)`), on the GPU through the checked `Kernel::launch`: the q, k and v of one
/// fused buffer run and give `(q + k) + v`, and a `k` of other strides (a tensor of its own, whose row stride is 256 where `q` bound 768) is
/// refused before anything is written, as Python refuses it.
#[test]
fn views_that_share_a_stride_must_all_have_it() {
    let (gpu, manifest) = (Gpu::new(), manifest());
    let s: &CudaStream = &gpu.stream;
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let kernel = manifest.kernel(&gpu.ctx, "qkv_sum", &[], arch).unwrap();
    let rows = 7usize;
    // q, k and v hold 1.0, 2.0 and 4.0 (bf16 0x3f80, 0x4000, 0x4080) in each row of the fused [7, 3, 4, 64] tensor
    let mut fused = Vec::with_capacity(rows * 768 * 2);
    for _ in 0..rows {
        for bits in [0x3f80u16, 0x4000, 0x4080] {
            for _ in 0..256 {
                fused.extend_from_slice(&bits.to_le_bytes());
            }
        }
    }
    let fused = gpu.upload(&fused);
    let other = gpu.upload(&vec![0u8; rows * 256 * 2]);
    let mut o = gpu.zeros(rows * 256 * 2);
    let (shape, fused_strides, dense_strides) = ([rows, 4, 64], [768usize, 64, 1], [256usize, 64, 1]);
    // (a function, not a closure: a launch's tensors have one lifetime, and a closure would keep the first launch's output borrowed)
    fn view<'a>(fused: &'a Buf, shape: &'a [usize], strides: &'a [usize], offset: usize) -> TensorRef<'a, Bf16> {
        TensorRef::<Bf16>::from_cuda_strided(&fused.slice, shape, strides, offset).unwrap()
    }
    let k_other = TensorRef::<Bf16>::from_cuda_strided(&other.slice, &shape, &dense_strides, 0).unwrap();
    let out = TensorMut::<Bf16>::from_cuda(&mut o.slice, &shape).unwrap();
    let e = kernel
        .launch(
            s,
            &mut [
                view(&fused, &shape, &fused_strides, 0).into_arg(),
                k_other.into_arg(),
                view(&fused, &shape, &fused_strides, 512).into_arg(),
                out.into_arg(),
            ],
        )
        .unwrap_err();
    assert_eq!(e.precondition_kind(), Some(PreconditionKind::Stride), "{e}");
    assert!(
        e.to_string().contains("argument 'k'")
            && e.to_string().contains("the stride of axis 0 is 256")
            && e.to_string().contains("768"),
        "{e}"
    );
    assert!(gpu.download(&o).iter().all(|b| *b == 0), "a refused launch writes nothing");
    let out = TensorMut::<Bf16>::from_cuda(&mut o.slice, &shape).unwrap();
    let qkv = [0, 256, 512].map(|offset| view(&fused, &shape, &fused_strides, offset).into_arg());
    let [q, k, v] = qkv;
    kernel.launch(s, &mut [q, k, v, out.into_arg()]).unwrap();
    let want = bf16_bits((1.0f32 + 2.0) + 4.0).to_le_bytes();
    let got = gpu.download(&o);
    assert!(got.chunks(2).all(|b| b == want), "every element is 1 + 2 + 4 = 7 (bf16 {want:02x?})");
}

/// `add_into(x, r, y, r_out)` with `r_out: Out[..., MayAlias("r")]`: launched with one region for `r` and `r_out` (two tensors over one buffer, which
/// only regions can be), it writes `r + x` over `r`; `r_out` over `r` shifted by a row is refused, and writes nothing.
#[test]
fn an_out_is_written_over_the_input_it_may_alias() {
    let (gpu, manifest) = (Gpu::new(), manifest());
    let s: &CudaStream = &gpu.stream;
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let kernel = manifest.kernel(&gpu.ctx, "add_into", &[], arch).unwrap();
    let (rows, shape) = (8usize, [8usize, 64]);
    let floats = |f: &dyn Fn(usize) -> f32| -> Vec<u8> { (0..rows * 64).flat_map(|i| f(i).to_le_bytes()).collect() };
    let (x_host, r_host) = (floats(&|i| i as f32 * 0.25), floats(&|i| 1.0 + i as f32 * 0.5));
    let x = gpu.upload(&x_host);
    let r = gpu.upload(&[r_host.clone(), vec![0u8; 64 * 4]].concat()); // a row more than r, for a view of r shifted by a row
    let y = gpu.zeros(rows * 64 * 4);
    let bytes = (rows * 64 * 4) as u64;
    // SAFETY: the buffers live to the end of the test and are used on the one stream; `r` is given twice on purpose (that is the feature).
    let (xr, rr, rr_out, yr) = unsafe {
        (
            gpu.unbound_region(&x, bytes),
            gpu.unbound_region(&r, bytes),
            gpu.unbound_region(&r, bytes),
            gpu.unbound_region(&y, bytes),
        )
    };
    let arg = |region: DevicePtr<'static>, access| TensorArg::new(region, &shape, DType::F32, access).unwrap();
    // r_out over r shifted by a row: an overlap that is not exactly r, refused before anything runs
    // SAFETY: as above, rows 1 to 8 of `r`'s buffer, which has 9
    let shifted = unsafe { DevicePtr::from_raw(r.slice.device_ptr(s).0 + 256, bytes, 0) };
    let e = kernel
        .launch(s, &mut [arg(xr, Access::In), arg(rr, Access::In), arg(yr, Access::InOut), arg(shifted, Access::InOut)])
        .unwrap_err();
    assert_eq!(e.precondition_kind(), Some(PreconditionKind::Alias), "{e}");
    assert!(e.to_string().contains("only as exactly that tensor"), "{e}");
    assert!(gpu.download(&y).iter().all(|b| *b == 0), "a refused launch writes nothing");
    // r_out exactly r: launched, the sum written over r
    kernel
        .launch(s, &mut [arg(xr, Access::In), arg(rr, Access::In), arg(yr, Access::InOut), arg(rr_out, Access::InOut)])
        .unwrap();
    let f32s = |b: &[u8]| b.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>();
    let (xs, rs) = (f32s(&x_host), f32s(&r_host));
    let want_r: Vec<f32> = rs.iter().zip(&xs).map(|(a, b)| a + b).collect();
    assert_eq!(f32s(&gpu.download(&r))[..rows * 64], want_r[..], "r_out = r + x, over r");
    assert_eq!(f32s(&gpu.download(&y)), want_r.iter().map(|v| v * 0.5).collect::<Vec<_>>(), "y = 0.5 * r_out");
}

/// A copy of the gate's manifest directory in a fresh temporary directory.
/// The architecture of a committed fixture (`tests/fixtures/sm_103`, `sm_120`) that is not `here`: what a refusal of "another architecture"
/// uses, so that the gate runs on either device.
fn other_arch(here: Arch) -> Arch {
    if here == Arch::sm(120) { Arch::sm(103) } else { Arch::sm(120) }
}

fn copy_of_the_manifest(name: &str) -> PathBuf {
    let dir = gate_dir().join(cases()["manifest"].as_str().unwrap());
    let tmp = std::env::temp_dir().join(format!("tilefish-gate-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    for f in std::fs::read_dir(&dir).unwrap() {
        let f = f.unwrap();
        if f.file_type().unwrap().is_dir() {
            continue; // the trace of a traced export (trace/), which no host reads
        }
        std::fs::copy(f.path(), tmp.join(f.file_name())).unwrap();
    }
    tmp
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn write_json(path: &Path, doc: &Value) {
    std::fs::write(path, serde_json::to_string_pretty(doc).unwrap()).unwrap();
}

/// What only the new entries can refuse: a view that reaches past its slice or starts where its binary was not compiled for, a device scalar
/// that is not one element, a workspace that is too small or missing, a bucket that is not exact, a cuBLASLt of another version, an
/// algorithm that cuBLASLt would not have written, a cubin of another architecture, an old schema.
#[test]
fn refusals_of_schema_3() {
    let (gpu, manifest, cases) = (Gpu::new(), manifest(), cases());
    let s: &CudaStream = &gpu.stream;
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let mut refused = 0;
    let mut check = |what: &str, ok: bool| {
        assert!(ok, "{what}");
        refused += 1;
        println!("rust gate: refused: {what}");
    };

    // a view that reaches further than its slice
    let dense_bytes = 40 * 8 * 64 * 2;
    let x = gpu.zeros(dense_bytes);
    let (shape, strides, dense_strides) = ([40usize, 8, 64], [1536usize, 64, 1], [512usize, 64, 1]);
    let e = TensorRef::<Bf16>::from_cuda_strided(&x.slice, &shape, &strides, 0).unwrap_err();
    check(
        "a view whose extent passes its slice (a [40, 8, 64] bf16 view of row stride 1536 of a slice for the dense tensor)",
        matches!(&e, Error::Launch(m) if m.contains("reaches") && m.contains("but the region has")),
    );
    let e = TensorRef::<Bf16>::from_cuda_strided(&x.slice, &shape, &dense_strides, 1).unwrap_err();
    check("... and a dense view that starts one element in", matches!(&e, Error::Launch(_)));
    // SAFETY: the region is the buffer's own and outlives the (refused) construction.
    let region = unsafe { gpu.region(&x, x.nbytes()) };
    check("... and the same over a region", TensorRef::<Bf16>::new_strided(region, &shape, &strides, 0).is_err());

    // Strided[..., 16]: a view that starts where 16 does not divide the address is refused, and one that does is run
    assert!(cases_where(&cases, |c| c["stem"] == "head_copy16").len() >= 3, "the gate has head_copy16");
    let kernel = manifest.kernel(&gpu.ctx, "head_copy16", &[], arch).unwrap();
    let flat = gpu.zeros((40 * 8 * 64 + 32) * 2);
    let mut y = gpu.zeros(dense_bytes);
    let y_shape = [40usize, 8, 64];
    for offset in [1usize, 2, 3, 5, 7, 9] {
        let view = TensorRef::<Bf16>::from_cuda_strided(&flat.slice, &shape, &dense_strides, offset).unwrap();
        let out = TensorMut::<Bf16>::from_cuda(&mut y.slice, &y_shape).unwrap();
        let e = kernel.launch(s, &mut [view.into_arg(), out.into_arg()]).unwrap_err();
        assert!(
            e.precondition_kind() == Some(PreconditionKind::PointerAlignment)
                && e.to_string().contains("not aligned to 16 bytes"),
            "offset {offset}: {e}"
        );
    }
    check(
        "a Strided[..., 16] view that starts off a 16-byte boundary (offsets 1, 2, 3, 5, 7, 9), and nothing was written",
        gpu.download(&y).iter().all(|b| *b == 0),
    );
    for offset in [0usize, 8, 16] {
        let view = TensorRef::<Bf16>::from_cuda_strided(&flat.slice, &shape, &dense_strides, offset).unwrap();
        let out = TensorMut::<Bf16>::from_cuda(&mut y.slice, &y_shape).unwrap();
        kernel.launch(s, &mut [view.into_arg(), out.into_arg()]).unwrap();
    }
    check("... and the views that start on 16 bytes (offsets 0, 8, 16) are launched", true);
    // a stride the binary fixes: the last axis is unit stride
    let wide = [1024usize, 128, 2];
    let flat2 = gpu.zeros(40 * 1024 * 2);
    let view = TensorRef::<Bf16>::from_cuda_strided(&flat2.slice, &shape, &wide, 0).unwrap();
    let out = TensorMut::<Bf16>::from_cuda(&mut y.slice, &y_shape).unwrap();
    let e = kernel.launch(s, &mut [view.into_arg(), out.into_arg()]).unwrap_err();
    check("a view whose last axis is not unit stride", e.precondition_kind() == Some(PreconditionKind::Stride));

    // a device scalar is one element
    assert!(!cases_where(&cases, |c| c["stem"] == "masked_rows").is_empty(), "the gate has masked_rows");
    let masked_rows = manifest.kernel(&gpu.ctx, "masked_rows", &[], arch).unwrap();
    let (xs, mut ys, two) = (gpu.zeros(64 * 128 * 4), gpu.zeros(64 * 128 * 4), gpu.zeros(8));
    let (rows, tok) = ([64usize, 128], [2usize]);
    let args = [
        TensorRef::<F32>::from_cuda(&xs.slice, &rows).unwrap().into_arg(),
        TensorMut::<F32>::from_cuda(&mut ys.slice, &rows).unwrap().into_arg(),
        TensorRef::<I32>::from_cuda(&two.slice, &tok).unwrap().into_arg(),
    ];
    let e = masked_rows.launch(s, &mut { args }).unwrap_err();
    check("a device scalar of two elements", e.precondition_kind() == Some(PreconditionKind::Shape));

    // the library: a GEMM with a bias for this architecture
    assert!(!manifest.library().is_empty(), "the gate's manifest has library entries");
    // (one whose pinned algorithm needs a workspace, so that a workspace that is too small is refused; some algorithms need none)
    let candidates: Vec<_> = manifest
        .library()
        .iter()
        .filter(|e| e.implementation.has_bias() && e.arch == arch.to_string())
        .filter(|e| (e.dtype, e.out_dtype, e.layout) == (DType::Bf16, DType::Bf16, GemmLayout::Tn))
        .collect();
    assert!(!candidates.is_empty(), "a gemm_bias for this architecture");
    let needs: Vec<(u64, &str)> = candidates
        .iter()
        .map(|e| (manifest.gemm(&gpu.ctx, &e.stem, &[], arch).unwrap().workspace_required(), e.stem.as_str()))
        .collect();
    println!("rust gate: the workspace each pinned gemm_bias needs: {needs:?}");
    // (and one whose need leaves room in its workspace: a workspace that starts 8 bytes in is refused for its alignment, not for its size;
    // cuBLASLt 13.1 on an RTX 5090 pins an algorithm for gemm_torch.M32 that needs the whole 1 MiB of its limit)
    let entry = candidates
        .iter()
        .zip(&needs)
        .find(|(e, (bytes, _))| *bytes > 16 && bytes + 256 <= e.workspace_bytes)
        .map_or(candidates[0], |(e, _)| *e);
    let gemm = manifest.gemm(&gpu.ctx, &entry.stem, &[], arch).unwrap();
    let (m, n, k) = (entry.m as usize, entry.n as usize, entry.k as usize);
    let (a, b, bias) = (gpu.zeros(m * k * 2), gpu.zeros(n * k * 2), gpu.zeros(n * 2));
    let (mut out, mut tiny, mut workspace) =
        (gpu.zeros(m * n * 2), gpu.zeros(16), gemm.alloc_workspace(&gpu.stream).unwrap());
    let (a_shape, b_shape, bias_shape, out_shape, tiny_shape, ws_shape) =
        ([m, k], [n, k], [n], [m, n], [16usize], [workspace.len()]);
    macro_rules! operands {
        ($out:expr, $workspace:expr $(,)?) => {
            [
                TensorRef::<Bf16>::from_cuda(&a.slice, &a_shape).unwrap().into_arg(),
                TensorRef::<Bf16>::from_cuda(&b.slice, &b_shape).unwrap().into_arg(),
                TensorRef::<Bf16>::from_cuda(&bias.slice, &bias_shape).unwrap().into_arg(),
                $out,
                $workspace,
            ]
        };
    }
    if gemm.workspace_required() > 16 {
        let e = gemm
            .launch(
                s,
                &mut operands!(
                    TensorMut::<Bf16>::from_cuda(&mut out.slice, &out_shape).unwrap().into_arg(),
                    TensorMut::<U8>::from_cuda(&mut tiny.slice, &tiny_shape).unwrap().into_arg(),
                ),
            )
            .unwrap_err();
        check(
            "a GEMM workspace that is too small",
            e.precondition_kind() == Some(PreconditionKind::Shape) && e.to_string().contains("workspace"),
        );
    } else {
        // (every algorithm pinned on this device needs no workspace: any workspace is enough, the other checks of it still hold)
        println!("rust gate: the pinned algorithm of '{}' needs no workspace: no workspace is too small", entry.stem);
    }
    // the workspace is bytes
    let e = gemm
        .launch(
            s,
            &mut operands!(
                TensorMut::<Bf16>::from_cuda(&mut out.slice, &out_shape).unwrap().into_arg(),
                TensorMut::<Bf16>::from_cuda(&mut tiny.slice, &[8usize]).unwrap().into_arg(),
            ),
        )
        .unwrap_err();
    check("a GEMM workspace that is not bytes", e.precondition_kind() == Some(PreconditionKind::Dtype));
    // 256-byte aligned: a workspace that starts 8 bytes into its slice is not (with every byte the algorithm needs, so that only its address is
    // refused: a pinned algorithm may need the whole allocation)
    let strides = [1usize];
    let mut padded = gpu.zeros(ws_shape[0] + 8);
    let e = gemm
        .launch(
            s,
            &mut operands!(
                TensorMut::<Bf16>::from_cuda(&mut out.slice, &out_shape).unwrap().into_arg(),
                TensorMut::<U8>::from_cuda_strided(&mut padded.slice, &ws_shape, &strides, 8).unwrap().into_arg(),
            ),
        )
        .unwrap_err();
    check(
        "a GEMM workspace that is not 256-byte aligned",
        e.precondition_kind() == Some(PreconditionKind::PointerAlignment),
    );
    // it must not overlap the result: two regions over one buffer, the result and a workspace of the bytes the algorithm needs (at least)
    let shared = gpu.zeros((m * n * 2).max(gemm.workspace_required() as usize));
    // SAFETY: both regions are the shared buffer's own memory, which outlives the call; nothing is launched (it is refused).
    let (out_region, ws_region) =
        unsafe { (gpu.unbound_region(&shared, shared.nbytes()), gpu.unbound_region(&shared, shared.nbytes())) };
    let overlap_shape = [shared.nbytes() as usize];
    let e = gemm
        .launch(
            s,
            &mut operands!(
                TensorMut::<Bf16>::new(out_region, &out_shape).unwrap().into_arg(),
                TensorMut::<U8>::new(ws_region, &overlap_shape).unwrap().into_arg(),
            ),
        )
        .unwrap_err();
    check("a GEMM workspace that overlaps the result", e.precondition_kind() == Some(PreconditionKind::Alias));
    let e = gemm
        .launch(
            s,
            &mut operands!(
                TensorRef::<Bf16>::from_cuda(&out.slice, &out_shape).unwrap().into_arg(),
                TensorMut::<U8>::from_cuda(&mut workspace, &ws_shape).unwrap().into_arg(),
            ),
        )
        .unwrap_err();
    check("a GEMM result that is read only", e.precondition_kind() == Some(PreconditionKind::Access));
    let mut without = Vec::from(operands!(
        TensorMut::<Bf16>::from_cuda(&mut out.slice, &out_shape).unwrap().into_arg(),
        TensorMut::<U8>::from_cuda(&mut workspace, &ws_shape).unwrap().into_arg(),
    ));
    without.pop();
    let e = gemm.launch(s, &mut without).unwrap_err();
    check("a GEMM with no workspace", matches!(&e, Error::Launch(m) if m.contains("workspace")));
    let a_more = gpu.zeros((m + 1) * k * 2);
    let mut out_more = gpu.zeros((m + 1) * n * 2);
    let (a_more_shape, out_more_shape) = ([m + 1, k], [m + 1, n]);
    let mut wrong = operands!(
        TensorMut::<Bf16>::from_cuda(&mut out_more.slice, &out_more_shape).unwrap().into_arg(),
        TensorMut::<U8>::from_cuda(&mut workspace, &ws_shape).unwrap().into_arg(),
    );
    wrong[0] = TensorRef::<Bf16>::from_cuda(&a_more.slice, &a_more_shape).unwrap().into_arg();
    let e = gemm.launch(s, &mut wrong).unwrap_err();
    check("a GEMM at a size that is not its bucket", e.precondition_kind() == Some(PreconditionKind::Bucket));
    let e = manifest.gemm(&gpu.ctx, &entry.stem, &[], other_arch(Arch::of_context(&gpu.ctx).unwrap())).unwrap_err();
    check(
        "a GEMM asked for another architecture than the device's",
        matches!(&e, Error::NoBinary(_) | Error::Unsupported(_)),
    );

    // a cuBLASLt of another version than the one that pinned the algorithm (the edited manifest is trusted, as a pin would be made again)
    let here = tilefish::cublaslt_version().expect("cuBLASLt is on this machine");
    let tmp = copy_of_the_manifest("version");
    let mut doc = read_json(&tmp.join("manifest.json"));
    for e in doc["library"].as_array_mut().unwrap().iter_mut().filter(|e| e.get("cublaslt_version").is_some()) {
        e["cublaslt_version"] = (here + 100).into(); // (the GEMMs: a cuDNN convolution has no cublaslt_version)
    }
    write_json(&tmp.join("manifest.json"), &doc);
    let other = Manifest::load(&tmp, Pin::TrustDirectory).unwrap();
    let e = other.gemm(&gpu.ctx, &entry.stem, &[], arch).unwrap_err();
    check(
        "a cuBLASLt of another version than the one that pinned the algorithm",
        matches!(&e, Error::Manifest(m) if m.contains(&format!("pinned the cuBLASLt algorithm of '{}'", entry.stem))
            && m.contains(&format!("with cuBLASLt {}", here + 100))
            && m.contains(&format!("this process has cuBLASLt {here}"))),
    );
    // ... and an algorithm that cuBLASLt would not have written (a tile id past what its id has) is refused before cublasLtMatmulAlgoCheck, which
    // crashes the process on some of those, can see it
    let mut doc = read_json(&tmp.join("manifest.json"));
    for e in doc["library"].as_array_mut().unwrap().iter_mut().filter(|e| e.get("cublaslt_version").is_some()) {
        e["cublaslt_version"] = here.into();
        let mut algo = e["algo"].as_str().unwrap().to_owned().into_bytes();
        algo[8..16].fill(b'f'); // the second 32-bit word of the first eight bytes: the tile id
        e["algo"] = String::from_utf8(algo).unwrap().into();
    }
    write_json(&tmp.join("manifest.json"), &doc);
    let corrupt = Manifest::load(&tmp, Pin::TrustDirectory).unwrap();
    let e = corrupt.gemm(&gpu.ctx, &entry.stem, &[], arch).unwrap_err();
    check(
        "a pinned algorithm with a tile id that its algorithm id does not have",
        matches!(&e, Error::Manifest(m) if m.contains("is not one cuBLASLt produces")),
    );
    let _ = std::fs::remove_dir_all(&tmp);

    // an algorithm whose split-K adds its partial sums in bf16 runs only for an entry that opts in (`allow_bf16_reduction`): the imported entries
    // of the gate (on a fresh export) load as they are, and the same entries without the opt-in are refused
    let opted: Vec<_> = manifest
        .library()
        .iter()
        .filter(|e| e.allow_bf16_reduction && e.algo_source == AlgoSource::Imported && e.arch == arch.to_string())
        .collect();
    if opted.is_empty() {
        println!(
            "rust gate: no entry opts in to bf16 split-K partial sums (a committed fixture, or no such split-K on this device)"
        );
    } else {
        for e in &opted {
            assert!(manifest.gemm(&gpu.ctx, &e.stem, &[], arch).is_ok(), "{} loads", e.stem);
        }
        let tmp = copy_of_the_manifest("bf16-reduction");
        let mut doc = read_json(&tmp.join("manifest.json"));
        for e in doc["library"].as_array_mut().unwrap() {
            e.as_object_mut().unwrap().remove("allow_bf16_reduction");
        }
        write_json(&tmp.join("manifest.json"), &doc);
        let strict = Manifest::load(&tmp, Pin::TrustDirectory).unwrap();
        let refused: Vec<String> = opted
            .iter()
            .filter_map(|e| strict.gemm(&gpu.ctx, &e.stem, &[], arch).err().map(|err| err.to_string()))
            .collect();
        check(
            "a split-K with bf16 partial sums in an entry that does not opt in",
            refused.len() >= 2 && refused.iter().all(|m| m.contains("bf16")),
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    // a cubin of another architecture, under the name of this one: its ELF header says so
    let tmp = copy_of_the_manifest("arch");
    let elsewhere = other_arch(arch);
    let theirs_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join(elsewhere.to_string());
    let theirs_doc = read_json(&theirs_dir.join("manifest.json"));
    let theirs = theirs_doc["kernels"]
        .as_array()
        .unwrap()
        .iter()
        .find(|k| k["stem"] == "gelu_erf")
        .expect("gelu_erf in the other architecture's fixture")
        .clone();
    let mut doc = read_json(&tmp.join("manifest.json"));
    let mine = doc["kernels"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|k| k["stem"] == "gelu_erf" && k["arch"] == arch.to_string())
        .unwrap();
    std::fs::copy(theirs_dir.join(theirs["cubin"].as_str().unwrap()), tmp.join(mine["cubin"].as_str().unwrap()))
        .unwrap();
    mine["sha256"] = theirs["sha256"].clone();
    mine["sha256_code"] = theirs["sha256_code"].clone();
    write_json(&tmp.join("manifest.json"), &doc);
    let e = Manifest::load(&tmp, Pin::TrustDirectory).unwrap_err();
    check(
        "a cubin of another architecture under the name of this one",
        matches!(&e, Error::Manifest(m) if m.contains(&format!("is for {elsewhere}")) && m.contains(&arch.to_string())),
    );
    let _ = std::fs::remove_dir_all(&tmp);

    // a manifest of schema 2 is told to be exported again
    let tmp = copy_of_the_manifest("schema2");
    let mut doc = read_json(&tmp.join("manifest.json"));
    doc["schema"] = 2.into();
    doc.as_object_mut().unwrap().remove("library");
    write_json(&tmp.join("manifest.json"), &doc);
    let e = Manifest::load(&tmp, Pin::TrustDirectory).unwrap_err();
    check(
        "a manifest of schema 2",
        matches!(&e, Error::Manifest(m) if m.contains("schema 2") && m.contains("Export it again")),
    );
    let _ = std::fs::remove_dir_all(&tmp);
    println!("rust gate: {refused} refusals of schema 3 checked");
}

/// Capture `launch` (which enqueues on the stream of `gpu`) in a CUDA graph, run the graph three times (`out` cleared before each) and compare
/// `out` with what Python's replay computed.
fn capture_and_run(gpu: &Gpu, launch: &dyn Fn() -> Result<(), Error>, out: &mut CudaSlice<u8>, expect: &[u8]) {
    capture_and_run_in(gpu, launch, out, expect, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
}

/// [`capture_and_run`] with the capture in `mode`.
fn capture_and_run_in(
    gpu: &Gpu,
    launch: &dyn Fn() -> Result<(), Error>,
    out: &mut CudaSlice<u8>,
    expect: &[u8],
    mode: sys::CUstreamCaptureMode,
) {
    let stream = gpu.stream.cu_stream();
    let mut graph: sys::CUgraph = std::ptr::null_mut();
    // SAFETY (the driver calls below): `stream` is a live stream of the current context; the graph handles come from the driver.
    unsafe {
        let begin = sys::cuStreamBeginCapture_v2(stream, mode);
        assert_eq!(begin, sys::CUresult::CUDA_SUCCESS, "cuStreamBeginCapture");
    }
    let launched = launch();
    unsafe {
        let end = sys::cuStreamEndCapture(stream, &mut graph);
        assert_eq!(end, sys::CUresult::CUDA_SUCCESS, "cuStreamEndCapture");
    }
    launched.expect("the launch is captured");
    gpu.stream.synchronize().unwrap();
    assert!(
        gpu.stream.clone_dtoh(out).unwrap().iter().all(|b| *b == 0),
        "a captured launch runs nothing: the output is untouched"
    );
    let mut exec: sys::CUgraphExec = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0),
            sys::CUresult::CUDA_SUCCESS,
            "cuGraphInstantiate"
        );
    }
    for run in 0..3 {
        gpu.stream.memset_zeros(out).unwrap();
        unsafe {
            assert_eq!(sys::cuGraphLaunch(exec, stream), sys::CUresult::CUDA_SUCCESS, "cuGraphLaunch");
        }
        gpu.stream.synchronize().unwrap();
        assert_eq!(
            gpu.stream.clone_dtoh(out).unwrap(),
            expect,
            "run {run}: the graph's output is Python's replay, byte for byte"
        );
    }
    unsafe {
        let _ = sys::cuGraphExecDestroy(exec);
        let _ = sys::cuGraphDestroy(graph);
    }
    gpu.stream.memset_zeros(out).unwrap();
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array().unwrap().iter().map(|d| d.as_u64().unwrap() as usize).collect()
}

/// A strided kernel and a GEMM captured in a CUDA graph with regions and `unsafe launch_raw` (and the kernel with the safe `launch`, which
/// captures regions too): the graph computes what Python's replay did, byte for byte, every time it runs. The loads (the module, the cuBLASLt
/// handle and the check of the algorithm) and the allocation of the workspace are before the capture.
#[test]
fn graph_capture_of_a_strided_kernel_and_of_a_gemm() {
    let (gpu, manifest, cases) = (Gpu::new(), manifest(), cases());
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let stream = gpu.stream.cu_stream();

    // -- a strided kernel: a view of a fused qkv
    let case = cases_where(&cases, |c| c["stem"] == "head_copy" && has_view(c))
        .into_iter()
        .next()
        .expect("a strided head_copy case");
    let kernel = manifest.kernel(&gpu.ctx, "head_copy", &[], arch).unwrap();
    let mut tensors = tensors_of(&gpu, &case);
    let expect = read(&gate_dir().join(case["tensors"][1]["expect"].as_str().unwrap()));
    let (x_shape, x_strides, x_offset) = (
        usizes(&case["tensors"][0]["shape"]),
        usizes(&case["tensors"][0]["strides"]),
        case["tensors"][0]["offset"].as_u64().unwrap() as usize,
    );
    let y_shape = usizes(&case["tensors"][1]["shape"]);
    gpu.stream.synchronize().unwrap();
    // SAFETY: the buffers are used until the end of this function, outlive the graph, and nothing else uses them while it is captured or run.
    let (xr, yr) = unsafe {
        (
            gpu.unbound_region(&tensors[0].1, tensors[0].1.nbytes()),
            gpu.unbound_region(&tensors[1].1, tensors[1].1.nbytes()),
        )
    };
    for raw in [true, false] {
        let launch = || {
            let x = TensorRef::<Bf16>::new_strided(xr, &x_shape, &x_strides, x_offset)?;
            let y = TensorMut::<Bf16>::new(yr, &y_shape)?;
            if raw {
                // SAFETY: `stream` is the handle of a stream of the kernel's context; the buffers outlive the graph.
                unsafe { kernel.launch_raw(stream, &[x.into_arg(), y.into_arg()]) }
            } else {
                kernel.launch(&gpu.stream, &mut [x.into_arg(), y.into_arg()])
            }
        };
        capture_and_run(&gpu, &launch, &mut tensors[1].1.slice, &expect);
    }
    println!(
        "rust gate: a strided kernel captured in a CUDA graph (launch and launch_raw, with regions) ran 3 times each and matched Python's replay"
    );

    // -- a GEMM with a bias, the smallest of the gate
    let case = cases_where(&cases, |c| is_bf16_gemm(c) && tensors_json(c).len() == 4)
        .into_iter()
        .min_by_key(|c| tensors_json(c)[1]["nbytes"].as_u64().unwrap())
        .expect("a GEMM case with a bias");
    let stem = case["stem"].as_str().unwrap().to_owned();
    let gemm = manifest.gemm(&gpu.ctx, &stem, &[], arch).unwrap();
    let mut workspace = gemm.alloc_workspace(&gpu.stream).unwrap();
    let mut tensors = tensors_of(&gpu, &case);
    let last = tensors.len() - 1;
    let expect = read(&gate_dir().join(case["tensors"][last]["expect"].as_str().unwrap()));
    let shapes: Vec<Vec<usize>> = tensors_json(&case).iter().map(|t| usizes(&t["shape"])).collect();
    let ws_shape = [workspace.len()];
    gpu.stream.synchronize().unwrap();
    // SAFETY: as above.
    let regions: Vec<DevicePtr<'static>> =
        unsafe { tensors.iter().map(|(_, b)| gpu.unbound_region(b, b.nbytes())).collect() };
    let ws = unsafe { DevicePtr::from_raw(workspace.device_ptr(&gpu.stream).0, workspace.len() as u64, 0) };
    let launch = || {
        let mut args: Vec<TensorArg<'_>> = Vec::new();
        for (i, shape) in shapes.iter().enumerate() {
            let access = if i == last { Access::InOut } else { Access::In };
            args.push(TensorArg::new(regions[i], shape, DType::Bf16, access)?);
        }
        args.push(TensorArg::new(ws, &ws_shape, DType::U8, Access::InOut)?);
        // SAFETY: the stream is the GEMM's; the regions are the buffers' own, which outlive the graph.
        unsafe { gemm.launch_raw(stream, &args) }
    };
    capture_and_run(&gpu, &launch, &mut tensors[last].1.slice, &expect);
    let _ = &mut workspace;
    println!(
        "rust gate: the GEMM '{stem}' captured in a CUDA graph with launch_raw and regions ran 3 times and matched Python's replay"
    );
}

/// A GEMM launch of slices is refused while the stream captures, as a kernel's is: a graph would hold their addresses.
#[test]
fn a_gemm_of_slices_on_a_capturing_stream_is_an_error_and_not_a_graph() {
    let (gpu, manifest, cases) = (Gpu::new(), manifest(), cases());
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let case = cases_where(&cases, |c| is_bf16_gemm(c) && tensors_json(c).len() == 3)
        .into_iter()
        .min_by_key(|c| tensors_json(c)[1]["nbytes"].as_u64().unwrap())
        .expect("a GEMM case without a bias");
    let gemm = manifest.gemm(&gpu.ctx, case["stem"].as_str().unwrap(), &[], arch).unwrap();
    let mut workspace = gemm.alloc_workspace(&gpu.stream).unwrap();
    let ws_shape = [workspace.len()];
    let mut bufs: Vec<Buf> = tensors_of(&gpu, &case).into_iter().map(|(_, b)| b).collect();
    gpu.stream.synchronize().unwrap();
    assert!(gpu.ctx.is_in_multi_stream_mode());
    let (a, rest) = bufs.split_first_mut().unwrap();
    let (b, rest) = rest.split_first_mut().unwrap();
    let out = &mut rest[0];
    let mut args =
        vec![r::<Bf16>(a).unwrap().into_arg(), r::<Bf16>(b).unwrap().into_arg(), m::<Bf16>(out).unwrap().into_arg()];
    args.push(TensorMut::<U8>::from_cuda(&mut workspace, &ws_shape).unwrap().into_arg());
    gpu.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
    let refused = gemm.launch(&gpu.stream, &mut args);
    let ended = gpu.stream.end_capture(sys::CUgraphInstantiate_flags(0));
    let e = refused.expect_err("the launch of slices was captured");
    assert!(matches!(&e, Error::Launch(why) if why.contains("capturing") && why.contains("launch_raw")), "{e:?}");
    if let Ok(Some(graph)) = ended {
        graph.launch().unwrap(); // whatever was captured (nothing) runs
    }
    gpu.stream.synchronize().unwrap();
    assert!(gpu.download(&bufs[2]).iter().all(|b| *b == 0), "nothing was captured and nothing was launched");
    println!("rust gate: a GEMM of slices on a capturing stream: {e}");
}

/// What the tests of launches on other streams of a GEMM and of a strided kernel share, as `Race` does for the gelu: the slices are allocated and
/// freed on `s1`, the launch under test is on `s2`, which a host function holds back, so that the slices are freed and allocated again while it is
/// queued. The expected output is what the launch gave on one stream with nothing else going on.
struct Held {
    gpu: Gpu,
    s1: Arc<CudaStream>,
    s2: Arc<CudaStream>,
}

impl Held {
    fn new() -> Self {
        let gpu = Gpu::new();
        let (s1, s2) = (gpu.stream.clone(), gpu.ctx.new_stream().unwrap());
        Self { gpu, s1, s2 }
    }

    /// Hold `s2` back: nothing queued on it from now runs until the returned thread has released it (after 150 ms).
    fn hold(&self) -> std::thread::JoinHandle<()> {
        RELEASE.store(false, Ordering::Release);
        // SAFETY: the function only waits for an atomic and takes no argument.
        unsafe { result::stream::launch_host_function(self.s2.cu_stream(), hold_until_released, std::ptr::null_mut()) }
            .expect("a host function on the second stream");
        std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(150));
            RELEASE.store(true, Ordering::Release);
        })
    }

    /// Upload the inputs of a case on `s1`, and make the outputs zeros there.
    fn bufs(&self, case: &Value) -> Vec<Buf> {
        tensors_of(&self.gpu, case).into_iter().map(|(_, b)| b).collect()
    }
}

/// Run `case` of the gate on `stream` with the typed arguments of `launch_generic`, on slices that live on `s1`.
fn launch_case_on(
    held: &Held,
    manifest: &Manifest,
    case: &Value,
    stream: &CudaStream,
    bufs: &mut [Buf],
) -> Result<(), Error> {
    let arch = Arch::of_context(&held.gpu.ctx)?;
    let stem = case["stem"].as_str().unwrap();
    let mut args: Vec<TensorArg<'_>> = Vec::new();
    for (t, buf) in tensors_json(case).iter().zip(bufs.iter_mut()) {
        args.push(arg_of(buf, t["dtype"].as_str().unwrap(), t["role"].as_str().unwrap())?);
    }
    if is_gemm(case) {
        let gemm = manifest.gemm(&held.gpu.ctx, stem, &[], arch)?;
        // the workspace on `s1` as well, and kept until the end of the test through `args`' borrow
        let mut workspace = gemm.alloc_workspace(&held.s1)?;
        let shape = [workspace.len()];
        args.push(TensorMut::<U8>::from_cuda(&mut workspace, &shape)?.into_arg());
        let launched = gemm.launch(stream, &mut args);
        drop(args);
        drop(workspace);
        return launched;
    }
    manifest.kernel(&held.gpu.ctx, stem, &[], arch)?.launch(stream, &mut args)
}

/// The rounds of the hazard tests of a case: freed and allocated again, on `s1`, while the launch is queued on `s2`: its first tensor (an input) with
/// the memory of another input put in its place, and its last (the output) with a known pattern; the kernel must read what the input held
/// and must not write into what is allocated in place of the output. 20 rounds of each; none may go wrong.
fn rounds_of_a_launch_on_another_stream(what: &str, case_filter: impl Fn(&Value) -> bool) {
    let (held, manifest, cases) = (Held::new(), manifest(), cases());
    let case = cases_where(&cases, case_filter)
        .into_iter()
        .next()
        .unwrap_or_else(|| panic!("{what}: no such case in the gate"));
    let expect = read(&gate_dir().join(tensors_json(&case).last().unwrap()["expect"].as_str().unwrap()));
    let last = tensors_json(&case).len() - 1;
    let mut wrong = [0usize; 2];
    for (which, free_input) in [(0usize, true), (1, false)] {
        for _ in 0..20 {
            let mut bufs = held.bufs(&case);
            held.s1.synchronize().unwrap();
            let releaser = held.hold();
            launch_case_on(&held, &manifest, &case, &held.s2, &mut bufs).unwrap();
            // the slices are freed while the launch is queued behind the held-back stream, and the memory is allocated again
            let again = if free_input {
                let victim = bufs.remove(0);
                let size = victim.slice.len();
                drop(victim);
                // the same size as the input, with bytes that are not the input's, so that a read of it is told apart
                let filler: Vec<u8> = (0..size).map(|i| (i % 251) as u8 | 0x11).collect();
                (0..3).map(|_| held.s1.clone_htod(&filler).unwrap()).collect::<Vec<_>>()
            } else {
                let victim = bufs.pop().unwrap();
                let size = victim.slice.len();
                drop(victim);
                (0..3).map(|_| held.s1.clone_htod(&vec![0xA5u8; size]).unwrap()).collect::<Vec<_>>()
            };
            releaser.join().unwrap();
            held.gpu.ctx.synchronize().unwrap();
            let bad = if free_input {
                // the output is the last buffer that is left
                held.s1.clone_dtoh(&bufs[last - 1].slice).unwrap() != expect
            } else {
                again.iter().any(|z| held.s1.clone_dtoh(z).unwrap().iter().any(|b| *b != 0xA5))
            };
            wrong[which] += usize::from(bad);
            drop(again);
        }
    }
    println!(
        "rust gate: {what}: {} of 20 rounds wrong with the input freed, {} of 20 with the output freed",
        wrong[0], wrong[1]
    );
    assert_eq!(wrong, [0, 0], "{what}: a launch read or wrote memory that had been freed and allocated again");
}

/// The free of a GEMM's slices is ordered after the GEMM, which is enqueued on a stream that is held back: it reads its inputs as they were and does
/// not write into the memory that took the place of its output.
#[test]
fn a_gemm_on_another_stream_is_ordered_against_the_free_of_its_slices() {
    rounds_of_a_launch_on_another_stream("a GEMM on a held-back second stream, its slices freed on the first", |c| {
        is_gemm(c) && tensors_json(c).len() == 3 && tensors_json(c)[0]["shape"][0] == 32
    });
}

/// The same for a strided kernel: the launch is given a view of the bytes of its slice from the first element on, and cudarc still orders and
/// records the use of the slice.
#[test]
fn a_strided_launch_on_another_stream_is_ordered_against_the_free_of_its_slice() {
    rounds_of_a_launch_on_another_stream(
        "a strided kernel on a held-back second stream, its slices freed on the first",
        |c| c["stem"] == "head_copy" && has_view(c) && tensors_json(c)[0]["offset"].as_u64().unwrap() > 0,
    );
}

/// A tensor the kernel writes may be a view of a larger slice that starts at an element of it: the kernel writes there and nowhere else (the
/// launch hands cudarc the bytes of the slice from the first element on, and the kernel is given that address).
#[test]
fn a_written_view_lands_at_its_offset_and_nowhere_else() {
    let (gpu, manifest, cases) = (Gpu::new(), manifest(), cases());
    let case = cases["cases"].as_array().unwrap().iter().find(|c| c["launcher"] == "GeluErf").expect("a GeluErf case");
    let mut tensors = tensors_of(&gpu, case).into_iter();
    let ((_, x), (_, y)) = (tensors.next().unwrap(), tensors.next().unwrap());
    let expect = read(&gate_dir().join(case["tensors"][1]["expect"].as_str().unwrap()));
    let launcher = generated::GeluErf::load(&manifest, &gpu.ctx).unwrap();
    let n = y.shape[0];
    for offset in [8usize, 16, 24] {
        // a slice for the result with `offset` elements before it and 8 after, all 0xAB
        let mut storage = gpu.upload(&vec![0xABu8; (offset + n + 8) * 2]);
        let strides = [1usize];
        {
            let out = TensorMut::<Bf16>::from_cuda_strided(&mut storage.slice, &y.shape, &strides, offset).unwrap();
            launcher.launch(&gpu.stream, r::<Bf16>(&x).unwrap(), out).unwrap();
        }
        let got = gpu.download(&storage);
        assert!(got[..offset * 2].iter().all(|b| *b == 0xAB), "offset {offset}: bytes before the view were written");
        assert_eq!(&got[offset * 2..(offset + n) * 2], &expect[..], "offset {offset}: the view holds Python's replay");
        assert!(
            got[(offset + n) * 2..].iter().all(|b| *b == 0xAB),
            "offset {offset}: bytes after the view were written"
        );
    }
    println!(
        "rust gate: a written view of a slice (offsets 8, 16 and 24 elements) holds Python's replay and nothing around it changed"
    );
}

/// The GEMMs of the gate are pinned to algorithms that need no workspace on this device, so none of them exercises the workspace of a launch.
/// `python/tests/rust_workspace_case.py` pins one whose algorithm does (split-K: `workspace_case/`): it runs with the caller's workspace, a
/// workspace of exactly the size the algorithm needs, one that is dirty (the result does not depend on its contents) and one captured in a CUDA
/// graph with regions, each the bytes Python's `replay` computed with the workspace of torch's allocator; and one byte less is refused.
#[test]
fn a_gemm_whose_algorithm_needs_a_workspace_runs_with_the_callers_and_matches_replay() {
    let dir = gate_dir().join("workspace_case");
    assert!(
        dir.exists(),
        "{} is not there: run python/tests/rust_workspace_case.py on the gate directory",
        dir.display()
    );
    let case = read_json(&dir.join("case.json"));
    let gpu = Gpu::new();
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let manifest = Manifest::load(dir.join("manifest"), Pin::TrustDirectory).unwrap();
    let stem = case["stem"].as_str().unwrap();
    let gemm = manifest.gemm(&gpu.ctx, stem, &[], arch).unwrap();
    let (m, n, k) = (
        case["m"].as_u64().unwrap() as usize,
        case["n"].as_u64().unwrap() as usize,
        case["k"].as_u64().unwrap() as usize,
    );
    assert_eq!(gemm.sizes(), (m as u64, n as u64, k as u64));
    let required = gemm.workspace_required() as usize;
    assert!(
        required > 0 && required as u64 <= gemm.workspace_bytes(),
        "the pinned algorithm needs a workspace: {required}"
    );
    assert_eq!(
        required as u64,
        case["workspace_required"].as_u64().unwrap(),
        "what cublasLtMatmulAlgoCheck says is what the heuristic said"
    );
    let (a, b, bias) = (read(&dir.join("a.bin")), read(&dir.join("b.bin")), read(&dir.join("bias.bin")));
    let expect = read(&dir.join("expect.bin"));
    let (a_shape, b_shape, bias_shape, out_shape) = ([m, k], [n, k], [n], [m, n]);
    let (a_buf, b_buf, bias_buf) = (gpu.upload(&a), gpu.upload(&b), gpu.upload(&bias));

    // a workspace of the entry's size (zeros), of exactly what the algorithm needs (dirty: 0xFF), and what a launch needs minus one
    for (what, mut workspace) in [
        ("the entry's workspace", gemm.alloc_workspace(&gpu.stream).unwrap()),
        ("exactly the workspace the algorithm needs, dirty", gpu.stream.clone_htod(&vec![0xFFu8; required]).unwrap()),
    ] {
        let mut out = gpu.zeros(m * n * 2);
        let ws_shape = [workspace.len()];
        gemm.launch(
            &gpu.stream,
            &mut [
                TensorRef::<Bf16>::from_cuda(&a_buf.slice, &a_shape).unwrap().into_arg(),
                TensorRef::<Bf16>::from_cuda(&b_buf.slice, &b_shape).unwrap().into_arg(),
                TensorRef::<Bf16>::from_cuda(&bias_buf.slice, &bias_shape).unwrap().into_arg(),
                TensorMut::<Bf16>::from_cuda(&mut out.slice, &out_shape).unwrap().into_arg(),
                TensorMut::<U8>::from_cuda(&mut workspace, &ws_shape).unwrap().into_arg(),
            ],
        )
        .unwrap();
        assert_eq!(gpu.download(&out), expect, "{what}: the result is Python's replay, byte for byte");
    }
    let mut out = gpu.zeros(m * n * 2);
    let mut short = gpu.zeros(required - 1);
    let short_shape = [required - 1];
    let e = gemm
        .launch(
            &gpu.stream,
            &mut [
                TensorRef::<Bf16>::from_cuda(&a_buf.slice, &a_shape).unwrap().into_arg(),
                TensorRef::<Bf16>::from_cuda(&b_buf.slice, &b_shape).unwrap().into_arg(),
                TensorRef::<Bf16>::from_cuda(&bias_buf.slice, &bias_shape).unwrap().into_arg(),
                TensorMut::<Bf16>::from_cuda(&mut out.slice, &out_shape).unwrap().into_arg(),
                TensorMut::<U8>::from_cuda(&mut short.slice, &short_shape).unwrap().into_arg(),
            ],
        )
        .unwrap_err();
    assert!(e.precondition_kind() == Some(PreconditionKind::Shape) && e.to_string().contains("workspace"), "{e}");
    assert!(gpu.download(&out).iter().all(|b| *b == 0), "a refused launch writes nothing");

    // captured in a CUDA graph with regions: the workspace is the caller's, so nothing is allocated inside the capture
    let workspace = gemm.alloc_workspace(&gpu.stream).unwrap();
    let ws_len = workspace.len();
    gpu.stream.synchronize().unwrap();
    let stream = gpu.stream.cu_stream();
    // SAFETY: the buffers outlive the graph's launches (until the end of this function), and nothing else uses them meanwhile.
    let (ar, br, biasr, outr) = unsafe {
        (
            gpu.unbound_region(&a_buf, a_buf.nbytes()),
            gpu.unbound_region(&b_buf, b_buf.nbytes()),
            gpu.unbound_region(&bias_buf, bias_buf.nbytes()),
            gpu.unbound_region(&out, out.nbytes()),
        )
    };
    let wsr = unsafe { DevicePtr::from_raw(workspace.device_ptr(&gpu.stream).0, ws_len as u64, 0) };
    let ws_shape = [ws_len];
    let launch = || {
        let args = [
            TensorRef::<Bf16>::new(ar, &a_shape)?.into_arg(),
            TensorRef::<Bf16>::new(br, &b_shape)?.into_arg(),
            TensorRef::<Bf16>::new(biasr, &bias_shape)?.into_arg(),
            TensorMut::<Bf16>::new(outr, &out_shape)?.into_arg(),
            TensorMut::<U8>::new(wsr, &ws_shape)?.into_arg(),
        ];
        // SAFETY: the stream is the GEMM's; the regions are the buffers' own, which outlive the graph.
        unsafe { gemm.launch_raw(stream, &args) }
    };
    capture_and_run(&gpu, &launch, &mut out.slice, &expect);
    println!(
        "rust gate: the GEMM '{stem}' (m={m} n={n} k={k}, a split-K algorithm that needs {required} bytes of workspace) matches replay with the entry's workspace, with exactly {required} bytes (dirty) and in a CUDA graph; one byte less is refused"
    );
}

// -- launch shapes ---------------------------------------------------------------------------------------------------------------------

/// Whether the gate exported the kernels of `launch_kernels.py` (a fresh export on sm_90 or newer: a committed fixture has none).
fn has_launch_shapes(cases: &Value) -> bool {
    has_tma(cases) && !cases_where(cases, |c| c["stem"] == "product_scale").is_empty()
}

/// The launch shapes of `docs/en/manifest-schema-3.md`, sections 4.3 to 4.6, in a fresh export: a grid that multiplies two dimensions, a persistent
/// grid, a configuration per bucket (each bucket's warps), clusters of a Triton kernel (its compile option and its launch) and of a prebuilt binary,
/// a global scratch (its size per CTA and its alignment); each kernel loads, and the gate runs at least two cases of each (compared with Python's
/// replay by `rust_gate.py compare`).
#[test]
fn the_gate_has_launch_shapes() {
    let cases = cases();
    if !has_launch_shapes(&cases) {
        eprintln!("the gate runs a committed fixture, or a device before sm_90: no launch shape");
        return;
    }
    let (gpu, manifest) = (Gpu::new(), manifest());
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let entry = |stem: &str| {
        manifest.entry(stem, &arch.to_string()).unwrap_or_else(|| panic!("the gate's manifest has {stem}"))
    };
    assert_eq!(entry("product_scale").grid, "(cdiv(C*T, 1024),)");
    assert_eq!(entry("persistent_scale").persistent, Some(tilefish::Persistent { programs_per_sm: 1, sm_count: None }));
    assert_eq!((entry("rows_by_bucket.TB64").num_warps, entry("rows_by_bucket.TB4096").num_warps), (Some(2), Some(8)));
    let cluster = entry("cluster_scale");
    assert_eq!((cluster.launch.cluster(), cluster.kind), (Some([2, 1, 1]), tilefish::EntryKind::Triton));
    let swap = entry("cluster_swap");
    assert_eq!((swap.launch.cluster(), swap.kind), (Some([2, 1, 1]), tilefish::EntryKind::Binary));
    let desc = entry("desc_scale");
    assert_eq!(desc.launch.global_scratch_size, 256);
    assert!(desc.launch.global_scratch_align.is_some_and(|a| 256 % a == 0), "{:?}", desc.launch);
    let pdl = entry("pdl_scale");
    assert!((pdl.launch.launch_pdl, pdl.launch.cluster()) == (true, None));
    let cluster_pdl = entry("cluster_pdl_scale");
    assert_eq!((cluster_pdl.launch.launch_pdl, cluster_pdl.launch.cluster()), (true, Some([2, 1, 1])));
    let stems = [
        "product_scale",
        "persistent_scale",
        "rows_by_bucket.TB64",
        "rows_by_bucket.TB4096",
        "cluster_scale",
        "cluster_swap",
        "desc_scale",
        "pdl_scale",
        "cluster_pdl_scale",
    ];
    for stem in stems {
        let kernel = manifest.kernel(&gpu.ctx, stem, &[], arch).unwrap_or_else(|e| panic!("{stem} loads: {e}"));
        let n = cases_where(&cases, |c| c["stem"] == stem).len();
        assert!(n >= 2, "the gate has {n} cases of {stem}");
        if stem == "persistent_scale" {
            let sms = u64::try_from(
                gpu.ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).unwrap(),
            )
            .unwrap();
            assert_eq!(kernel.sm_count(), Some(sms), "a persistent kernel is loaded for the device's SMs");
        } else {
            assert_eq!(kernel.sm_count(), None);
        }
    }
    println!("rust gate: {} kernels of every launch shape load as the manifest records them", stems.len());
}

/// A persistent kernel on a partition of the device's SMs (`Manifest::with_sm_partition`): loaded for that many SMs (another load than the whole
/// device's), it gives Python's bytes on 1, 8 and 16 of them; one declared for 30 SMs (`persistent_pinned`, on a device of 30) is refused on 16.
#[test]
fn a_persistent_kernel_gives_the_same_bytes_on_every_partition() {
    let cases = cases();
    if !has_launch_shapes(&cases) {
        eprintln!("no launch shape in this gate");
        return;
    }
    let (gpu, manifest) = (Gpu::new(), manifest());
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let case = cases_where(&cases, |c| c["stem"] == "persistent_scale").into_iter().last().expect("a case");
    let expect = read(&gate_dir().join(case["tensors"][1]["expect"].as_str().unwrap()));
    for sms in [1u64, 8, 16] {
        let on = manifest.with_sm_partition(Some(sms));
        let kernel = on.kernel(&gpu.ctx, "persistent_scale", &[], arch).unwrap();
        assert_eq!(kernel.sm_count(), Some(sms));
        let (_, mut bufs): (Vec<String>, Vec<Buf>) = tensors_of(&gpu, &case).into_iter().unzip();
        let (x, y) = bufs.split_at_mut(1);
        kernel
            .launch(&gpu.stream, &mut [r::<F32>(&x[0]).unwrap().into_arg(), m::<F32>(&mut y[0]).unwrap().into_arg()])
            .unwrap();
        assert_eq!(gpu.download(&y[0]), expect, "on a partition of {sms} SMs");
    }
    if manifest.entry("persistent_pinned", &arch.to_string()).is_some() {
        let e = manifest.with_sm_partition(Some(16)).kernel(&gpu.ctx, "persistent_pinned", &[], arch).unwrap_err();
        assert!(e.to_string().contains("declared for 30 SMs"), "{e}");
        let _ = manifest
            .kernel(&gpu.ctx, "persistent_pinned", &[], arch)
            .expect("it loads on the 30 SMs it is declared for");
    }
    println!("rust gate: a persistent kernel on partitions of 1, 8 and 16 SMs gave Python's bytes");
}

/// Kernels of every launch shape captured in a CUDA graph (`unsafe launch_raw` and the safe `launch`, on regions): clusters (`cuLaunchKernelEx` in a
/// capture), a global scratch (a region of the bytes the launch needs, last), a persistent grid and a configuration per bucket; every replay computes
/// Python's bytes.
#[test]
fn graph_capture_of_launch_shapes() {
    let cases = cases();
    if !has_launch_shapes(&cases) {
        eprintln!("no launch shape in this gate");
        return;
    }
    let (gpu, manifest) = (Gpu::new(), manifest());
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let stream = gpu.stream.cu_stream();
    let stems = [
        "cluster_scale",
        "cluster_swap",
        "desc_scale",
        "persistent_scale",
        "rows_by_bucket.TB4096",
        "product_scale",
        "pdl_scale",
        "cluster_pdl_scale",
    ];
    for stem in stems {
        let case = cases_where(&cases, |c| c["stem"] == stem).into_iter().last().expect("a case");
        let kernel = manifest.kernel(&gpu.ctx, stem, &[], arch).unwrap();
        let mut tensors = tensors_of(&gpu, &case);
        let scratch_bytes = case.get("global_scratch").and_then(Value::as_u64);
        let scratch = scratch_bytes.map(|n| gpu.zeros(n as usize));
        let last = tensors.len() - 1;
        let expect = read(&gate_dir().join(case["tensors"][last]["expect"].as_str().unwrap()));
        let shapes: Vec<(Vec<usize>, bool)> =
            tensors_json(&case).iter().map(|t| (usizes(&t["shape"]), t["role"] == "out")).collect();
        gpu.stream.synchronize().unwrap();
        // SAFETY: the buffers outlive the graph's launches (until the end of this iteration), and nothing else uses them meanwhile.
        let regions: Vec<DevicePtr<'static>> =
            unsafe { tensors.iter().map(|(_, b)| gpu.unbound_region(b, b.nbytes())).collect() };
        // SAFETY: as above, for the scratch.
        let scratch_region = scratch.as_ref().map(|s| unsafe { gpu.unbound_region(s, s.nbytes()) });
        let scratch_shape = [scratch_bytes.unwrap_or(0) as usize];
        for raw in [true, false] {
            let launch = || {
                let mut args: Vec<TensorArg<'_>> = Vec::new();
                for (region, (shape, out)) in regions.iter().zip(&shapes) {
                    args.push(TensorArg::new(*region, shape, DType::F32, if *out { Access::Out } else { Access::In })?);
                }
                if let Some(region) = scratch_region {
                    args.push(TensorArg::new(region, &scratch_shape, DType::U8, Access::Out)?);
                }
                if raw {
                    // SAFETY: `stream` is the handle of a stream of the kernel's context; the buffers outlive the graph.
                    unsafe { kernel.launch_raw(stream, &args) }
                } else {
                    kernel.launch(&gpu.stream, &mut args)
                }
            };
            capture_and_run(&gpu, &launch, &mut tensors[last].1.slice, &expect);
        }
    }
    println!(
        "rust gate: {} kernels of every launch shape captured in CUDA graphs (launch_raw and launch, regions) ran 3 times each and matched Python's replay",
        stems.len()
    );
}

/// Capturing a PDL kernel (`pdl_scale` and `cluster_pdl_scale`) after a predecessor kernel in Rust creates a
/// `CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC` edge in the captured graph (`cuGraphGetEdges_v2`) and produces Python's bytes.
#[test]
fn pdl_graph_capture_creates_programmatic_edge() {
    let cases = cases();
    if !has_launch_shapes(&cases) {
        eprintln!("no launch shape in this gate");
        return;
    }
    let (gpu, manifest) = (Gpu::new(), manifest());
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let stream = gpu.stream.cu_stream();
    for stem in ["pdl_scale", "cluster_pdl_scale"] {
        let case = cases_where(&cases, |c| c["stem"] == stem).into_iter().last().expect("a pdl case");
        let kernel = manifest.kernel(&gpu.ctx, stem, &[], arch).unwrap();
        assert!(kernel.plan().launch_pdl(), "{stem} must have launch_pdl=true");
        let tensors = tensors_of(&gpu, &case);
        let expect_step1 = read(&gate_dir().join(case["tensors"][1]["expect"].as_str().unwrap()));
        let shape = usizes(&tensors_json(&case)[0]["shape"]);
        let mid = gpu.zeros(tensors[1].1.nbytes() as usize);
        let mut out = gpu.zeros(tensors[1].1.nbytes() as usize);
        gpu.stream.synchronize().unwrap();
        // SAFETY: buffers outlive the captured graph and replays below, on this single stream.
        let (x_reg, mid_reg, out_reg) = unsafe {
            (
                gpu.unbound_region(&tensors[0].1, tensors[0].1.nbytes()),
                gpu.unbound_region(&mid, mid.nbytes()),
                gpu.unbound_region(&out, out.nbytes()),
            )
        };
        let mut graph: sys::CUgraph = std::ptr::null_mut();
        // SAFETY: `stream` is a live stream of the current context.
        unsafe {
            assert_eq!(
                sys::cuStreamBeginCapture_v2(stream, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
                sys::CUresult::CUDA_SUCCESS,
                "cuStreamBeginCapture_v2"
            );
        }
        let mut step1_args = [
            TensorArg::new(x_reg, &shape, DType::F32, Access::In).unwrap(),
            TensorArg::new(mid_reg, &shape, DType::F32, Access::Out).unwrap(),
        ];
        let mut step2_args = [
            TensorArg::new(mid_reg, &shape, DType::F32, Access::In).unwrap(),
            TensorArg::new(out_reg, &shape, DType::F32, Access::Out).unwrap(),
        ];
        kernel.launch(&gpu.stream, &mut step1_args).expect("step 1 capture");
        kernel.launch(&gpu.stream, &mut step2_args).expect("step 2 capture");
        // SAFETY: end matching capture on `stream`.
        unsafe {
            assert_eq!(sys::cuStreamEndCapture(stream, &mut graph), sys::CUresult::CUDA_SUCCESS, "cuStreamEndCapture");
        }
        // Inspect edges with cuGraphGetEdges_v2: must contain a PROGRAMMATIC edge from step 1 -> step 2.
        let mut num_edges: usize = 0;
        // SAFETY: querying edge count with null output buffers is defined by CUDA Driver API.
        unsafe {
            assert_eq!(
                sys::cuGraphGetEdges_v2(
                    graph,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut num_edges,
                ),
                sys::CUresult::CUDA_SUCCESS,
                "cuGraphGetEdges_v2(count)"
            );
        }
        assert_eq!(num_edges, 1, "{stem}: expected 1 edge between two sequential kernel launches");
        let mut from = vec![std::ptr::null_mut(); num_edges];
        let mut to = vec![std::ptr::null_mut(); num_edges];
        let mut edge_data = vec![
            sys::CUgraphEdgeData { from_port: 0, to_port: 0, type_: 0, reserved: [0; 5] };
            num_edges
        ];
        // SAFETY: output vectors have capacity `num_edges`.
        unsafe {
            assert_eq!(
                sys::cuGraphGetEdges_v2(graph, from.as_mut_ptr(), to.as_mut_ptr(), edge_data.as_mut_ptr(), &mut num_edges),
                sys::CUresult::CUDA_SUCCESS,
                "cuGraphGetEdges_v2(read)"
            );
        }
        assert_eq!(
            edge_data[0].type_,
            sys::CUgraphDependencyType::CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC as u8,
            "{stem}: expected PROGRAMMATIC edge type, got {:?}",
            edge_data[0]
        );
        assert_eq!(
            edge_data[0].from_port,
            sys::CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC as u8,
            "{stem}: expected PROGRAMMATIC from_port"
        );
        assert_eq!(
            edge_data[0].to_port,
            sys::CU_GRAPH_KERNEL_NODE_PORT_DEFAULT as u8,
            "{stem}: expected DEFAULT to_port"
        );
        // Instantiate, replay, and verify step 1 intermediate matches Python's replay and step 2 is 2*step1 + 1.
        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
        // SAFETY: `graph` is a valid captured graph and buffers remain live.
        unsafe {
            assert_eq!(sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0), sys::CUresult::CUDA_SUCCESS);
            assert_eq!(sys::cuGraphLaunch(exec, stream), sys::CUresult::CUDA_SUCCESS);
        }
        gpu.stream.synchronize().unwrap();
        assert_eq!(gpu.download(&mid), expect_step1, "{stem}: step 1 bytes differ from Python replay");
        let out_bytes = gpu.download(&out);
        let step1_f32: Vec<f32> = expect_step1.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect();
        let out_f32: Vec<f32> = out_bytes.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect();
        let expected_step2: Vec<f32> = step1_f32.iter().map(|&v| v * 2.0 + 1.0).collect();
        assert_eq!(out_f32, expected_step2, "{stem}: step 2 values differ");
        // SAFETY: destroy graph handles.
        unsafe {
            let _ = sys::cuGraphExecDestroy(exec);
            let _ = sys::cuGraphDestroy(graph);
        }
        gpu.stream.memset_zeros(&mut out.slice).unwrap();
    }
    println!("rust gate: PDL kernels (plain and cluster) form PROGRAMMATIC graph edges and match Python bytes");
}

/// A kernel with a global scratch is refused a scratch that is too small, misaligned or one of its own tensors, before anything is launched.
#[test]
fn a_global_scratch_that_does_not_hold_the_launch_is_refused() {
    let cases = cases();
    if !has_launch_shapes(&cases) {
        eprintln!("no launch shape in this gate");
        return;
    }
    let (gpu, manifest) = (Gpu::new(), manifest());
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let kernel = manifest.kernel(&gpu.ctx, "desc_scale", &[], arch).unwrap();
    let x = gpu.upload(&vec![1u8; 100 * 64 * 4]);
    let mut y = gpu.zeros(100 * 64 * 4);
    let mut scratch = gpu.zeros(4096);
    let shape = [100usize, 64]; // 2 programs: 512 bytes
    for (bytes, offset, want) in
        [(511usize, 0usize, PreconditionKind::Shape), (512, 128, PreconditionKind::PointerAlignment)]
    {
        let scratch_shape = [bytes];
        let view = &mut scratch.slice;
        let mut args = [
            TensorRef::<F32>::from_cuda(&x.slice, &shape).unwrap().into_arg(),
            TensorMut::<F32>::from_cuda(&mut y.slice, &shape).unwrap().into_arg(),
            TensorMut::<U8>::from_cuda_strided(view, &scratch_shape, &[1], offset).unwrap().into_arg(),
        ];
        let e = kernel.launch(&gpu.stream, &mut args).unwrap_err();
        assert_eq!(kind(&e), want, "{e}");
    }
    let e = kernel
        .launch(
            &gpu.stream,
            &mut [
                TensorRef::<F32>::from_cuda(&x.slice, &shape).unwrap().into_arg(),
                TensorMut::<F32>::from_cuda(&mut y.slice, &shape).unwrap().into_arg(),
            ],
        )
        .unwrap_err();
    assert!(e.to_string().contains("takes 3 tensors (x, y, global_scratch)"), "{e}");
    assert!(gpu.download(&y).iter().all(|b| *b == 0), "a refused launch wrote");
    println!("rust gate: a global scratch too small, misaligned, or missing is refused before the launch");
}

// -- TMA descriptors ---------------------------------------------------------------------------------------------------------------------

/// Whether the gate exported the kernels of `tma_kernels.py` (a fresh export on sm_90 or newer: a committed fixture has none).
fn has_tma(cases: &Value) -> bool {
    cases["manifest"] == "manifest"
        && cases["arch"]
            .as_str()
            .and_then(|a| a.strip_prefix("sm_"))
            .and_then(|n| n.parse::<u32>().ok())
            .is_some_and(|n| n >= 90)
}

/// Parameters that are TMA descriptors (`TensorDesc`, manifest kind `tensordesc`): the crate reads each as a pointer with its `tensor_map`, takes
/// `1 + 2 * rank` slots of `kernelParams` for it (the loaded function was checked to take them: 128 bytes, then 4 and 8 per axis), and records
/// the box the compiled kernel copies (a [32, 256] bf16 block with a 128-byte swizzle is copied as [32, 64] boxes); the gate runs every kernel of
/// `tma_kernels.py`, whose bytes `byte_identity` holds to Python's.
#[test]
fn the_gate_has_tma_descriptors() {
    let cases = cases();
    if !has_tma(&cases) {
        eprintln!("the gate runs a committed fixture, or a device before sm_90: no TMA descriptor");
        return;
    }
    let (gpu, manifest) = (Gpu::new(), manifest());
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let mm = manifest.entry("tma_matmul", &arch.to_string()).expect("the gate's manifest has tma_matmul");
    let layout: Vec<(String, usize, Vec<usize>)> =
        mm.params.iter().map(|p| (p.name.clone(), p.slot, p.slots())).collect();
    assert_eq!(
        layout,
        [
            ("a".to_owned(), 0, vec![128, 4, 4, 8, 8]),
            ("b".to_owned(), 5, vec![128, 4, 4, 8, 8]),
            ("c".to_owned(), 10, vec![128, 4, 4, 8, 8]),
            ("k_len".to_owned(), 15, vec![4])
        ]
    );
    let c = mm.param("c").unwrap().tensor_map().expect("c is a descriptor");
    assert_eq!((c.block.as_slice(), c.box_shape.as_slice(), c.swizzle), (&[128, 128][..], &[128, 64][..], 128));
    let wide = manifest.entry("wide_copy", &arch.to_string()).unwrap();
    let x = wide.param("x").unwrap().tensor_map().unwrap();
    assert_eq!((x.data_type.as_str(), x.box_shape.as_slice()), ("CU_TENSOR_MAP_DATA_TYPE_BFLOAT16", &[32, 64][..]));
    let view = manifest.entry("tile_copy_view", &arch.to_string()).unwrap();
    assert!(matches!(
        &view.param("x").unwrap().kind,
        tilefish::ParamKind::Pointer { view: Some(_), tensor_map: Some(_), .. }
    ));
    for stem in ["tile_copy", "shift_rows", "wide_copy", "tma_matmul", "tile_copy_view", "gluon_tile_copy"] {
        let _ = manifest.kernel(&gpu.ctx, stem, &[], arch).unwrap_or_else(|e| panic!("{stem} loads: {e}"));
        let n = cases_where(&cases, |c| c["stem"] == stem).len();
        assert!(n >= 2, "the gate has {n} cases of {stem}");
    }
    assert_eq!(
        manifest.entry("gluon_tile_copy", &arch.to_string()).unwrap().source_digest_kind.as_deref(),
        Some("tilefish.gluon-ir.v1")
    );
    println!(
        "rust gate: six kernels with TMA descriptors (Triton and Gluon) load, and their maps are as the build recorded them"
    );
}

/// A tensor the driver could not make a map of is refused with a kind before anything is launched: an address that is not 16-byte aligned
/// (`pointer_alignment`), rows that are not a multiple of 16 bytes and a view whose row stride is not (`tensor_map`).
#[test]
fn a_descriptor_of_a_tensor_the_driver_refuses_is_refused_before_the_launch() {
    let cases = cases();
    if !has_tma(&cases) {
        eprintln!("no TMA descriptor in this gate");
        return;
    }
    let (gpu, manifest) = (Gpu::new(), manifest());
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let copy = manifest.kernel(&gpu.ctx, "tile_copy", &[], arch).unwrap();
    let view = manifest.kernel(&gpu.ctx, "tile_copy_view", &[], arch).unwrap();
    // an address 2 bytes past a 16-byte boundary (a dense view that starts at element 1)
    let src = gpu.upload(&vec![1u8; (64 * 64 + 8) * 2]);
    let mut out = gpu.zeros(64 * 64 * 2);
    let shape = [64usize, 64];
    let e = copy
        .launch(
            &gpu.stream,
            &mut [
                TensorRef::<F16>::from_cuda_strided(&src.slice, &shape, &[64, 1], 1).unwrap().into_arg(),
                TensorMut::<F16>::from_cuda(&mut out.slice, &shape).unwrap().into_arg(),
            ],
        )
        .unwrap_err();
    assert_eq!(kind(&e), PreconditionKind::PointerAlignment, "{e}");
    // rows of 36 f16, 72 bytes
    let narrow = [64usize, 36];
    let e = copy
        .launch(
            &gpu.stream,
            &mut [
                TensorRef::<F16>::from_cuda(&src.slice, &narrow).unwrap().into_arg(),
                TensorMut::<F16>::from_cuda(&mut out.slice, &narrow).unwrap().into_arg(),
            ],
        )
        .unwrap_err();
    assert_eq!(kind(&e), PreconditionKind::TensorMap, "{e}");
    assert!(e.to_string().contains("multiples of 16 bytes"), "{e}");
    // a view of 64 columns of a [32, 130] tensor: a row stride of 260 bytes
    let wide = gpu.upload(&vec![1u8; 32 * 130 * 2]);
    let cols = [32usize, 64];
    let e = view
        .launch(
            &gpu.stream,
            &mut [
                TensorRef::<F16>::from_cuda_strided(&wide.slice, &cols, &[130, 1], 0).unwrap().into_arg(),
                TensorMut::<F16>::from_cuda(&mut out.slice, &cols).unwrap().into_arg(),
            ],
        )
        .unwrap_err();
    assert_eq!(kind(&e), PreconditionKind::TensorMap, "{e}");
    assert!(gpu.download(&out).iter().all(|b| *b == 0), "a refused launch wrote");
    println!(
        "rust gate: a misaligned descriptor and strides that are not 16 bytes are refused (pointer_alignment, tensor_map)"
    );
}

/// Kernels with TMA descriptors captured in a CUDA graph (`unsafe launch_raw` and the safe `launch`, on regions): the graph holds the maps the
/// capture encoded (of the regions' addresses), by value, and every replay computes Python's bytes.
#[test]
fn graph_capture_of_kernels_with_tma_descriptors() {
    let cases = cases();
    if !has_tma(&cases) {
        eprintln!("no TMA descriptor in this gate");
        return;
    }
    capture_f16_kernels(&cases, &["tma_matmul", "shift_rows", "tile_copy_view", "gluon_tile_copy"]);
    println!(
        "rust gate: four kernels with TMA descriptors captured in CUDA graphs (launch_raw and launch, regions) ran 3 times each and matched Python's replay"
    );
}

/// The last case of each of `stems` (kernels of f16 tensors, plain or views) captured in a CUDA graph with `unsafe launch_raw` and with the safe
/// `launch`, on regions, replayed by `capture_and_run`, which compares every replay with Python's bytes.
fn capture_f16_kernels(cases: &Value, stems: &[&str]) {
    let (gpu, manifest) = (Gpu::new(), manifest());
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let stream = gpu.stream.cu_stream();
    for &stem in stems {
        let case = cases_where(cases, |c| c["stem"] == stem).into_iter().last().expect("a case");
        let kernel = manifest.kernel(&gpu.ctx, stem, &[], arch).unwrap();
        let mut tensors = tensors_of(&gpu, &case);
        let last = tensors.len() - 1;
        let expect = read(&gate_dir().join(case["tensors"][last]["expect"].as_str().unwrap()));
        type Spec = (Vec<usize>, Option<(Vec<usize>, usize)>, bool);
        let specs: Vec<Spec> = tensors_json(&case)
            .iter()
            .map(|t| {
                let view = t.get("strides").map(|s| (usizes(s), t["offset"].as_u64().unwrap() as usize));
                (usizes(&t["shape"]), view, t["role"] == "out")
            })
            .collect();
        gpu.stream.synchronize().unwrap();
        // SAFETY: the buffers outlive the graph's launches (until the end of this iteration), and nothing else uses them meanwhile.
        let regions: Vec<DevicePtr<'static>> =
            unsafe { tensors.iter().map(|(_, b)| gpu.unbound_region(b, b.nbytes())).collect() };
        for raw in [true, false] {
            let launch = || {
                let mut args: Vec<TensorArg<'_>> = Vec::new();
                for (region, (shape, view, out)) in regions.iter().zip(&specs) {
                    let access = if *out { Access::Out } else { Access::In };
                    args.push(match view {
                        Some((strides, offset)) => {
                            TensorArg::new_strided(*region, shape, strides, *offset, DType::F16, access)?
                        }
                        None => TensorArg::new(*region, shape, DType::F16, access)?,
                    });
                }
                if raw {
                    // SAFETY: `stream` is the handle of a stream of the kernel's context; the buffers outlive the graph.
                    unsafe { kernel.launch_raw(stream, &args) }
                } else {
                    kernel.launch(&gpu.stream, &mut args)
                }
            };
            capture_and_run(&gpu, &launch, &mut tensors[last].1.slice, &expect);
        }
    }
}

/// The warp-specialised kernels of the gate (`python/tests/ws_kernels.py`; docs/en/manifest-schema-3.md section 4.2), which a fresh export on sm_90 or
/// newer has: each entry keeps the declared `num_warps` (its default partition's) and records the warps of all its partitions (`total_num_warps`),
/// whose block every launch takes; the Gluon matmuls (tcgen05) are on sm_100 and sm_103 only, and Triton warp-specialises a loop from sm_100 on.
fn warp_specialised_stems(manifest: &tilefish::Manifest, arch: &str) -> Vec<(&'static str, u32, Option<u32>)> {
    let sm: u32 = arch.strip_prefix("sm_").and_then(|n| n.parse().ok()).unwrap_or(0);
    let mut out = vec![("ws_scale", 4, Some(8)), ("tl_ws_matmul", 4, if sm >= 100 { Some(8) } else { None })];
    if manifest.entry("ws_matmul", arch).is_some() {
        out.extend([("ws_matmul", 4, Some(8)), ("ws_matmul_wide", 8, Some(12))]);
    }
    out
}

/// Warp-specialised kernels: the entry has the declared warps and those of all the partitions, its block is theirs, the plan of a launch takes that
/// block, the kernel loads (the driver checks the parameter sizes), and the gate runs at least two cases of each (compared with Python's replay).
#[test]
fn the_gate_has_warp_specialised_kernels() {
    let cases = cases();
    if !has_tma(&cases) {
        eprintln!("the gate runs a committed fixture, or a device before sm_90: no warp-specialised kernel");
        return;
    }
    let (gpu, manifest) = (Gpu::new(), manifest());
    let arch = Arch::of_context(&gpu.ctx).unwrap();
    let stems = warp_specialised_stems(&manifest, &arch.to_string());
    for &(stem, declared, total) in &stems {
        let entry = manifest.entry(stem, &arch.to_string()).unwrap_or_else(|| panic!("the gate's manifest has {stem}"));
        let warps = total.unwrap_or(declared);
        assert_eq!(
            (entry.num_warps, entry.total_num_warps, entry.block),
            (Some(declared), total, [32 * warps, 1, 1]),
            "{stem}"
        );
        assert_eq!(manifest.plan(stem, &[], arch).unwrap().block(), [32 * warps, 1, 1], "{stem}");
        let _ = manifest.kernel(&gpu.ctx, stem, &[], arch).unwrap_or_else(|e| panic!("{stem} loads: {e}"));
        let n = cases_where(&cases, |c| c["stem"] == stem).len();
        assert!(n >= 2, "the gate has {n} cases of {stem}");
    }
    println!(
        "rust gate: {} warp-specialised kernels load with the block of all their partitions ({})",
        stems.len(),
        stems
            .iter()
            .map(|(s, d, t)| format!("{s}: {d} declared, {} in all", t.unwrap_or(*d)))
            .collect::<Vec<_>>()
            .join(", ")
    );
}

/// Warp-specialised kernels captured in a CUDA graph (`unsafe launch_raw` and the safe `launch`, on regions): the graph's kernel nodes have the block
/// of all the partitions, and every replay computes Python's bytes.
#[test]
fn graph_capture_of_warp_specialised_kernels() {
    let cases = cases();
    if !has_tma(&cases) {
        eprintln!("no warp-specialised kernel in this gate");
        return;
    }
    let arch = cases["arch"].as_str().expect("the gate's architecture");
    let stems: Vec<&str> = warp_specialised_stems(&manifest(), arch).into_iter().map(|(s, ..)| s).collect();
    capture_f16_kernels(&cases, &stems);
    println!(
        "rust gate: {} warp-specialised kernels captured in CUDA graphs (launch_raw and launch, regions) ran 3 times each and matched Python's replay",
        stems.len()
    );
}
