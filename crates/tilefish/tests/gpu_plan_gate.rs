//! The Rust half of the gate of launch plans, on a real GPU: the plans `python/tests/rust_gate.py prepare` exported and ran through Python's
//! plan replay, loaded with their pins, instantiated once, launched and captured in CUDA graphs here, byte for byte against Python.
//!
//! Built only with `--features gpu-gate`, and needs `TILEFISH_GATE_DIR` (at run time): the directory `rust_gate.py prepare` filled, with
//! `plans.json` and `plans/` (the exported plan directories, the inputs and the bytes Python's replay left in every output and in-place tensor).
//!
//! ```text
//! python rust_gate.py prepare $WORK
//! TILEFISH_GATE_DIR=$WORK cargo test -p tilefish --features gpu-gate --test gpu_plan_gate -- --test-threads=1 --nocapture
//! python rust_gate.py compare $WORK
//! ```
//!
//! The tests: every case of every plan launched (`PlanRun::launch`) and captured and replayed (`CapturedPlan::replay`), each equal to Python's
//! bytes (and written to `rust_plans/` and `rust_plans_graph/` for `compare`); one graph per bucket replayed with the inputs and the device
//! scalars of every case of its bucket written between replays, a launch with other values in between; two launches of one run on two streams
//! back to back; the refusals (a tampered plan, a wrong pin, a plan of another manifest, a missing or extra external, a wrong shape, dtype or
//! bucket, ...), each of which launches nothing; the memory this process allocates (from the device's memory pool and its graph memory) over
//! 100 launches and 100 replays after instantiation, which is none; and the host time of a launch and of a replay (reported).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr as _, sys};
use serde_json::Value;
use tilefish::{
    Access, Bf16, BufferRole, DType, DevScalar, DevicePtr, E4m3, E5m2, Element, Error, F16, F32, I32, I64, LaunchPlan,
    Pin, PlanSet, PreconditionKind, Tap, TensorArg, TensorMut, TensorRef, U8, plan_digest,
};

fn gate_dir() -> PathBuf {
    PathBuf::from(std::env::var("TILEFISH_GATE_DIR").expect("TILEFISH_GATE_DIR"))
}

fn plans() -> Vec<Value> {
    let text = std::fs::read_to_string(gate_dir().join("plans.json")).expect("plans.json (run rust_gate.py prepare)");
    let doc: Value = serde_json::from_str(&text).expect("plans.json is JSON");
    doc["plans"].as_array().unwrap().clone()
}

fn plan_named(name: &str) -> Value {
    plans().into_iter().find(|p| p["name"] == name).unwrap_or_else(|| panic!("a plan '{name}'"))
}

fn read(path: &str) -> Vec<u8> {
    std::fs::read(gate_dir().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn load(plan: &Value) -> LaunchPlan {
    LaunchPlan::load(gate_dir().join(plan["dir"].as_str().unwrap()), Pin::Digest(plan["digest"].as_str().unwrap()))
        .expect("the plan loads with its pin")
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
}

/// One external of a case on the device.
struct Ext {
    name: String,
    role: String,
    dtype: DType,
    shape: Vec<usize>,
    slice: CudaSlice<u8>,
    input: Option<Vec<u8>>,
    expect: Option<Vec<u8>>,
}

fn dtype_of(name: &str) -> DType {
    DType::from_name(name).unwrap_or_else(|| panic!("a dtype {name}"))
}

fn upload(stream: &Arc<CudaStream>, case: &Value) -> Vec<Ext> {
    case["externals"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| {
            let dtype = dtype_of(t["dtype"].as_str().unwrap());
            let shape: Vec<usize> =
                t["shape"].as_array().unwrap().iter().map(|d| d.as_u64().unwrap() as usize).collect();
            let bytes = shape.iter().product::<usize>() * dtype.size();
            let input = t.get("input").map(|p| read(p.as_str().unwrap()));
            let slice = match &input {
                Some(data) => stream.clone_htod(data).unwrap(),
                None => stream.alloc_zeros::<u8>(bytes).unwrap(),
            };
            Ext {
                name: t["name"].as_str().unwrap().to_owned(),
                role: t["role"].as_str().unwrap().to_owned(),
                dtype,
                shape,
                slice,
                input,
                expect: t.get("expect").map(|p| read(p.as_str().unwrap())),
            }
        })
        .collect()
}

fn typed<'a>(slice: &'a mut CudaSlice<u8>, shape: &'a [usize], dtype: DType, write: bool) -> TensorArg<'a> {
    fn make<'a, T: Element>(slice: &'a mut CudaSlice<u8>, shape: &'a [usize], write: bool) -> TensorArg<'a> {
        if write {
            TensorMut::<T>::from_cuda(slice, shape).unwrap().into_arg()
        } else {
            TensorRef::<T>::from_cuda(&*slice, shape).unwrap().into_arg()
        }
    }
    match dtype {
        DType::Bf16 => make::<Bf16>(slice, shape, write),
        DType::F16 => make::<F16>(slice, shape, write),
        DType::F32 => make::<F32>(slice, shape, write),
        DType::I32 => make::<I32>(slice, shape, write),
        DType::I64 => make::<I64>(slice, shape, write),
        DType::U8 => make::<U8>(slice, shape, write),
        DType::E4m3 => make::<E4m3>(slice, shape, write),
        DType::E5m2 => make::<E5m2>(slice, shape, write),
    }
}

/// The externals of a case: a `TensorRef` for what the plan reads (a `TensorMut` for an input too when `inputs_mut`, so that a graph lets it be
/// rewritten), a `TensorMut` for what it writes.
fn args(exts: &mut [Ext], inputs_mut: bool) -> Vec<(&str, TensorArg<'_>)> {
    exts.iter_mut()
        .map(|e| {
            let write = matches!(e.role.as_str(), "output" | "inout") || (inputs_mut && e.role == "input");
            (e.name.as_str(), typed(&mut e.slice, &e.shape, e.dtype, write))
        })
        .collect()
}

fn devscalars(case: &Value) -> Vec<(String, DevScalar)> {
    case["devscalars"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(n, v)| (n.clone(), DevScalar::Int(v.as_i64().unwrap())))
        .collect()
}

fn named(values: &[(String, DevScalar)]) -> Vec<(&str, DevScalar)> {
    values.iter().map(|(n, v)| (n.as_str(), *v)).collect()
}

/// Put an in-place tensor back to its input and clear the outputs.
fn reset(stream: &Arc<CudaStream>, exts: &mut [Ext]) {
    for e in exts.iter_mut() {
        match e.role.as_str() {
            "inout" => stream.memcpy_htod(e.input.as_ref().unwrap(), &mut e.slice).unwrap(),
            "output" => stream.memset_zeros(&mut e.slice).unwrap(),
            _ => {}
        }
    }
}

fn write_out(subdir: &str, case: &str, name: &str, bytes: &[u8]) {
    let dir = gate_dir().join(subdir).join(case);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(format!("{name}.bin")), bytes).unwrap();
}

fn differing(got: &[u8], expect: &[u8]) -> usize {
    got.iter().zip(expect).filter(|(a, b)| a != b).count() + got.len().abs_diff(expect.len())
}

/// Every case of every plan: the launch, then a graph captured with the same tensors and replayed (twice), against Python's bytes.
#[test]
fn every_case_launched_and_replayed_is_pythons_bytes() {
    let gpu = Gpu::new();
    let (mut cases, mut tensors) = (0, 0);
    for plan in plans() {
        let lp = load(&plan);
        assert_eq!(lp.digest(), plan["digest"].as_str().unwrap());
        assert_eq!(lp.arena_bytes(), plan["arena_bytes"].as_u64().unwrap());
        let run = lp.instantiate_all(&gpu.stream).expect("the plan instantiates");
        for case in plan["cases"].as_array().unwrap() {
            let id = case["id"].as_str().unwrap();
            let values = devscalars(case);
            let mut exts = upload(&gpu.stream, case);
            run.launch(&gpu.stream, &mut args(&mut exts, false), &named(&values))
                .unwrap_or_else(|e| panic!("{id}: {e}"));
            gpu.stream.synchronize().unwrap();
            for e in exts.iter().filter(|e| e.expect.is_some()) {
                let got = gpu.stream.clone_dtoh(&e.slice).unwrap();
                write_out("rust_plans", id, &e.name, &got);
                let expect = e.expect.as_ref().unwrap();
                assert!(
                    got == *expect,
                    "{id}: launch: '{}' differs from Python's replay in {} bytes",
                    e.name,
                    differing(&got, expect)
                );
                tensors += 1;
            }
            // the same case in a CUDA graph: the in-place tensors back to their inputs, the outputs cleared
            reset(&gpu.stream, &mut exts);
            gpu.stream.synchronize().unwrap();
            let expects: Vec<(String, Vec<u8>, String)> =
                exts.iter().filter_map(|e| e.expect.clone().map(|x| (e.name.clone(), x, e.role.clone()))).collect();
            let inputs: Vec<(String, Vec<u8>)> =
                exts.iter().filter(|e| e.role == "inout").map(|e| (e.name.clone(), e.input.clone().unwrap())).collect();
            let mut graph = run
                .capture(&gpu.stream, args(&mut exts, false), &named(&values))
                .unwrap_or_else(|e| panic!("{id}: {e}"));
            gpu.stream.synchronize().unwrap();
            for (name, _, role) in &expects {
                if role == "output" {
                    let now = gpu.stream.clone_dtoh(&graph.external(name).unwrap()).unwrap();
                    assert!(now.iter().all(|b| *b == 0), "{id}: a capture runs nothing, but '{name}' was written");
                }
            }
            for round in 0..2 {
                if round == 1 {
                    // a graph holds addresses: the in-place tensors are written back through the graph, the outputs cleared
                    for (name, input) in &inputs {
                        gpu.stream.memcpy_htod(input, &mut graph.external_mut(name).unwrap()).unwrap();
                    }
                    for (name, _, role) in &expects {
                        if role == "output" {
                            gpu.stream.memset_zeros(&mut graph.external_mut(name).unwrap()).unwrap();
                        }
                    }
                }
                graph.replay(&gpu.stream).unwrap_or_else(|e| panic!("{id}: {e}"));
                gpu.stream.synchronize().unwrap();
                for (name, expect, _) in &expects {
                    let got = gpu.stream.clone_dtoh(&graph.external(name).unwrap()).unwrap();
                    if round == 0 {
                        write_out("rust_plans_graph", id, name, &got);
                    }
                    assert!(
                        got == *expect,
                        "{id}: replay {round}: '{name}' differs from Python's replay in {} bytes",
                        differing(&got, expect)
                    );
                }
            }
            drop(graph);
            cases += 1;
        }
    }
    println!(
        "rust plan gate: {cases} cases of plan replay: PlanRun::launch and two CapturedPlan::replay each byte-identical to Python ({tensors} tensors)"
    );
}

/// Debug taps (`PlanRun::launch_tapped`) of the block with reuse: every intermediate after the last step that writes it (later steps reuse its
/// bytes) and `t2` after step 3, against what Python's `taps=` copied out of its replay of the same case; the outputs are still Python's.
#[test]
fn taps_are_pythons_bytes() {
    let gpu = Gpu::new();
    let plan = plan_named("block-reuse");
    let run = load(&plan).instantiate_all(&gpu.stream).unwrap();
    let mut tapped = 0;
    for case in plan["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let specs = case["taps"].as_array().expect("the case records taps");
        let values = devscalars(case);
        let mut exts = upload(&gpu.stream, case);
        let mut slices: Vec<(CudaSlice<u8>, Vec<usize>, DType)> = specs
            .iter()
            .map(|t| {
                let dtype = dtype_of(t["dtype"].as_str().unwrap());
                let shape: Vec<usize> =
                    t["shape"].as_array().unwrap().iter().map(|d| d.as_u64().unwrap() as usize).collect();
                (gpu.stream.alloc_zeros::<u8>(shape.iter().product::<usize>() * dtype.size()).unwrap(), shape, dtype)
            })
            .collect();
        {
            let mut taps: Vec<Tap<'_>> = specs
                .iter()
                .zip(slices.iter_mut())
                .map(|(t, (slice, shape, dtype))| Tap {
                    buffer: t["buffer"].as_str().unwrap(),
                    after: t["after"].as_u64().map(|a| a as usize),
                    into: typed(slice, shape, *dtype, true),
                })
                .collect();
            run.launch_tapped(&gpu.stream, &mut args(&mut exts, false), &named(&values), &mut taps)
                .unwrap_or_else(|e| panic!("{id}: {e}"));
        }
        gpu.stream.synchronize().unwrap();
        for (t, (slice, _, _)) in specs.iter().zip(&slices) {
            let got = gpu.stream.clone_dtoh(slice).unwrap();
            let expect = read(t["expect"].as_str().unwrap());
            assert!(
                got == expect,
                "{id}: tap {} after {}: {} bytes differ",
                t["buffer"],
                t["after"],
                differing(&got, &expect)
            );
            tapped += 1;
        }
        for e in exts.iter().filter(|e| e.expect.is_some()) {
            assert!(
                gpu.stream.clone_dtoh(&e.slice).unwrap() == *e.expect.as_ref().unwrap(),
                "{id}: '{}' with taps",
                e.name
            );
        }
    }
    // a tap is checked before anything runs: a buffer that is not one, the workspace, a step past the last, a tensor of another shape
    let case = &plan["cases"].as_array().unwrap()[0];
    let values = devscalars(case);
    let mut exts = upload(&gpu.stream, case);
    let mut wrong = gpu.stream.alloc_zeros::<u8>(4).unwrap();
    let one = [1usize];
    for (buffer, after, message) in [
        ("nope", None, "not a buffer"),
        ("workspace", None, "not a buffer"),
        ("t1", Some(99), "but the bucket has"),
        ("t1", None, "shape"),
    ] {
        let mut taps = [Tap { buffer, after, into: typed(&mut wrong, &one, DType::Bf16, true) }];
        let e = run.launch_tapped(&gpu.stream, &mut args(&mut exts, false), &named(&values), &mut taps).unwrap_err();
        assert!(e.to_string().contains(message), "{buffer}: {e}");
    }
    println!("rust plan gate: {tapped} taps byte-identical to Python's");
}

/// Taps of a captured plan (`PlanRun::capture_tapped`): the block with reuse captured with every tap of its first case, replayed twice (the tap
/// tensors cleared between), each replay copying Python's bytes into the taps again; `CapturedPlan::tap` is the memory of one; a tap that is
/// not a buffer is refused before the capture.
#[test]
fn a_captured_plan_copies_its_taps_at_every_replay() {
    let gpu = Gpu::new();
    let plan = plan_named("block-reuse");
    let run = load(&plan).instantiate_all(&gpu.stream).unwrap();
    let mut replayed = 0;
    for case in plan["cases"].as_array().unwrap().iter().take(2) {
        let id = case["id"].as_str().unwrap();
        let specs = case["taps"].as_array().expect("the case records taps");
        let values = devscalars(case);
        let mut exts = upload(&gpu.stream, case);
        let mut slices: Vec<(CudaSlice<u8>, Vec<usize>, DType)> = specs
            .iter()
            .map(|t| {
                let dtype = dtype_of(t["dtype"].as_str().unwrap());
                let shape: Vec<usize> =
                    t["shape"].as_array().unwrap().iter().map(|d| d.as_u64().unwrap() as usize).collect();
                (gpu.stream.alloc_zeros::<u8>(shape.iter().product::<usize>() * dtype.size()).unwrap(), shape, dtype)
            })
            .collect();
        let taps: Vec<Tap<'_>> = specs
            .iter()
            .zip(slices.iter_mut())
            .map(|(t, (slice, shape, dtype))| Tap {
                buffer: t["buffer"].as_str().unwrap(),
                after: t["after"].as_u64().map(|a| a as usize),
                into: typed(slice, shape, *dtype, true),
            })
            .collect();
        let mut graph = run
            .capture_tapped(&gpu.stream, args(&mut exts, false), &named(&values), taps)
            .unwrap_or_else(|e| panic!("{id}: {e}"));
        for round in 0..2 {
            graph.replay(&gpu.stream).unwrap();
            gpu.stream.synchronize().unwrap();
            for t in specs.iter().filter(|t| t["after"].is_null()) {
                let name = t["buffer"].as_str().unwrap();
                let got = gpu.stream.clone_dtoh(&graph.tap(name).unwrap()).unwrap();
                let expect = read(t["expect"].as_str().unwrap());
                assert!(got == expect, "{id}: replay {round}: tap {name}: {} bytes differ", differing(&got, &expect));
                replayed += 1;
            }
        }
        assert!(graph.tap("nope").is_err());
        drop(graph);
        // the taps' own slices hold the last replay's copies (those after a given step too)
        for (t, (slice, _, _)) in specs.iter().zip(&slices) {
            assert!(
                gpu.stream.clone_dtoh(slice).unwrap() == read(t["expect"].as_str().unwrap()),
                "{id}: tap {}",
                t["buffer"]
            );
        }
    }
    let case = &plan["cases"].as_array().unwrap()[0];
    let mut exts = upload(&gpu.stream, case);
    let mut wrong = gpu.stream.alloc_zeros::<u8>(4).unwrap();
    let one = [1usize];
    let taps = vec![Tap { buffer: "nope", after: None, into: typed(&mut wrong, &one, DType::Bf16, true) }];
    let e = run.capture_tapped(&gpu.stream, args(&mut exts, false), &named(&devscalars(case)), taps).unwrap_err();
    assert!(e.to_string().contains("not a buffer"), "{e}");
    println!(
        "rust plan gate: {replayed} taps of captured plans, copied again at every replay, byte-identical to Python's"
    );
}

/// `PlanRun::launch_step`: the steps of `residual_chain` launched one by one on the caller's tensors (the intermediate too), each with the binary
/// and the binding of the pinned plan, give Python's outputs of the whole plan byte for byte; a step given a buffer it does not bind, or not given
/// one it binds, is refused.
#[test]
fn the_steps_launched_one_by_one_give_the_bytes_of_the_plan() {
    let gpu = Gpu::new();
    let plan = plan_named("residual_chain");
    let lp = load(&plan);
    let run = lp.instantiate_all(&gpu.stream).unwrap();
    for case in plan["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let bucket: Vec<(String, u64)> =
            case["bucket"].as_object().unwrap().iter().map(|(n, v)| (n.clone(), v.as_u64().unwrap())).collect();
        let values: Vec<(&str, u64)> = bucket.iter().map(|(n, v)| (n.as_str(), *v)).collect();
        let at = lp.bucket(&values).unwrap();
        let mut exts = upload(&gpu.stream, case);
        // the intermediates: buffers of the arena, given here as tensors of their own
        for (i, b) in lp.buffers().iter().enumerate().filter(|(_, b)| b.role == BufferRole::Intermediate) {
            let shape = at.shape_of(i).unwrap().to_vec();
            let slice = gpu.stream.alloc_zeros::<u8>(shape.iter().product::<usize>() * b.dtype.size()).unwrap();
            exts.push(Ext {
                name: b.name.clone(),
                role: "intermediate".to_owned(),
                dtype: b.dtype,
                shape,
                slice,
                input: None,
                expect: None,
            });
        }
        for (si, step) in at.steps.iter().enumerate() {
            let bound: Vec<&str> = step.args.iter().map(|a| a.binding.as_str()).collect();
            let mut given: Vec<(&str, TensorArg<'_>)> = exts
                .iter_mut()
                .filter(|e| bound.contains(&e.name.as_str()))
                .map(|e| (e.name.as_str(), typed(&mut e.slice, &e.shape, e.dtype, true)))
                .collect();
            run.launch_step(&gpu.stream, &values, si, &mut given).unwrap_or_else(|e| panic!("{id} step {si}: {e}"));
        }
        gpu.stream.synchronize().unwrap();
        for e in exts.iter().filter(|e| e.expect.is_some()) {
            let got = gpu.stream.clone_dtoh(&e.slice).unwrap();
            assert!(got == *e.expect.as_ref().unwrap(), "{id}: '{}' launched step by step is not the plan's", e.name);
        }
    }
    let case = &plan["cases"].as_array().unwrap()[0];
    let values: Vec<(String, u64)> =
        case["bucket"].as_object().unwrap().iter().map(|(n, v)| (n.clone(), v.as_u64().unwrap())).collect();
    let values: Vec<(&str, u64)> = values.iter().map(|(n, v)| (n.as_str(), *v)).collect();
    let mut exts = upload(&gpu.stream, case);
    let mut given = args(&mut exts, true); // x, y and residual: step 0 binds x and residual only
    let e = run.launch_step(&gpu.stream, &values, 0, &mut given).unwrap_err();
    assert!(e.to_string().contains("does not bind the buffer 'y'"), "{e}");
    given.retain(|(n, _)| *n == "x");
    let e = run.launch_step(&gpu.stream, &values, 0, &mut given).unwrap_err();
    assert!(e.to_string().contains("which is not given"), "{e}");
}

/// A plan over `[4, Lb, Lb]` buffers (`python/tests/gpu_kernels_p7.py`, `attention_mask`): the stride of their first axis is `Lb*Lb`, a product of
/// two sizes, which the plan writes per bucket as numbers. Rust reads the transpose handed to `tilefish.contiguous` (strides `(Lb*Lb, 1, Lb)`) and the
/// head copied out (the offset `Lb*Lb`) from the document, and `every_case_launched_and_replayed_is_pythons_bytes` holds the bytes to Python's.
#[test]
fn a_plan_has_views_whose_strides_and_offsets_are_products_of_sizes() {
    let lp = load(&plan_named("product_strides"));
    for lb in [8usize, 24] {
        let bucket = lp.bucket(&[("Lb", lb as u64)]).expect("the bucket");
        let transpose = bucket.steps.iter().find(|s| s.entry.starts_with("contiguous_r3_f32")).expect("the transpose");
        let view = transpose.args[0].view.as_ref().expect("a view");
        assert_eq!((&view.shape[..], &view.strides[..], view.offset), (&[4, lb, lb][..], &[lb * lb, 1, lb][..], 0));
        let copy = bucket.steps.iter().find(|s| s.entry.is_empty()).expect("the copy of the head");
        let head = copy.args[0].view.as_ref().expect("a view");
        assert_eq!((&head.shape[..], &head.strides[..], head.offset), (&[lb, lb][..], &[lb, 1][..], lb * lb));
    }
    println!(
        "rust plan gate: the views of a plan whose strides and offsets are products of sizes, as Python wrote them"
    );
}

/// The plans of the launch shapes (`python/tests/launch_kernels.py`, a fresh export on sm_90 or newer): the two steps of `scratch_plan` have the
/// workspace as their global scratch (sized for the largest bucket: 16 programs of 256 bytes), each bucket of `bucket_plan` names the binary of its
/// configuration, and `persistent_plan` loaded over a manifest on a partition of 8 SMs (`Manifest::with_sm_partition`) gives Python's bytes too
/// (`every_case_launched_and_replayed_is_pythons_bytes` runs every plan on the whole device, launched and captured).
#[test]
fn the_plans_of_launch_shapes_have_their_scratch_and_run_on_a_partition() {
    let all = plans();
    if !all.iter().any(|p| p["name"] == "scratch_plan") {
        eprintln!("no launch shape in this gate (a committed fixture, or a device before sm_90)");
        return;
    }
    let lp = load(&plan_named("scratch_plan"));
    let ws = lp.buffers().iter().position(|b| b.name == "workspace").expect("a workspace");
    assert_eq!(lp.buffers()[ws].bytes, 256 * 16);
    for mb in [64u64, 1000] {
        let bucket = lp.bucket(&[("Mb", mb)]).expect("the bucket");
        assert!(bucket.steps.iter().all(|s| s.workspace.as_deref() == Some("workspace")), "Mb={mb}");
    }
    let lp = load(&plan_named("bucket_plan"));
    for tb in [64u64, 4096] {
        assert_eq!(lp.bucket(&[("TB", tb)]).unwrap().steps[0].entry, format!("rows_by_bucket.TB{tb}"));
    }
    let gpu = Gpu::new();
    let plan = plan_named("persistent_plan");
    let pin = Pin::Digest(plan["digest"].as_str().unwrap());
    let base = LaunchPlan::load(gate_dir().join(plan["dir"].as_str().unwrap()), pin).unwrap();
    let on = base.manifest().with_sm_partition(Some(8));
    let lp = LaunchPlan::load_with_manifest(gate_dir().join(plan["dir"].as_str().unwrap()), &on, pin).unwrap();
    let run = lp.instantiate_all(&gpu.stream).unwrap();
    for case in plan["cases"].as_array().unwrap() {
        let mut exts = upload(&gpu.stream, case);
        run.launch(&gpu.stream, &mut args(&mut exts, false), &[]).unwrap();
        gpu.stream.synchronize().unwrap();
        for e in exts.iter().filter(|e| e.expect.is_some()) {
            assert_eq!(gpu.stream.clone_dtoh(&e.slice).unwrap(), *e.expect.as_ref().unwrap(), "{}", case["id"]);
        }
    }
    println!(
        "rust plan gate: the scratch of a plan is its workspace, each bucket its configuration, and a persistent plan runs on a partition"
    );
}

/// The outputs of a plan whose graph names them (`residual_chain`: `y` and `residual`) are given by those names or by `out0`, `out1` (the names
/// of before), with the same bytes; both names of one output are refused as one external given twice.
#[test]
fn a_named_output_is_given_by_its_name_or_by_out_i() {
    let gpu = Gpu::new();
    let plan = plan_named("residual_chain");
    let lp = load(&plan);
    assert_eq!(lp.outputs(), ["y", "residual"]);
    let run = lp.instantiate_all(&gpu.stream).unwrap();
    let case = &plan["cases"].as_array().unwrap()[0];
    for legacy in [false, true] {
        let mut exts = upload(&gpu.stream, case);
        let mut given = args(&mut exts, false);
        if legacy {
            for (name, _) in given.iter_mut() {
                *name = match *name {
                    "y" => "out0",
                    "residual" => "out1",
                    other => other,
                };
            }
        }
        run.launch(&gpu.stream, &mut given, &[]).unwrap_or_else(|e| panic!("legacy {legacy}: {e}"));
        drop(given);
        gpu.stream.synchronize().unwrap();
        for e in exts.iter().filter(|e| e.expect.is_some()) {
            let got = gpu.stream.clone_dtoh(&e.slice).unwrap();
            assert!(got == *e.expect.as_ref().unwrap(), "legacy {legacy}: '{}' is not Python's", e.name);
        }
    }
    let mut exts = upload(&gpu.stream, case);
    let extra = gpu.stream.alloc_zeros::<u8>(exts[1].slice.len()).unwrap();
    let mut extra = Ext {
        name: "out0".to_owned(),
        role: "output".to_owned(),
        dtype: exts[1].dtype,
        shape: exts[1].shape.clone(),
        slice: extra,
        input: None,
        expect: None,
    };
    let mut given = args(&mut exts, false);
    given.push(("out0", typed(&mut extra.slice, &extra.shape, extra.dtype, true)));
    let e = run.launch(&gpu.stream, &mut given, &[]).unwrap_err();
    assert!(e.to_string().contains("given twice"), "{e}");
}

/// One graph per bucket, replayed with the inputs and the device scalar of every case of its bucket written between replays (the graph holds
/// addresses; the contents and the slots change); a launch of the same run with other values in between changes nothing the graph reads.
#[test]
fn a_captured_plan_replays_new_inputs_and_new_device_scalars() {
    let gpu = Gpu::new();
    let mut replays = 0;
    for plan in plans() {
        let lp = load(&plan);
        let run = lp.instantiate_all(&gpu.stream).unwrap();
        let all = plan["cases"].as_array().unwrap();
        let mut buckets: Vec<&Value> = Vec::new();
        for c in all {
            if !buckets.contains(&&c["bucket"]) {
                buckets.push(&c["bucket"]);
            }
        }
        for bucket in buckets {
            let group: Vec<&Value> = all.iter().filter(|c| c["bucket"] == *bucket).collect();
            if group.len() < 2 {
                continue;
            }
            let first = group[0];
            let mut exts = upload(&gpu.stream, first);
            let mut other = upload(&gpu.stream, group[1]); // for the launch in between
            let names: Vec<(String, String)> = exts.iter().map(|e| (e.name.clone(), e.role.clone())).collect();
            let mut graph = run.capture(&gpu.stream, args(&mut exts, true), &named(&devscalars(first))).unwrap();
            // replay the cases in the order last, ..., first, and the last again after a launch of the second with its own device scalars
            let mut order: Vec<&Value> = group.iter().rev().copied().collect();
            order.push(group[group.len() - 1]);
            for (k, case) in order.iter().enumerate() {
                let id = case["id"].as_str().unwrap();
                let inputs = upload_inputs(case);
                for (name, role) in &names {
                    match role.as_str() {
                        "input" | "inout" => {
                            gpu.stream.memcpy_htod(&inputs[name], &mut graph.external_mut(name).unwrap()).unwrap()
                        }
                        "output" => gpu.stream.memset_zeros(&mut graph.external_mut(name).unwrap()).unwrap(),
                        _ => {}
                    }
                }
                for (name, value) in devscalars(case) {
                    graph.set_devscalar(&name, value).unwrap();
                }
                if k == order.len() - 1 {
                    // a launch of the run with other tensors and other device scalars: it writes the slots, and the graph writes its own back
                    run.launch(&gpu.stream, &mut args(&mut other, false), &named(&devscalars(group[1]))).unwrap();
                }
                graph.replay(&gpu.stream).unwrap_or_else(|e| panic!("{id}: {e}"));
                gpu.stream.synchronize().unwrap();
                for t in case["externals"].as_array().unwrap().iter().filter(|t| t.get("expect").is_some()) {
                    let name = t["name"].as_str().unwrap();
                    let expect = read(t["expect"].as_str().unwrap());
                    let got = gpu.stream.clone_dtoh(&graph.external(name).unwrap()).unwrap();
                    assert!(got == expect, "{id}: replay {k}: '{name}' differs in {} bytes", differing(&got, &expect));
                }
                replays += 1;
            }
            drop(graph);
            // and the launch in between computed its own case
            gpu.stream.synchronize().unwrap();
            for e in other.iter().filter(|e| e.expect.is_some()) {
                assert!(
                    gpu.stream.clone_dtoh(&e.slice).unwrap() == *e.expect.as_ref().unwrap(),
                    "the launch in between"
                );
            }
        }
    }
    assert!(replays >= 10, "{replays}");
    println!(
        "rust plan gate: {replays} replays of graphs with new inputs and device scalars written between them matched Python's replay"
    );
}

/// The plan of a static graph that declares its roles (`weighted`: `x` an input, `w` and `b` weights): the weights bound once
/// (`PlanRun::bind_weights`), then every case launched with its input and output only, and captured through the bound run and replayed with each
/// case's input written into the captured tensor, each Python's bytes; a weight given again, a plan without declared roles, a weight missing and a
/// weight given as a written tensor are refused, and launch nothing.
#[test]
fn weights_bound_once_give_pythons_bytes() {
    let gpu = Gpu::new();
    let plan = plan_named("weighted");
    let lp = load(&plan);
    assert!(lp.roles_declared());
    assert_eq!(lp.weights().collect::<Vec<_>>(), ["w", "b"]);
    assert_eq!(lp.buffer("x").unwrap().role, BufferRole::Input);
    let run = lp.instantiate_all(&gpu.stream).unwrap();
    let cases = plan["cases"].as_array().unwrap();
    // the weights, uploaded once (every case has the same files)
    let mut weights: Vec<Ext> = upload(&gpu.stream, &cases[0]).into_iter().filter(|e| e.role == "weight").collect();
    assert_eq!(weights.len(), 2);
    let bound = {
        let given: Vec<(&str, TensorArg<'_>)> =
            weights.iter_mut().map(|e| (e.name.as_str(), typed(&mut e.slice, &e.shape, e.dtype, false))).collect();
        run.bind_weights(given).expect("the weights bind")
    };
    assert_eq!(bound.weights().collect::<Vec<_>>(), ["w", "b"]);
    for case in cases {
        let id = case["id"].as_str().unwrap();
        let mut exts: Vec<Ext> = upload(&gpu.stream, case).into_iter().filter(|e| e.role != "weight").collect();
        bound.launch(&gpu.stream, &mut args(&mut exts, false), &[]).unwrap_or_else(|e| panic!("{id}: {e}"));
        gpu.stream.synchronize().unwrap();
        for e in exts.iter().filter(|e| e.expect.is_some()) {
            let got = gpu.stream.clone_dtoh(&e.slice).unwrap();
            assert!(
                got == *e.expect.as_ref().unwrap(),
                "{id}: '{}' differs in {} bytes",
                e.name,
                differing(&got, e.expect.as_ref().unwrap())
            );
        }
    }
    // one capture through the bound run, replayed with every case's input written into it
    let mut exts: Vec<Ext> = upload(&gpu.stream, &cases[0]).into_iter().filter(|e| e.role != "weight").collect();
    let mut graph = bound.capture(&gpu.stream, args(&mut exts, true), &[]).unwrap();
    for case in cases.iter().rev() {
        let id = case["id"].as_str().unwrap();
        let inputs = upload_inputs(case);
        gpu.stream.memcpy_htod(&inputs["x"], &mut graph.external_mut("x").unwrap()).unwrap();
        graph.replay(&gpu.stream).unwrap();
        gpu.stream.synchronize().unwrap();
        for t in case["externals"].as_array().unwrap().iter().filter(|t| t.get("expect").is_some()) {
            let name = t["name"].as_str().unwrap();
            let got = gpu.stream.clone_dtoh(&graph.external(name).unwrap()).unwrap();
            assert!(got == read(t["expect"].as_str().unwrap()), "{id}: the replay's '{name}'");
        }
    }
    drop(graph);
    // refusals: nothing is launched
    let mut exts: Vec<Ext> = upload(&gpu.stream, &cases[0]).into_iter().filter(|e| e.role != "weight").collect();
    let mut again = upload(&gpu.stream, &cases[0]);
    let mut given = args(&mut again, false);
    let e = bound.launch(&gpu.stream, &mut given, &[]).unwrap_err();
    assert!(e.to_string().contains("is a weight of the plan, bound once"), "{e}");
    drop(given);
    let e = bound.capture(&gpu.stream, args(&mut again, false), &[]).unwrap_err();
    assert!(e.to_string().contains("is a weight of the plan, bound once"), "{e}");
    let one: Vec<(&str, TensorArg<'_>)> =
        weights.iter_mut().take(1).map(|e| (e.name.as_str(), typed(&mut e.slice, &e.shape, e.dtype, false))).collect();
    let e = run.bind_weights(one).unwrap_err();
    assert!(e.to_string().contains("the weight 'b' of graph 'static_affine' is missing"), "{e}");
    let written: Vec<(&str, TensorArg<'_>)> =
        weights.iter_mut().map(|e| (e.name.as_str(), typed(&mut e.slice, &e.shape, e.dtype, true))).collect();
    let e = run.bind_weights(written).unwrap_err();
    assert!(matches!(e, Error::Precondition { kind: PreconditionKind::Access, .. }), "{e}");
    let x: Vec<(&str, TensorArg<'_>)> = exts
        .iter_mut()
        .filter(|e| e.name == "x")
        .map(|e| (e.name.as_str(), typed(&mut e.slice, &e.shape, e.dtype, false)))
        .collect();
    let e = run.bind_weights(x).unwrap_err();
    assert!(e.to_string().contains("'x' is not a weight"), "{e}");
    let block = load(&plan_named("block")).instantiate_all(&gpu.stream).unwrap();
    assert!(!block.plan().roles_declared());
    let e = block.bind_weights(Vec::new()).unwrap_err();
    assert!(e.to_string().contains("does not declare which parameters are weights"), "{e}");
    gpu.stream.synchronize().unwrap();
    for e in exts.iter().filter(|e| e.role == "output") {
        assert!(
            gpu.stream.clone_dtoh(&e.slice).unwrap().iter().all(|b| *b == 0),
            "a refused launch wrote '{}'",
            e.name
        );
    }
    println!("rust plan gate: {} cases launched and replayed with the weights bound once", cases.len());
}

/// A plan set (`set-tiles1..3`: one stage per key, 2, 3 and 4 steps, one manifest): `PlanSet::load` with the set's pin loads and verifies the
/// manifest once, every plan comes from it with the digest the index lists (sharing that manifest), and every case of every plan, launched, is
/// Python's bytes; a wrong pin of the set is refused.
#[test]
fn a_plan_set_is_loaded_with_one_pin_and_its_plans_give_pythons_bytes() {
    let gpu = Gpu::new();
    let members: Vec<Value> = plans().into_iter().filter(|p| p.get("set").is_some_and(|s| s == "plans/set")).collect();
    assert_eq!(members.len(), 3, "the gate's plan set has three plans");
    let set_dir = gate_dir().join(members[0]["set"].as_str().unwrap());
    let set = PlanSet::load(&set_dir, Pin::Digest(members[0]["set_digest"].as_str().unwrap()))
        .expect("the set loads with its pin");
    assert_eq!(set.names().collect::<Vec<_>>(), ["tiles1", "tiles2", "tiles3"]);
    let stems: Vec<&str> = set.manifest().entries().iter().map(|e| e.stem.as_str()).collect();
    assert_eq!(stems, ["halve", "scale_add"], "one entry per binary for the three plans");
    let mut cases = 0;
    for member in &members {
        let plan = set.plan(member["graph"].as_str().unwrap()).unwrap();
        assert_eq!(plan.digest(), member["digest"].as_str().unwrap());
        let run = plan.instantiate_all(&gpu.stream).unwrap();
        for case in member["cases"].as_array().unwrap() {
            let id = case["id"].as_str().unwrap();
            let mut exts = upload(&gpu.stream, case);
            run.launch(&gpu.stream, &mut args(&mut exts, false), &named(&devscalars(case)))
                .unwrap_or_else(|e| panic!("{id}: {e}"));
            gpu.stream.synchronize().unwrap();
            for e in exts.iter().filter(|e| e.expect.is_some()) {
                let got = gpu.stream.clone_dtoh(&e.slice).unwrap();
                assert!(
                    got == *e.expect.as_ref().unwrap(),
                    "{id}: '{}' differs in {} bytes",
                    e.name,
                    differing(&got, e.expect.as_ref().unwrap())
                );
            }
            cases += 1;
        }
    }
    let e = PlanSet::load(&set_dir, Pin::Digest(&"0".repeat(64))).unwrap_err();
    assert!(matches!(e, Error::PlanPinMismatch { .. }), "{e}");
    println!(
        "rust plan gate: a plan set of {} plans over one manifest of {} entries: {cases} cases launched, Python's bytes",
        members.len(),
        stems.len()
    );
}

// -- an arena shared by the plans of a set: the three stages of the block, one after the other ---------------------------------------------------

const STAGES: [&str; 3] = ["stage_attn", "stage_mix", "stage_ffn"];

/// The plans of the shared arena's set (`plans/shared`: the block of `plan_model` cut into `stage_attn`, `stage_mix` and `stage_ffn`), in that order.
fn shared_members() -> Vec<Value> {
    let members: Vec<Value> = plans().into_iter().filter(|p| p.get("shared").is_some()).collect();
    let graphs: Vec<&str> = members.iter().map(|p| p["graph"].as_str().unwrap()).collect();
    assert_eq!(graphs, STAGES, "the gate's shared arena has the three stages");
    members
}

/// One request through the three stages: every tensor on the device (the inputs and weights from Python's files, the stages' outputs zeros), the
/// case of each stage, and the bytes Python's replay left in each output.
struct Pipeline {
    label: String,
    n: i64,
    bufs: Vec<Ext>,
    /// The case of each stage (its id is what `compare` reads the files of).
    cases: [Value; 3],
}

impl Pipeline {
    fn all(stream: &Arc<CudaStream>, members: &[Value]) -> Vec<Self> {
        let labels: Vec<String> = members[0]["cases"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["id"].as_str().unwrap().trim_start_matches("shared-stage_attn-").to_owned())
            .collect();
        labels.into_iter().map(|label| Self::new(stream, members, label)).collect()
    }

    fn new(stream: &Arc<CudaStream>, members: &[Value], label: String) -> Self {
        let cases: [Value; 3] = std::array::from_fn(|k| {
            let id = format!("shared-{}-{label}", STAGES[k]);
            members[k]["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|c| c["id"] == id)
                .unwrap_or_else(|| panic!("{id}"))
                .clone()
        });
        let mut bufs: Vec<Ext> = Vec::new();
        for case in &cases {
            for e in upload(stream, case) {
                match bufs.iter().find(|b| b.name == e.name) {
                    // an input of two stages (x): one tensor
                    Some(earlier) if earlier.expect.is_none() => assert_eq!(earlier.input, e.input, "'{}'", e.name),
                    // a stage's input that the stage before returned: one tensor, the earlier stage's output (zeros until it runs)
                    Some(_) => {}
                    None => bufs.push(e),
                }
            }
        }
        let n = cases[0]["devscalars"]["n"].as_i64().unwrap();
        Self { label, n, bufs, cases }
    }

    /// The externals of stage `k`, by name: a `TensorMut` for what it writes, a `TensorRef` for what it reads.
    fn args(&mut self, k: usize) -> Vec<(&str, TensorArg<'_>)> {
        let names: Vec<String> = self.cases[k]["externals"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap().to_owned())
            .collect();
        let outputs: Vec<String> = self.cases[k]["externals"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|t| t["role"] == "output")
            .map(|t| t["name"].as_str().unwrap().to_owned())
            .collect();
        self.bufs
            .iter_mut()
            .filter(|b| names.contains(&b.name))
            .map(|b| {
                let write = outputs.contains(&b.name);
                (b.name.as_str(), typed(&mut b.slice, &b.shape, b.dtype, write))
            })
            .collect()
    }

    /// The externals of stage `k` as regions the host vouches for, so that one stage's graph can write a tensor the next stage's graph reads.
    fn raw_args(&self, k: usize, stream: &Arc<CudaStream>) -> Vec<(&str, TensorArg<'_>)> {
        let externals = self.cases[k]["externals"].as_array().unwrap();
        externals
            .iter()
            .map(|t| {
                let b = self.bufs.iter().find(|b| b.name == t["name"].as_str().unwrap()).unwrap();
                let access = if t["role"] == "output" { Access::InOut } else { Access::In };
                let addr = b.slice.device_ptr(stream).0;
                // SAFETY: the slice is owned by this pipeline, which outlives every graph captured with these regions (they are dropped first in
                // the tests), and nothing frees or writes it but the graphs' replays and the test on the same stream, after a synchronization.
                let region = unsafe { DevicePtr::from_raw(addr, b.slice.len() as u64, 0) };
                (b.name.as_str(), TensorArg::new(region, &b.shape, b.dtype, access).unwrap())
            })
            .collect()
    }

    /// The bytes of the outputs of stage `k` (on `stream`, after it is synchronized), each against Python's; written to `subdir` for `compare`.
    fn check(&self, k: usize, stream: &Arc<CudaStream>, subdir: Option<&str>, what: &str) {
        let id = self.cases[k]["id"].as_str().unwrap();
        for t in self.cases[k]["externals"].as_array().unwrap().iter().filter(|t| t["role"] == "output") {
            let name = t["name"].as_str().unwrap();
            let b = self.bufs.iter().find(|b| b.name == name).unwrap();
            let got = stream.clone_dtoh(&b.slice).unwrap();
            if let Some(subdir) = subdir {
                write_out(subdir, id, name, &got);
            }
            let expect = b.expect.as_ref().unwrap();
            assert!(
                got == *expect,
                "{id}: {what}: '{name}' differs from Python's in {} bytes",
                differing(&got, expect)
            );
        }
    }

    fn clear_outputs(&mut self, stream: &Arc<CudaStream>) {
        for b in self.bufs.iter_mut().filter(|b| b.role == "output") {
            stream.memset_zeros(&mut b.slice).unwrap();
        }
    }
}

/// The stages of the block (`plans/shared`, a plan set) instantiated on **one shared arena** (`PlanSet::instantiate`): the arena has the bytes of
/// the largest stage's arena, not their sum; every case (each bucket, two values of the device scalar) launched one stage after the other on one
/// stream, each stage's outputs the next one's inputs on the device, gives Python's bytes (those of each stage on its own arena); and the three
/// stages captured on the arena (each its own `CapturedPlan`) and replayed one after the other, twice, give them too.
#[test]
fn the_plans_of_a_set_on_one_shared_arena_launched_and_replayed_one_after_the_other_give_pythons_bytes() {
    let gpu = Gpu::new();
    let members = shared_members();
    let set_dir = gate_dir().join(members[0]["set"].as_str().unwrap());
    let set = PlanSet::load(&set_dir, Pin::Digest(members[0]["set_digest"].as_str().unwrap())).unwrap();
    let runs = set.instantiate(&gpu.stream, &STAGES).expect("the stages instantiate on one arena");
    let sizes: Vec<u64> = members.iter().map(|p| p["arena_bytes"].as_u64().unwrap()).collect();
    let largest = *sizes.iter().max().unwrap();
    assert_eq!(runs.arena().bytes(), largest);
    assert_eq!(set.shared_arena_bytes(&STAGES).unwrap(), largest);
    assert!(largest < sizes.iter().sum::<u64>());
    assert_eq!(runs.names().collect::<Vec<_>>(), STAGES);
    for stage in STAGES {
        let run = runs.run(stage).unwrap();
        assert_eq!(run.arena_bytes(), largest);
        assert_eq!(run.shared_arena().unwrap().address(), runs.arena().address());
    }
    let mut pipelines = Pipeline::all(&gpu.stream, &members);
    gpu.stream.synchronize().unwrap();
    for p in pipelines.iter_mut() {
        let n = [("n", DevScalar::Int(p.n))];
        for (k, stage) in STAGES.iter().enumerate() {
            let devscalars: &[(&str, DevScalar)] = if k == 0 { &n } else { &[] };
            runs.run(stage)
                .unwrap()
                .launch(&gpu.stream, &mut p.args(k), devscalars)
                .unwrap_or_else(|e| panic!("{}: {e}", p.label));
        }
        gpu.stream.synchronize().unwrap();
        for k in 0..3 {
            p.check(k, &gpu.stream, Some("rust_shared"), "launched on the shared arena");
        }
    }
    // the stages captured on the shared arena, one graph each, replayed one after the other
    for p in pipelines.iter_mut() {
        p.clear_outputs(&gpu.stream);
        gpu.stream.synchronize().unwrap();
        {
            let n = [("n", DevScalar::Int(p.n))];
            let mut graphs: Vec<_> = STAGES
                .iter()
                .enumerate()
                .map(|(k, stage)| {
                    let devscalars: &[(&str, DevScalar)] = if k == 0 { &n } else { &[] };
                    runs.run(stage).unwrap().capture(&gpu.stream, p.raw_args(k, &gpu.stream), devscalars).unwrap()
                })
                .collect();
            for _round in 0..2 {
                for graph in graphs.iter_mut() {
                    graph.replay(&gpu.stream).unwrap_or_else(|e| panic!("{}: {e}", p.label));
                }
            }
            gpu.stream.synchronize().unwrap();
        }
        for k in 0..3 {
            p.check(k, &gpu.stream, Some("rust_shared_graph"), "replayed on the shared arena");
        }
    }
    println!(
        "rust plan gate: a shared arena of {largest} bytes for 3 plans of a set ({} bytes as 3 arenas): {} cases launched and replayed one stage \
         after the other, each stage's outputs the next one's inputs: Python's bytes",
        sizes.iter().sum::<u64>(),
        pipelines.len()
    );
}

/// The order of the executions on a shared arena: two threads at once, one replaying the graphs of the three stages of one case on its stream (and
/// copying the result after each round), the other launching the three stages of another case on its stream, 12 rounds each, with no
/// synchronization between them. The stages share every byte of the arena (the ffn's intermediates lie over the attention's device-scalar slot), so
/// a replay of a stage's graph that overlapped a launch of another stage would give wrong bytes; every one of the 24 results is Python's.
#[test]
fn launches_and_replays_of_different_plans_of_a_shared_arena_from_two_threads_run_one_after_the_other() {
    fn shared<T: Send + Sync>(t: T) -> T {
        t
    }
    let gpu = Gpu::new();
    let members = shared_members();
    let set_dir = gate_dir().join(members[0]["set"].as_str().unwrap());
    let set = PlanSet::load(&set_dir, Pin::Digest(members[0]["set_digest"].as_str().unwrap())).unwrap();
    let runs = shared(set.instantiate(&gpu.stream, &STAGES).unwrap());
    let rounds = 12;
    let label_of = |m: u64| {
        let case = members[0]["cases"].as_array().unwrap().iter().find(|c| c["bucket"]["M"] == m).unwrap();
        case["id"].as_str().unwrap().trim_start_matches("shared-stage_attn-").to_owned()
    };
    let (label_a, label_b) = (label_of(128), label_of(32));
    let (got_a, got_b, want_a, want_b) = std::thread::scope(|scope| {
        let replayer = scope.spawn(|| {
            let s = gpu.ctx.new_stream().unwrap();
            let p = Pipeline::new(&s, &members, label_a.clone());
            let want = p.bufs.iter().find(|b| b.name == "y").unwrap().expect.clone().unwrap();
            let n = [("n", DevScalar::Int(p.n))];
            let mut copies: Vec<CudaSlice<u8>> = Vec::new();
            {
                let mut graphs: Vec<_> = STAGES
                    .iter()
                    .enumerate()
                    .map(|(k, stage)| {
                        let devscalars: &[(&str, DevScalar)] = if k == 0 { &n } else { &[] };
                        runs.run(stage).unwrap().capture(&s, p.raw_args(k, &s), devscalars).unwrap()
                    })
                    .collect();
                let y = &p.bufs.iter().find(|b| b.name == "y").unwrap().slice;
                for _ in 0..rounds {
                    for graph in graphs.iter_mut() {
                        graph.replay(&s).unwrap();
                    }
                    let mut copy = s.alloc_zeros::<u8>(y.len()).unwrap();
                    s.memcpy_dtod(y, &mut copy).unwrap();
                    copies.push(copy);
                }
            }
            s.synchronize().unwrap();
            (copies.iter().map(|c| s.clone_dtoh(c).unwrap()).collect::<Vec<_>>(), want)
        });
        let launcher = scope.spawn(|| {
            let s = gpu.ctx.new_stream().unwrap();
            let mut p = Pipeline::new(&s, &members, label_b.clone());
            let want = p.bufs.iter().find(|b| b.name == "y").unwrap().expect.clone().unwrap();
            let y = p.bufs.iter().position(|b| b.name == "y").unwrap();
            let bytes = p.bufs[y].slice.len();
            let mut outs = Vec::new();
            for _ in 0..rounds {
                p.bufs[y].slice = s.alloc_zeros::<u8>(bytes).unwrap();
                let n = [("n", DevScalar::Int(p.n))];
                for (k, stage) in STAGES.iter().enumerate() {
                    let devscalars: &[(&str, DevScalar)] = if k == 0 { &n } else { &[] };
                    runs.run(stage).unwrap().launch(&s, &mut p.args(k), devscalars).unwrap();
                }
                outs.push(std::mem::replace(&mut p.bufs[y].slice, s.alloc_zeros::<u8>(1).unwrap()));
            }
            s.synchronize().unwrap();
            (outs.iter().map(|o| s.clone_dtoh(o).unwrap()).collect::<Vec<_>>(), want)
        });
        let (got_a, want_a) = replayer.join().unwrap();
        let (got_b, want_b) = launcher.join().unwrap();
        (got_a, got_b, want_a, want_b)
    });
    let wrong_a = got_a.iter().filter(|g| **g != want_a).count();
    let wrong_b = got_b.iter().filter(|g| **g != want_b).count();
    println!(
        "rust plan gate: a shared arena, {rounds} replays of the three stages' graphs (M=128) and {rounds} launches of the three stages (M=32) from \
         two threads on two streams: {wrong_a} and {wrong_b} results are not Python's"
    );
    assert_eq!((wrong_a, wrong_b), (0, 0));
}

/// What a shared arena refuses, each before anything is launched: a tensor of the caller in the arena past the end of the running plan's own
/// part (the bytes of another plan's intermediates, which its next launch writes over), a plan the arena was not made for, and plans the set does
/// not list or names given twice.
#[test]
fn a_shared_arena_refuses_what_another_plan_would_overwrite() {
    let gpu = Gpu::new();
    let members = shared_members();
    let set_dir = gate_dir().join(members[0]["set"].as_str().unwrap());
    let set = PlanSet::load(&set_dir, Pin::Digest(members[0]["set_digest"].as_str().unwrap())).unwrap();
    let runs = set.instantiate(&gpu.stream, &STAGES).unwrap();
    let arena = runs.arena();
    let mix = runs.run("stage_mix").unwrap();
    let own = mix.plan().arena_bytes();
    assert!(own + 256 + 64 * 256 * 2 <= arena.bytes(), "the mix's part of the arena is smaller than the arena");
    let mut p = Pipeline::all(&gpu.stream, &members).into_iter().find(|p| p.cases[0]["bucket"]["M"] == 64).unwrap();
    let n = [("n", DevScalar::Int(p.n))];
    runs.run("stage_attn").unwrap().launch(&gpu.stream, &mut p.args(0), &n).unwrap();
    gpu.stream.synchronize().unwrap();
    let sentinel = vec![0x5au8; 64 * 256 * 2];
    let h2 = p.bufs.iter().position(|b| b.name == "h2").unwrap();
    gpu.stream.memcpy_htod(&sentinel, &mut p.bufs[h2].slice).unwrap();
    gpu.stream.synchronize().unwrap();
    {
        let mut a: Vec<(&str, TensorArg<'_>)> = p.args(1).into_iter().filter(|(n, _)| *n != "r").collect();
        // SAFETY: the region is inside the arena, which the runs keep alive; the call is refused before anything is launched
        let inside = unsafe { DevicePtr::from_raw(arena.address() + own + 256, 64 * 256 * 2, 0) };
        a.push(("r", TensorArg::new(inside, &[64, 256], DType::Bf16, Access::InOut).unwrap()));
        let e = mix.launch(&gpu.stream, &mut a, &[]).unwrap_err();
        assert_eq!(e.precondition_kind(), Some(PreconditionKind::Alias), "{e}");
        assert!(e.to_string().contains("shared with other plans"), "{e}");
    }
    gpu.stream.synchronize().unwrap();
    assert_eq!(gpu.stream.clone_dtoh(&p.bufs[h2].slice).unwrap(), sentinel, "a refused launch wrote 'h2'");
    // a plan the arena was not made for: refused, whatever its size
    let other = PlanSet::load(gate_dir().join("plans/set"), Pin::TrustDirectory).unwrap();
    let tiles = other.plan("tiles1").unwrap();
    assert!(tiles.arena_bytes() <= arena.bytes());
    let e = tiles.instantiate_all_in(arena).unwrap_err();
    assert!(e.to_string().contains("is not a plan this shared arena was made for"), "{e}");
    let e = set.instantiate(&gpu.stream, &["stage_attn", "stage_attn"]).unwrap_err();
    assert!(e.to_string().contains("given twice"), "{e}");
    let e = set.instantiate(&gpu.stream, &["stage_attn", "block"]).unwrap_err();
    assert!(e.to_string().contains("lists no plan of graph 'block'"), "{e}");
    assert!(runs.run("block").is_err());
    // and the same launch, with the caller's own r, runs
    runs.run("stage_mix").unwrap().launch(&gpu.stream, &mut p.args(1), &[]).unwrap();
    gpu.stream.synchronize().unwrap();
    p.check(1, &gpu.stream, None, "after the refusals");
    println!(
        "rust plan gate: a shared arena refused a tensor in another plan's part of it, a plan it was not made for and bad names"
    );
}

fn upload_inputs(case: &Value) -> std::collections::HashMap<String, Vec<u8>> {
    case["externals"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t.get("input").map(|p| (t["name"].as_str().unwrap().to_owned(), read(p.as_str().unwrap()))))
        .collect()
}

/// Two launches of one run on two other streams than the arena's, back to back with no synchronization: the arena orders them, and both
/// are Python's bytes.
#[test]
fn two_launches_of_one_run_on_two_streams_do_not_disturb_each_other() {
    let gpu = Gpu::new();
    let plan = plan_named("block");
    let run = load(&plan).instantiate_all(&gpu.stream).unwrap();
    let cases: Vec<&Value> = plan["cases"].as_array().unwrap().iter().filter(|c| c["bucket"]["M"] == 128).collect();
    let (s1, s2) = (gpu.ctx.new_stream().unwrap(), gpu.ctx.new_stream().unwrap());
    for round in 0..5 {
        let mut a = upload(&s1, cases[0]);
        let mut b = upload(&s2, cases[1]);
        s1.synchronize().unwrap();
        s2.synchronize().unwrap();
        run.launch(&s1, &mut args(&mut a, false), &named(&devscalars(cases[0]))).unwrap();
        run.launch(&s2, &mut args(&mut b, false), &named(&devscalars(cases[1]))).unwrap();
        for (exts, stream) in [(&a, &s1), (&b, &s2)] {
            stream.synchronize().unwrap();
            for e in exts.iter().filter(|e| e.expect.is_some()) {
                assert!(
                    stream.clone_dtoh(&e.slice).unwrap() == *e.expect.as_ref().unwrap(),
                    "round {round}: '{}'",
                    e.name
                );
            }
        }
    }
    println!("rust plan gate: two launches of one run on two streams, back to back, 5 rounds: both are Python's bytes");
}

/// The wait for the arena's order event is skipped on the stream of its last record, and the order across streams still holds: stream A is held
/// by a host function for 300 ms, three launches are queued on A behind it (the second and the third skip the wait), then one launch on stream B,
/// which must run after all three: when B is done, A is done too. Then the other way round (B held, one launch on B, two on A, which wait for it).
/// Every result is Python's.
#[test]
fn launches_that_skip_the_wait_on_their_stream_are_still_ordered_with_another_stream() {
    extern "C" fn hold(_: *mut std::ffi::c_void) {
        std::thread::sleep(Duration::from_millis(300));
    }
    let gpu = Gpu::new();
    let plan = plan_named("block");
    let run = load(&plan).instantiate_all(&gpu.stream).unwrap();
    let cases: Vec<&Value> = plan["cases"].as_array().unwrap().iter().filter(|c| c["bucket"]["M"] == 128).collect();
    let (a, b) = (gpu.ctx.new_stream().unwrap(), gpu.ctx.new_stream().unwrap());
    for (round, (first, second, on_first)) in [(&a, &b, 3), (&b, &a, 1)].into_iter().enumerate() {
        let mut firsts: Vec<Vec<Ext>> = (0..on_first).map(|_| upload(first, cases[0])).collect();
        let mut seconds: Vec<Vec<Ext>> = (0..4 - on_first).map(|_| upload(second, cases[1])).collect();
        first.synchronize().unwrap();
        second.synchronize().unwrap();
        gpu.ctx.bind_to_thread().unwrap();
        // SAFETY: the context is current; the stream is a live stream of it; `hold` takes no data.
        let held = unsafe { sys::cuLaunchHostFunc(first.cu_stream(), Some(hold), std::ptr::null_mut()) };
        assert_eq!(held, sys::CUresult::CUDA_SUCCESS, "cuLaunchHostFunc");
        for exts in firsts.iter_mut() {
            run.launch(first, &mut args(exts, false), &named(&devscalars(cases[0]))).unwrap();
        }
        for exts in seconds.iter_mut() {
            run.launch(second, &mut args(exts, false), &named(&devscalars(cases[1]))).unwrap();
        }
        second.synchronize().unwrap();
        // SAFETY: the stream is a live stream of the context, which is current.
        let first_done = unsafe { sys::cuStreamQuery(first.cu_stream()) } == sys::CUresult::CUDA_SUCCESS;
        first.synchronize().unwrap();
        assert!(
            first_done,
            "round {round}: the launches on the second stream were done before the ones on the first stream they follow"
        );
        for (exts, stream) in firsts.iter().map(|e| (e, first)).chain(seconds.iter().map(|e| (e, second))) {
            for e in exts.iter().filter(|e| e.expect.is_some()) {
                assert!(
                    stream.clone_dtoh(&e.slice).unwrap() == *e.expect.as_ref().unwrap(),
                    "round {round}: '{}'",
                    e.name
                );
            }
        }
    }
    println!(
        "rust plan gate: three launches on a held stream (two of them skip the wait for the order event), then one on another stream: it ran after \
         all three; and the other way round; Python's bytes"
    );
}

/// The order of the runs of one instantiation (`docs/en/plan-schema-1.md`, section 9: two executions that use one arena must not overlap on the
/// device): two threads at once, one launching a case of one bucket 12 times on its stream (each into an output of its own), the other replaying
/// the graph of a case of another bucket 12 times on its stream (copying the output after each replay), with no synchronization between them.
/// They share the arena; every one of the 24 results is Python's.
#[test]
fn launches_and_replays_from_two_threads_on_two_streams_run_one_after_the_other() {
    fn shared<T: Send + Sync>(t: T) -> T {
        t
    }
    let gpu = Gpu::new();
    let plan = plan_named("block");
    let run = shared(load(&plan).instantiate_all(&gpu.stream).unwrap());
    let cases = plan["cases"].as_array().unwrap();
    let (a, b) = (
        cases.iter().find(|c| c["bucket"]["M"] == 128).unwrap(),
        cases.iter().find(|c| c["bucket"]["M"] == 32).unwrap(),
    );
    let rounds = 12;
    let expect = |case: &Value| {
        let t = case["externals"].as_array().unwrap().iter().find(|t| t["name"] == "out0").unwrap();
        read(t["expect"].as_str().unwrap())
    };
    for round in 0..3 {
        let (got_a, got_b) = std::thread::scope(|scope| {
            let launcher = scope.spawn(|| {
                let s = gpu.ctx.new_stream().unwrap();
                let mut exts = upload(&s, a);
                let out = exts.iter().position(|e| e.name == "out0").unwrap();
                let bytes = exts[out].slice.len();
                let mut outs = Vec::new();
                for _ in 0..rounds {
                    exts[out].slice = s.alloc_zeros::<u8>(bytes).unwrap();
                    run.launch(&s, &mut args(&mut exts, false), &named(&devscalars(a))).unwrap();
                    outs.push(std::mem::replace(&mut exts[out].slice, s.alloc_zeros::<u8>(1).unwrap()));
                }
                s.synchronize().unwrap();
                outs.iter().map(|o| s.clone_dtoh(o).unwrap()).collect::<Vec<_>>()
            });
            let replayer = scope.spawn(|| {
                let s = gpu.ctx.new_stream().unwrap();
                let mut exts = upload(&s, b);
                let mut copies: Vec<CudaSlice<u8>> = Vec::new();
                {
                    let mut graph = run.capture(&s, args(&mut exts, false), &named(&devscalars(b))).unwrap();
                    for _ in 0..rounds {
                        graph.replay(&s).unwrap();
                        let view = graph.external("out0").unwrap();
                        let mut copy = s.alloc_zeros::<u8>(view.len()).unwrap();
                        s.memcpy_dtod(&view, &mut copy).unwrap();
                        copies.push(copy);
                    }
                }
                s.synchronize().unwrap();
                copies.iter().map(|o| s.clone_dtoh(o).unwrap()).collect::<Vec<_>>()
            });
            (launcher.join().unwrap(), replayer.join().unwrap())
        });
        let (want_a, want_b) = (expect(a), expect(b));
        let wrong_a = got_a.iter().filter(|g| **g != want_a).count();
        let wrong_b = got_b.iter().filter(|g| **g != want_b).count();
        assert_eq!((wrong_a, wrong_b), (0, 0), "round {round}: results that are not Python's (launches, replays)");
    }
    println!(
        "rust plan gate: launches (M=128) and graph replays (M=32) of one run from two threads on two streams, {rounds} each, 3 rounds: every \
         result is Python's"
    );
}

/// `PlanRun::capture` holds the arena's lock from the beginning of the capture to its end: one thread captures the plan on the arena's own
/// stream (and replays the graph) in a loop while another launches it on another stream in a loop. A launch makes the arena's stream wait for
/// its end; inside a capture of that stream that wait was `CUDA_ERROR_STREAM_CAPTURE_ISOLATION`, then the capture invalidated (and, in some
/// runs, a crash of the driver). Now the launch waits for the capture to end: no capture and no launch fails, and the results are Python's.
#[test]
fn captures_on_the_arena_stream_and_launches_from_another_thread_do_not_disturb_each_other() {
    fn shared<T: Send + Sync>(t: T) -> T {
        t
    }
    let gpu = Gpu::new();
    let plan = plan_named("block");
    let run = shared(load(&plan).instantiate_all(&gpu.stream).unwrap());
    let cases = plan["cases"].as_array().unwrap();
    let (a, b) = (
        cases.iter().find(|c| c["bucket"]["M"] == 128).unwrap(),
        cases.iter().find(|c| c["bucket"]["M"] == 32).unwrap(),
    );
    let expect = |case: &Value| {
        let t = case["externals"].as_array().unwrap().iter().find(|t| t["name"] == "out0").unwrap();
        read(t["expect"].as_str().unwrap())
    };
    let rounds = 200;
    // everything but the captures, the replays and the launches is done before the two threads start and after they end: an allocation or a
    // copy of the test's own while the arena's stream captures is not what is held here
    let s = gpu.ctx.new_stream().unwrap();
    let mut launched = upload(&s, a);
    let mut captured = upload(&gpu.stream, b);
    s.synchronize().unwrap();
    gpu.stream.synchronize().unwrap();
    let start = std::sync::Barrier::new(2);
    let (capture_errors, launch_errors) = std::thread::scope(|scope| {
        let capturer = scope.spawn(|| {
            let mut errors = Vec::new();
            start.wait();
            for _ in 0..rounds {
                let replayed = run
                    .capture(&gpu.stream, args(&mut captured, false), &named(&devscalars(b)))
                    .and_then(|mut graph| graph.replay(&gpu.stream));
                if let Err(e) = replayed {
                    errors.push(e.to_string());
                }
            }
            errors
        });
        let launcher = scope.spawn(|| {
            let mut errors = Vec::new();
            start.wait();
            for _ in 0..rounds {
                if let Err(e) = run.launch(&s, &mut args(&mut launched, false), &named(&devscalars(a))) {
                    errors.push(e.to_string());
                }
            }
            errors
        });
        (capturer.join().unwrap(), launcher.join().unwrap())
    });
    s.synchronize().unwrap();
    gpu.stream.synchronize().unwrap();
    let out = |exts: &[Ext], stream: &Arc<CudaStream>| {
        let e = exts.iter().find(|e| e.name == "out0").unwrap();
        stream.clone_dtoh(&e.slice).unwrap()
    };
    let launched_wrong = usize::from(out(&launched, &s) != expect(a));
    let captured_wrong = usize::from(out(&captured, &gpu.stream) != expect(b));
    println!(
        "rust plan gate: {rounds} captures (each replayed) on the arena's stream and {rounds} launches on another stream, from two threads: \
         {} captures failed, {} launches failed; the last replay wrong: {captured_wrong}, the last launch wrong: {launched_wrong}",
        capture_errors.len(),
        launch_errors.len()
    );
    for (what, errors) in [("capture", &capture_errors), ("launch", &launch_errors)] {
        for e in errors.iter().take(4) {
            println!("  {what} error: {e}");
        }
    }
    let first = |errors: &[String]| errors.first().cloned().unwrap_or_default();
    assert!(
        capture_errors.is_empty(),
        "{} captures failed, the first: {}",
        capture_errors.len(),
        first(&capture_errors)
    );
    assert!(launch_errors.is_empty(), "{} launches failed, the first: {}", launch_errors.len(), first(&launch_errors));
    assert_eq!((captured_wrong, launched_wrong), (0, 0));
}

/// A copy of an exported plan directory, under the gate directory.
fn copy_dir(plan: &Value, name: &str) -> PathBuf {
    let from = gate_dir().join(plan["dir"].as_str().unwrap());
    let to = gate_dir().join("tmp").join(name);
    let _ = std::fs::remove_dir_all(&to);
    std::fs::create_dir_all(&to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            std::fs::copy(entry.path(), to.join(entry.file_name())).unwrap();
        }
    }
    to
}

fn refused_load(path: &Path, pin: Pin<'_>, fragment: &str) {
    match LaunchPlan::load(path, pin) {
        Ok(_) => panic!("{path:?} loads, but it must be refused ({fragment})"),
        Err(e) => assert!(e.to_string().contains(fragment), "{fragment:?} is not in: {e}"),
    }
}

/// What is refused, and that a refusal launches nothing: the output keeps the bytes it had (a sentinel), not even a device scalar is
/// written (the next launch's own scalar would hide that, so the graph of the run, which reads the slot, is replayed against its bytes).
#[test]
fn refusals_launch_nothing() {
    let gpu = Gpu::new();
    let plan = plan_named("block");
    let digest = plan["digest"].as_str().unwrap();
    let dir = gate_dir().join(plan["dir"].as_str().unwrap());
    let mut refused = 0;
    // -- loading: a wrong pin, a tampered file, a plan of another manifest, a manifest changed under the plan
    assert!(matches!(LaunchPlan::load(&dir, Pin::Digest(&"1".repeat(64))), Err(Error::PlanPinMismatch { .. })));
    assert!(matches!(LaunchPlan::load(&dir, Pin::Digest("not a digest")), Err(Error::BadPin(_))));
    let tampered = copy_dir(&plan, "tampered");
    let text = std::fs::read_to_string(tampered.join("plan.json")).unwrap();
    let edited = text.replacen("\"offset\": 256", "\"offset\": 512", 1);
    assert_ne!(text, edited);
    std::fs::write(tampered.join("plan.json"), edited).unwrap();
    refused_load(&tampered, Pin::Digest(digest), "but the pin is");
    refused_load(&tampered, Pin::TrustDirectory, "was edited");
    let other = copy_dir(&plan, "other-manifest");
    let mut doc: Value = serde_json::from_str(&text).unwrap();
    doc["manifest_digest"] = Value::from("0".repeat(64));
    doc["plan_digest"] = Value::from(plan_digest(&doc));
    std::fs::write(other.join("plan.json"), serde_json::to_string(&doc).unwrap()).unwrap();
    refused_load(&other, Pin::Digest(doc["plan_digest"].as_str().unwrap()), "built against the manifest with digest");
    refused_load(&other, Pin::TrustDirectory, "built against the manifest with digest");
    let changed = copy_dir(&plan, "manifest-changed");
    let mut manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(changed.join("manifest.json")).unwrap()).unwrap();
    manifest["kernels"][0]["shared"] = Value::from(manifest["kernels"][0]["shared"].as_u64().unwrap() + 16);
    std::fs::write(changed.join("manifest.json"), serde_json::to_string(&manifest).unwrap()).unwrap();
    refused_load(&changed, Pin::Digest(digest), "built against the manifest with digest");
    refused += 7;
    let _ = std::fs::remove_dir_all(gate_dir().join("tmp"));

    // -- calls: the run is instantiated for M = 64 only
    let lp = load(&plan);
    let run = lp.instantiate(&gpu.stream, &[("M", 64)]).unwrap();
    assert!(matches!(
        lp.instantiate(&gpu.stream, &[("M", 48)]),
        Err(Error::Precondition { kind: PreconditionKind::Bucket, .. })
    ));
    let case = plan["cases"].as_array().unwrap().iter().find(|c| c["bucket"]["M"] == 64).unwrap();
    let values = devscalars(case);
    let mut exts = upload(&gpu.stream, case);
    let sentinel = vec![0x3fu8; 64 * 256 * 2];
    let out = exts.iter().position(|e| e.name == "out0").unwrap();
    gpu.stream.memcpy_htod(&sentinel, &mut exts[out].slice).unwrap();
    // the graph of the run, captured with the case's device scalar: what it computes shows whether a slot was written
    let mut graph_exts = upload(&gpu.stream, case);
    let mut graph = run.capture(&gpu.stream, args(&mut graph_exts, false), &named(&values)).unwrap();
    graph.replay(&gpu.stream).unwrap();
    let mut other_bucket =
        upload(&gpu.stream, plan["cases"].as_array().unwrap().iter().find(|c| c["bucket"]["M"] == 32).unwrap());
    let x48 = gpu.stream.alloc_zeros::<u8>(48 * 256 * 2).unwrap();
    let x64_f16 = gpu.stream.alloc_zeros::<u8>(64 * 256 * 2).unwrap();
    let (s48, s64, s_bad) = ([48usize, 256], [64usize, 256], [64usize, 128]);
    let x_bad = gpu.stream.alloc_zeros::<u8>(64 * 256 * 2).unwrap();
    let wrong_devscalar = [("n", DevScalar::Int(1 << 40))];
    let check_untouched = |what: &str, exts: &[Ext]| {
        gpu.stream.synchronize().unwrap();
        assert_eq!(gpu.stream.clone_dtoh(&exts[out].slice).unwrap(), sentinel, "{what}: the output was written");
    };
    for (what, kind) in [
        ("a missing external", None),
        ("an extra external", None),
        ("an unknown external", None),
        ("a static size that is not the plan's", Some(PreconditionKind::StaticSize)),
        ("a dtype that is not the plan's", Some(PreconditionKind::Dtype)),
        ("a size that is no bucket", Some(PreconditionKind::Bucket)),
    ] {
        let mut a = args(&mut exts, false);
        match what {
            "a missing external" => a.retain(|(n, _)| *n != "w_up"),
            "an extra external" => a.push(("t0", TensorRef::<Bf16>::from_cuda(&x_bad, &s64).unwrap().into_arg())),
            "an unknown external" => {
                a.push(("nothing", TensorRef::<Bf16>::from_cuda(&x_bad, &s64).unwrap().into_arg()))
            }
            "a static size that is not the plan's" => {
                a[0].1 = TensorRef::<Bf16>::from_cuda(&x_bad, &s_bad).unwrap().into_arg()
            }
            "a dtype that is not the plan's" => {
                a[0].1 = TensorRef::<F16>::from_cuda(&x64_f16, &s64).unwrap().into_arg()
            }
            _ => a[0].1 = TensorRef::<Bf16>::from_cuda(&x48, &s48).unwrap().into_arg(),
        }
        let e = run.launch(&gpu.stream, &mut a, &named(&values)).expect_err(what);
        if let Some(kind) = kind {
            assert_eq!(e.precondition_kind(), Some(kind), "{what}: {e}");
        }
        drop(a);
        check_untouched(what, &exts);
        refused += 1;
    }
    // a bucket of the plan that the run was not instantiated for
    let e = run.launch(&gpu.stream, &mut args(&mut other_bucket, false), &named(&devscalars(case))).unwrap_err();
    assert_eq!(e.precondition_kind(), Some(PreconditionKind::Bucket), "{e}");
    assert!(e.to_string().contains("instantiated for"), "{e}");
    // a device scalar that does not fit its dtype, one missing, one unknown
    for (what, values) in [
        ("a device scalar that does not fit i32", wrong_devscalar.to_vec()),
        ("a missing device scalar", Vec::new()),
        ("an unknown device scalar", vec![("n", DevScalar::Int(3)), ("m", DevScalar::Int(3))]),
        ("an f32 for an i32 device scalar", vec![("n", DevScalar::F32(3.0))]),
    ] {
        run.launch(&gpu.stream, &mut args(&mut exts, false), &values).expect_err(what);
        check_untouched(what, &exts);
        refused += 1;
    }
    // an output given read-only
    {
        let (before, rest) = exts.split_at_mut(out);
        let (o, after) = rest.split_first_mut().unwrap();
        let mut a = args(before, false);
        a.extend(args(after, false));
        a.push(("out0", TensorRef::<Bf16>::from_cuda(&o.slice, &o.shape).unwrap().into_arg()));
        let e = run.launch(&gpu.stream, &mut a, &named(&values)).unwrap_err();
        assert_eq!(e.precondition_kind(), Some(PreconditionKind::Access), "{e}");
    }
    check_untouched("a read-only output", &exts);
    refused += 1;
    // an output that overlaps an input (regions of one buffer: the safe tensors of slices cannot say it)
    {
        let x = exts.iter().position(|e| e.name == "x").unwrap();
        let addr = exts[x].slice.device_ptr(&gpu.stream).0;
        let shape = exts[x].shape.clone();
        let mut a: Vec<(&str, TensorArg<'_>)> = Vec::new();
        // SAFETY: the slice is alive for the whole call and the call is refused before anything is launched
        let (rx, ro) =
            unsafe { (DevicePtr::from_raw(addr, 64 * 256 * 2, 0), DevicePtr::from_raw(addr, 64 * 256 * 2, 0)) };
        let rest: Vec<usize> = (0..exts.len()).filter(|i| *i != x && *i != out).collect();
        for e in exts.iter_mut().enumerate().filter(|(i, _)| rest.contains(i)).map(|(_, e)| e) {
            let write = e.role == "output";
            a.push((e.name.as_str(), typed(&mut e.slice, &e.shape, e.dtype, write)));
        }
        a.push(("x", TensorArg::new(rx, &shape, DType::Bf16, Access::In).unwrap()));
        a.push(("out0", TensorArg::new(ro, &shape, DType::Bf16, Access::InOut).unwrap()));
        let e = run.launch(&gpu.stream, &mut a, &named(&values)).unwrap_err();
        assert_eq!(e.precondition_kind(), Some(PreconditionKind::Alias), "{e}");
    }
    check_untouched("an output that overlaps an input", &exts);
    refused += 1;
    // the graph reads the slot the refused calls did not write: it still computes the case
    gpu.stream.memset_zeros(&mut graph.external_mut("out0").unwrap()).unwrap();
    graph.replay(&gpu.stream).unwrap();
    gpu.stream.synchronize().unwrap();
    let expect = exts[out].expect.clone().unwrap();
    assert_eq!(gpu.stream.clone_dtoh(&graph.external("out0").unwrap()).unwrap(), expect);
    // and the same call, fixed, runs
    run.launch(&gpu.stream, &mut args(&mut exts, false), &named(&values)).unwrap();
    gpu.stream.synchronize().unwrap();
    assert_eq!(gpu.stream.clone_dtoh(&exts[out].slice).unwrap(), expect);
    println!("rust plan gate: {refused} refusals (loading and calls), none of which launched anything");
}

/// The per-thread default stream is refused by a plan as by a single launch: as the stream an instantiation allocates its arena on (which
/// orders every launch of the run), as the stream of a launch or a capture, and as the owner of an external.
#[test]
fn the_per_thread_default_stream_is_refused_by_a_plan() {
    let gpu = Gpu::new();
    let plan = plan_named("block");
    let lp = load(&plan);
    let per_thread = gpu.ctx.per_thread_stream();
    let is_refused = |e: Error, what: &str| {
        assert!(matches!(&e, Error::Launch(why) if why.contains("per-thread default stream")), "{what}: {e:?}");
    };
    is_refused(lp.instantiate_all(&per_thread).unwrap_err(), "an instantiation on the per-thread stream");
    let run = lp.instantiate(&gpu.stream, &[("M", 64)]).unwrap();
    let case = plan["cases"].as_array().unwrap().iter().find(|c| c["bucket"]["M"] == 64).unwrap();
    let values = devscalars(case);
    let mut exts = upload(&gpu.stream, case);
    is_refused(run.launch(&per_thread, &mut args(&mut exts, false), &named(&values)).unwrap_err(), "a launch on it");
    is_refused(run.capture(&per_thread, args(&mut exts, false), &named(&values)).unwrap_err(), "a capture on it");
    let mut owned = upload(&per_thread, case);
    per_thread.synchronize().unwrap();
    is_refused(run.launch(&gpu.stream, &mut args(&mut owned, false), &named(&values)).unwrap_err(), "externals of it");
    gpu.ctx.synchronize().unwrap();
    for e in exts.iter().chain(&owned).filter(|e| e.role == "output") {
        assert!(
            gpu.stream.clone_dtoh(&e.slice).unwrap().iter().all(|b| *b == 0),
            "a refused launch wrote '{}'",
            e.name
        );
    }
    println!(
        "rust plan gate: the per-thread default stream is refused (instantiate, launch, capture, the owner of an external)"
    );
}

/// What this process holds of the device's memory. The pool is the device's current memory pool, which `cuMemAllocAsync` (and so cudarc,
/// and every allocation of this crate) allocates from; graph allocation nodes allocate from the device's graph memory instead. Both belong to
/// this process alone. The free memory of the device does not: other processes on a shared GPU change it, so it is only reported.
#[derive(Debug, Clone, Copy)]
struct Memory {
    pool_used: u64,
    pool_reserved: u64,
    /// The high watermarks of the pool's used and reserved memory since `reset_peaks`.
    pool_used_peak: u64,
    pool_reserved_peak: u64,
    graph_used: u64,
    /// The high watermark of the graph memory's used memory since `reset_peaks`.
    graph_used_peak: u64,
    #[allow(dead_code)] // reported (`Debug`), never compared
    device_free: usize,
}

fn mem_pool(ctx: &CudaContext) -> sys::CUmemoryPool {
    let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
    // SAFETY: the out-pointer is a live local; the device is the context's.
    let r = unsafe { sys::cuDeviceGetMemPool(&mut pool, ctx.cu_device()) };
    assert_eq!(r, sys::CUresult::CUDA_SUCCESS);
    pool
}

fn memory(ctx: &CudaContext) -> Memory {
    use sys::CUgraphMem_attribute as G;
    use sys::CUmemPool_attribute as P;
    ctx.bind_to_thread().unwrap();
    let (device_free, _) = cudarc::driver::result::mem_get_info().unwrap();
    let pool = mem_pool(ctx);
    let pool_attr = |attr: P| {
        let mut value = 0u64;
        // SAFETY: the out-pointer is a live u64, the type of the pool's memory attributes; the pool is the device's.
        let r = unsafe { sys::cuMemPoolGetAttribute(pool, attr, (&raw mut value).cast()) };
        assert_eq!(r, sys::CUresult::CUDA_SUCCESS, "{attr:?}");
        value
    };
    let graph_attr = |attr: G| {
        let mut value = 0u64;
        // SAFETY: the out-pointer is a live u64, the type of the graph memory attributes; the device is the context's.
        let r = unsafe { sys::cuDeviceGetGraphMemAttribute(ctx.cu_device(), attr, (&raw mut value).cast()) };
        assert_eq!(r, sys::CUresult::CUDA_SUCCESS, "{attr:?}");
        value
    };
    Memory {
        pool_used: pool_attr(P::CU_MEMPOOL_ATTR_USED_MEM_CURRENT),
        pool_reserved: pool_attr(P::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT),
        pool_used_peak: pool_attr(P::CU_MEMPOOL_ATTR_USED_MEM_HIGH),
        pool_reserved_peak: pool_attr(P::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH),
        graph_used: graph_attr(G::CU_GRAPH_MEM_ATTR_USED_MEM_CURRENT),
        graph_used_peak: graph_attr(G::CU_GRAPH_MEM_ATTR_USED_MEM_HIGH),
        device_free,
    }
}

/// Reset the high watermarks of [`Memory`] (a high watermark can only be reset to zero, which restarts it from the current value).
fn reset_peaks(ctx: &CudaContext) {
    use sys::CUmemPool_attribute as P;
    ctx.bind_to_thread().unwrap();
    let pool = mem_pool(ctx);
    for attr in [P::CU_MEMPOOL_ATTR_USED_MEM_HIGH, P::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH] {
        let mut zero = 0u64;
        // SAFETY: the value is a live u64, the type of the pool's memory attributes; the pool is the device's.
        let r = unsafe { sys::cuMemPoolSetAttribute(pool, attr, (&raw mut zero).cast()) };
        assert_eq!(r, sys::CUresult::CUDA_SUCCESS, "{attr:?}");
    }
    let attr = sys::CUgraphMem_attribute::CU_GRAPH_MEM_ATTR_USED_MEM_HIGH;
    let mut zero = 0u64;
    // SAFETY: the value is a live u64, the type of the graph memory attributes; the device is the context's.
    let r = unsafe { sys::cuDeviceSetGraphMemAttribute(ctx.cu_device(), attr, (&raw mut zero).cast()) };
    assert_eq!(r, sys::CUresult::CUDA_SUCCESS, "{attr:?}");
}

/// Nothing was allocated between `before` (measured right after `reset_peaks`) and `after`: the pool holds as much as before, and its used
/// memory never rose above that in between (so nothing was allocated and freed again either); it reserved no more memory (its reserved memory
/// itself may shrink: at a synchronize the pool releases the memory it holds unused above its release threshold); and the same for the graph
/// memory.
fn assert_allocated_nothing(before: Memory, after: Memory, what: &str) {
    assert_eq!(after.pool_used, before.pool_used, "{what} hold memory of the pool: {before:?} -> {after:?}");
    assert!(after.pool_used_peak <= before.pool_used, "{what} allocated from the pool: {before:?} -> {after:?}");
    assert!(after.pool_reserved_peak <= before.pool_reserved, "{what} grew the pool: {before:?} -> {after:?}");
    assert_eq!(after.graph_used, before.graph_used, "{what} hold graph memory: {before:?} -> {after:?}");
    assert!(after.graph_used_peak <= before.graph_used, "{what} allocated graph memory: {before:?} -> {after:?}");
}

/// Nothing is allocated after instantiation: neither 100 launches nor 100 replays allocate from the device's memory pool or its graph memory,
/// not even for a moment (the instantiation of the graph itself is measured on its own); and the host time of a launch and of a replay at M =
/// 64 (reported). Only this process's own memory is compared, so another process on a shared GPU does not change the outcome.
#[test]
fn launches_and_replays_allocate_nothing_and_their_time_is_reported() {
    let gpu = Gpu::new();
    for name in ["block", "deep4"] {
        let plan = plan_named(name);
        let lp = load(&plan);
        let case = plan["cases"].as_array().unwrap().iter().find(|c| c["bucket"]["M"] == 64).unwrap();
        let values = devscalars(case);
        let mut exts = upload(&gpu.stream, case);
        let mut graph_exts = upload(&gpu.stream, case);
        gpu.stream.synchronize().unwrap();
        let start = memory(&gpu.ctx);
        let run = lp.instantiate(&gpu.stream, &[("M", 64)]).unwrap();
        gpu.stream.synchronize().unwrap();
        reset_peaks(&gpu.ctx);
        let instantiated = memory(&gpu.ctx);
        // what is measured sees this crate's allocations: the run's arena is allocated from the pool
        assert!(
            instantiated.pool_used >= start.pool_used + lp.arena_bytes(),
            "{name}: the arena ({} bytes) is not allocated from the device's memory pool: {start:?} -> {instantiated:?}",
            lp.arena_bytes()
        );
        let mut launch_time = Duration::ZERO;
        let n = 100;
        for _ in 0..n {
            let mut a = args(&mut exts, false);
            let t = Instant::now();
            run.launch(&gpu.stream, &mut a, &named(&values)).unwrap();
            launch_time += t.elapsed();
        }
        gpu.stream.synchronize().unwrap();
        let launched = memory(&gpu.ctx);
        let t = Instant::now();
        let mut graph = run.capture(&gpu.stream, args(&mut graph_exts, false), &named(&values)).unwrap();
        let capture_time = t.elapsed();
        gpu.stream.synchronize().unwrap();
        reset_peaks(&gpu.ctx);
        let captured = memory(&gpu.ctx);
        let mut replay_time = Duration::ZERO;
        for _ in 0..n {
            let t = Instant::now();
            graph.replay(&gpu.stream).unwrap();
            replay_time += t.elapsed();
        }
        gpu.stream.synchronize().unwrap();
        let replayed = memory(&gpu.ctx);
        // device time per forward, launched and replayed
        let t = Instant::now();
        for _ in 0..n {
            run.launch(&gpu.stream, &mut args(&mut exts, false), &named(&values)).unwrap();
        }
        gpu.stream.synchronize().unwrap();
        let launch_wall = t.elapsed();
        let t = Instant::now();
        for _ in 0..n {
            graph.replay(&gpu.stream).unwrap();
        }
        gpu.stream.synchronize().unwrap();
        let replay_wall = t.elapsed();
        // a launch behind queued work: it writes its device scalar from pinned memory, so the host does not wait for the queue (reported: its
        // host time is that of a launch, not that of the queue)
        for _ in 0..n {
            graph.replay(&gpu.stream).unwrap();
        }
        let t = Instant::now();
        run.launch(&gpu.stream, &mut args(&mut exts, false), &named(&values)).unwrap();
        let behind = t.elapsed();
        let t = Instant::now();
        gpu.stream.synchronize().unwrap();
        let queued = t.elapsed();
        println!(
            "rust plan gate [{name}, M=64]: a launch behind {n} queued replays takes {:.1} us of the host; the queue then takes {:.1} us more",
            behind.as_secs_f64() * 1e6,
            queued.as_secs_f64() * 1e6
        );
        for e in exts.iter().filter(|e| e.expect.is_some()) {
            assert!(gpu.stream.clone_dtoh(&e.slice).unwrap() == *e.expect.as_ref().unwrap(), "{name}: '{}'", e.name);
        }
        let out = graph.external("out0").unwrap();
        let expect = case["externals"].as_array().unwrap().iter().find(|t| t["name"] == "out0").unwrap();
        assert_eq!(gpu.stream.clone_dtoh(&out).unwrap(), read(expect["expect"].as_str().unwrap()));
        let steps = lp.bucket(&[("M", 64)]).unwrap().steps.len();
        println!(
            "rust plan gate [{name}, M=64, {steps} steps]: memory at start {start:?}, instantiated {instantiated:?} (arena {} bytes), after \
             {n} launches {launched:?}, after the capture {captured:?}, after {n} replays {replayed:?}",
            lp.arena_bytes()
        );
        println!(
            "rust plan gate [{name}, M=64]: host time per launch {:.1} us, per replay {:.1} us (the capture {:.1} us); wall time per forward with \
             the device: launched {:.1} us, replayed {:.1} us",
            launch_time.as_secs_f64() * 1e6 / n as f64,
            replay_time.as_secs_f64() * 1e6 / n as f64,
            capture_time.as_secs_f64() * 1e6,
            launch_wall.as_secs_f64() * 1e6 / n as f64,
            replay_wall.as_secs_f64() * 1e6 / n as f64
        );
        assert_allocated_nothing(instantiated, launched, &format!("{name}: {n} launches"));
        assert_allocated_nothing(captured, replayed, &format!("{name}: {n} replays"));
        drop(graph);
    }
}

// -- carried buffers: the plans of a set handing buffers of their arena to each other ----------------------------------------------------------------

/// The `carried` section of `plans.json` (`rust_gate.py`'s `prepare_carried`).
fn carried_doc() -> Value {
    let text = std::fs::read_to_string(gate_dir().join("plans.json")).expect("plans.json (run rust_gate.py prepare)");
    let doc: Value = serde_json::from_str(&text).expect("plans.json is JSON");
    doc["carried"].clone()
}

/// The plans of `plans/carried` (`gpu_kernels_plans.CARRIED_SET`, `docs/en/plan-schema-1.md` section 15.2) instantiated on one `SharedArena`
/// (`PlanSet::instantiate`) and called in the order `rust_gate.py` called them (`CARRIED_CALLS`): a stage writes `h` into the arena's carried region,
/// the next reads it (`stage_b` is given nothing but its output: its dimension is the size `h` was written with), another updates it in place, zeroes
/// it (a memset of the carried buffer) or writes the other carried buffer `g`. Every call's outputs are Python's bytes, launched, and again on a fresh
/// arena with each call captured in a graph and replayed (the replay checks and writes what the carried buffers hold). The arena has the bytes of
/// the largest plan's region and of the carried regions after it (`g`, then `h`).
#[test]
fn carried_buffers_handed_from_plan_to_plan_on_a_shared_arena_are_pythons_bytes() {
    let gpu = Gpu::new();
    let doc = carried_doc();
    let set =
        PlanSet::load(gate_dir().join(doc["dir"].as_str().unwrap()), Pin::Digest(doc["set_digest"].as_str().unwrap()))
            .expect("the carried set loads with its pin");
    let graphs: Vec<&str> = doc["graphs"].as_array().unwrap().iter().map(|g| g.as_str().unwrap()).collect();
    let calls = doc["calls"].as_array().unwrap();
    for (subdir, captured) in [("rust_carried", false), ("rust_carried_graph", true)] {
        let runs = set.instantiate(&gpu.stream, &graphs).expect("the stages instantiate on one arena");
        let layout = runs.arena().carried().clone();
        assert_eq!(runs.arena().bytes(), layout.total);
        assert_eq!(layout.regions.iter().map(|r| r.0.as_str()).collect::<Vec<_>>(), ["g", "h"]);
        for call in calls {
            let id = call["id"].as_str().unwrap();
            let run = runs.run(call["graph"].as_str().unwrap()).unwrap();
            let mut exts = upload(&gpu.stream, call);
            if captured {
                let mut graph =
                    run.capture(&gpu.stream, args(&mut exts, false), &[]).unwrap_or_else(|e| panic!("{id}: {e}"));
                graph.replay(&gpu.stream).unwrap_or_else(|e| panic!("{id}: {e}"));
                gpu.stream.synchronize().unwrap();
                drop(graph);
            } else {
                run.launch(&gpu.stream, &mut args(&mut exts, false), &[]).unwrap_or_else(|e| panic!("{id}: {e}"));
                gpu.stream.synchronize().unwrap();
            }
            for e in exts.iter().filter(|e| e.expect.is_some()) {
                let got = gpu.stream.clone_dtoh(&e.slice).unwrap();
                write_out(subdir, id, &e.name, &got);
                let expect = e.expect.as_ref().unwrap();
                assert!(
                    got == *expect,
                    "{id}: {subdir}: '{}' differs from Python's in {} bytes",
                    e.name,
                    differing(&got, expect)
                );
            }
        }
    }
    // a fresh arena: stage_b reads h, which no call wrote, so nothing binds its dimension; stage_update reads it before it writes it, and is
    // refused before anything is enqueued (its output stays zero); after stage_a wrote 8 rows, stage_update of 24 rows is refused too
    let fresh = set.instantiate(&gpu.stream, &graphs).unwrap();
    let call_of = |graph: &str| calls.iter().find(|c| c["graph"] == graph).unwrap();
    let mut exts = upload(&gpu.stream, call_of("stage_b"));
    let e = fresh.run("stage_b").unwrap().launch(&gpu.stream, &mut args(&mut exts, false), &[]).unwrap_err();
    assert!(matches!(e, Error::Precondition { kind: PreconditionKind::Bucket, .. }), "{e}");
    let mut exts = upload(&gpu.stream, call_of("stage_update"));
    let e = fresh.run("stage_update").unwrap().launch(&gpu.stream, &mut args(&mut exts, false), &[]).unwrap_err();
    assert!(e.to_string().contains("no execution on this arena has written it"), "{e}");
    gpu.stream.synchronize().unwrap();
    for e in exts.iter().filter(|e| e.role == "output") {
        assert!(gpu.stream.clone_dtoh(&e.slice).unwrap().iter().all(|b| *b == 0), "a refused call wrote '{}'", e.name);
    }
    let mut exts = upload(&gpu.stream, &calls[0]);
    assert_eq!(calls[0]["graph"], "stage_a");
    fresh.run("stage_a").unwrap().launch(&gpu.stream, &mut args(&mut exts, false), &[]).unwrap();
    let wide = calls.iter().find(|c| c["graph"] == "stage_update" && c["externals"][0]["shape"][0] == 24).unwrap();
    let mut exts = upload(&gpu.stream, wide);
    let e = fresh.run("stage_update").unwrap().launch(&gpu.stream, &mut args(&mut exts, false), &[]).unwrap_err();
    assert!(matches!(e, Error::Precondition { kind: PreconditionKind::Shape, .. }), "{e}");
    // a plan alone has its carried buffer in an arena of its own (after its own region): stage_a launches on it
    let alone = set.plan("stage_a").unwrap().instantiate_all(&gpu.stream).unwrap();
    assert_eq!(alone.arena_bytes(), 24 * 64 * 4);
    let mut exts = upload(&gpu.stream, &calls[0]);
    alone.launch(&gpu.stream, &mut args(&mut exts, false), &[]).unwrap();
    gpu.stream.synchronize().unwrap();
    println!(
        "rust plan gate: {} calls handing carried buffers from plan to plan on one shared arena of {} bytes (carried {:?}), launched and replayed: \
         Python's bytes",
        calls.len(),
        layout_total(&set, &graphs),
        set.plan("stage_a").unwrap().carried().collect::<Vec<_>>()
    );
}

fn layout_total(set: &PlanSet, graphs: &[&str]) -> u64 {
    set.shared_arena_bytes(graphs).unwrap()
}

/// An arena per lane: two `SetRun`s of the carried set (each its own `SharedArena`, its own stream, its own carried buffers), driven from two
/// threads at once, each making every call of `CARRIED_CALLS` in order, three times: every output of both lanes is Python's. The two arenas are
/// not ordered with each other (nothing makes one lane wait for the other), and a lane's `h` is never the other's.
#[test]
fn two_lanes_of_the_carried_set_each_on_its_own_arena_from_two_threads_give_pythons_bytes() {
    let gpu = Gpu::new();
    let doc = carried_doc();
    let set =
        PlanSet::load(gate_dir().join(doc["dir"].as_str().unwrap()), Pin::Digest(doc["set_digest"].as_str().unwrap()))
            .expect("the carried set loads with its pin");
    let graphs: Vec<&str> = doc["graphs"].as_array().unwrap().iter().map(|g| g.as_str().unwrap()).collect();
    let calls = doc["calls"].as_array().unwrap();
    let rounds = 3;
    let lane = |k: usize| -> (u64, usize) {
        let stream = gpu.ctx.new_stream().unwrap();
        let runs = set.instantiate(&stream, &graphs).unwrap();
        let mut wrong = 0;
        for _ in 0..rounds {
            for call in calls {
                let mut exts = upload(&stream, call);
                runs.run(call["graph"].as_str().unwrap())
                    .unwrap()
                    .launch(&stream, &mut args(&mut exts, false), &[])
                    .unwrap_or_else(|e| panic!("lane {k}, {}: {e}", call["id"]));
                stream.synchronize().unwrap();
                for e in exts.iter().filter(|e| e.expect.is_some()) {
                    wrong += usize::from(stream.clone_dtoh(&e.slice).unwrap() != *e.expect.as_ref().unwrap());
                }
            }
        }
        (runs.arena().address(), wrong)
    };
    let ((address0, wrong0), (address1, wrong1)) = std::thread::scope(|scope| {
        let first = scope.spawn(|| lane(0));
        let second = scope.spawn(|| lane(1));
        (first.join().unwrap(), second.join().unwrap())
    });
    assert_ne!(address0, address1, "two lanes, two arenas");
    assert_eq!((wrong0, wrong1), (0, 0), "outputs that are not Python's (lane 0, lane 1)");
    println!(
        "rust plan gate: two lanes of the carried set, each on a SharedArena of its own, from two threads: {} calls each, every output Python's",
        rounds * calls.len()
    );
}

#[test]
fn zero_kernels_handle_unaligned_sentinels_graph_nodes_and_green_context_sharing() {
    use cudarc::driver::DevicePtrMut;
    use tilefish::{GreenContext, ZERO_KERNEL_MAX_BYTES, ZeroKernels};

    let gpu = Gpu::new();
    let zk = ZeroKernels::load(&gpu.ctx).expect("load zero kernels");

    // 1. Sentinel sweep across aligned v4, arbitrary-alignment byte path, 1 MiB ceiling, and > 1 MiB fallback.
    let sentinel = 0xA5u8;
    let total = ZERO_KERNEL_MAX_BYTES + 4096;
    let mut buf = gpu.stream.alloc_zeros::<u8>(total).unwrap();
    let cases: &[(usize, usize)] = &[
        (0, 0),
        (0, 1),
        (1, 1),
        (3, 17),
        (7, 33),
        (0, 512),
        (4, 512),
        (15, 4097),
        (0, ZERO_KERNEL_MAX_BYTES),
        (1, ZERO_KERNEL_MAX_BYTES - 1),
        (0, ZERO_KERNEL_MAX_BYTES + 16),
    ];
    for &(off, n) in cases {
        let guard_lo = 64 + off;
        let span = guard_lo + n + 64;
        let fill = vec![sentinel; span];
        gpu.stream.memcpy_htod(&fill, &mut buf.slice_mut(..span)).unwrap();
        {
            let (base, _g) = buf.device_ptr_mut(&gpu.stream);
            // SAFETY: `[base + guard_lo, base + guard_lo + n)` lies within `buf`, owned on `gpu.stream`.
            unsafe { zk.launch_raw(gpu.stream.cu_stream(), base + guard_lo as u64, n) }.unwrap();
        }
        let host = gpu.stream.clone_dtoh(&buf.slice(..span)).unwrap();
        assert!(host[..guard_lo].iter().all(|&b| b == sentinel), "underflow off={off} n={n}");
        assert!(host[guard_lo..guard_lo + n].iter().all(|&b| b == 0), "unzeroed off={off} n={n}");
        assert!(host[guard_lo + n..].iter().all(|&b| b == sentinel), "overflow off={off} n={n}");
    }

    // 2. CUDA graph node type: KERNEL for <= 1 MiB, MEMSET for > 1 MiB.
    for &(n, expect_type) in &[
        (512usize, sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL),
        (ZERO_KERNEL_MAX_BYTES, sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL),
        (ZERO_KERNEL_MAX_BYTES + 16, sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_MEMSET),
    ] {
        let cap_stream = gpu.ctx.new_stream().unwrap();
        let (base, _g) = buf.device_ptr_mut(&cap_stream);
        gpu.ctx.bind_to_thread().unwrap();
        let raw_s = cap_stream.cu_stream();
        // SAFETY: capturing one zero launch on a dedicated non-blocking stream of `gpu.ctx`.
        unsafe {
            sys::cuStreamBeginCapture_v2(raw_s, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                .result()
                .unwrap();
            zk.launch_raw(raw_s, base, n).unwrap();
            let mut graph: sys::CUgraph = std::ptr::null_mut();
            sys::cuStreamEndCapture(raw_s, &mut graph).result().unwrap();
            let mut count: usize = 0;
            sys::cuGraphGetNodes(graph, std::ptr::null_mut(), &mut count).result().unwrap();
            assert_eq!(count, 1, "expected 1 captured node for n={n}");
            let mut nodes = vec![std::ptr::null_mut(); count];
            sys::cuGraphGetNodes(graph, nodes.as_mut_ptr(), &mut count).result().unwrap();
            let mut ntype = sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY;
            sys::cuGraphNodeGetType(nodes[0], &mut ntype).result().unwrap();
            sys::cuGraphDestroy(graph).result().unwrap();
            assert_eq!(ntype, expect_type, "node type mismatch for n={n}");
        }
    }

    // 3. Same-device GreenContext shares the underlying CUlibrary with the primary context.
    if let Ok((gctx, _rem)) = GreenContext::split_with_remainder(0, 8) {
        {
            let zk_green = ZeroKernels::load(gctx.context()).expect("load zero kernels in green context");
            assert!(zk.shares_library(&zk_green), "primary and green contexts must share one CUlibrary");
            let gstream = gctx.new_stream().unwrap();
            let mut gbuf = gstream.alloc_zeros::<u8>(1024).unwrap();
            let fill = vec![sentinel; 1024];
            gstream.memcpy_htod(&fill, &mut gbuf).unwrap();
            {
                let (base, _g) = gbuf.device_ptr_mut(&gstream);
                // SAFETY: `[base + 3, base + 512)` lies inside `gbuf`, owned on `gstream`.
                unsafe { zk_green.launch_raw(gstream.cu_stream(), base + 3, 509) }.unwrap();
            }
            let host = gstream.clone_dtoh(&gbuf).unwrap();
            assert!(host[..3].iter().all(|&b| b == sentinel));
            assert!(host[3..512].iter().all(|&b| b == 0));
            assert!(host[512..].iter().all(|&b| b == sentinel));
        }
        // Dropping `zk_green`, `gstream`, and `gbuf` must release all refs so `try_destroy` succeeds cleanly.
        gctx.try_destroy().expect("zero kernels released green context refs").expect("cuGreenCtxDestroy");
    }

    // 4. On sm_90+: upstream PDL -> ZeroKernels keeps a DEFAULT edge, while ZeroKernels (<= 1 MiB) -> downstream PDL
    //    forms a PROGRAMMATIC edge, and large (> 1 MiB) cuMemsetD8Async -> downstream PDL stays DEFAULT.
    let major = gpu
        .ctx
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .unwrap();
    if major >= 9 {
        const PDL_PTX: &str = "\
.version 8.0
.target sm_90
.address_size 64
.visible .entry tilefish_test_pdl_add7(.param .u64 p_in, .param .u64 p_out) {
    .reg .b32 %r<3>;
    .reg .b64 %rd<5>;
    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    griddepcontrol.wait;
    mov.u32 %r1, %tid.x;
    cvt.u64.u32 %rd3, %r1;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.u32 %r2, [%rd4];
    add.u32 %r2, %r2, 7;
    add.u64 %rd4, %rd2, %rd3;
    st.global.u32 [%rd4], %r2;
    ret;
}
";
        let pdl_mod = gpu.ctx.load_module(cudarc::nvrtc::Ptx::from_src(PDL_PTX)).unwrap();
        let pdl_fn = pdl_mod.load_function("tilefish_test_pdl_add7").unwrap();
        gpu.ctx.bind_to_thread().unwrap();
        // SAFETY: eager `cuFuncLoad` outside capture so LAZY loading does not fire during stream capture.
        unsafe { sys::cuFuncLoad(pdl_fn.cu_function()).result().unwrap() };

        let launch_pdl = |raw_s: sys::CUstream, p_in: u64, p_out: u64| {
            let mut a0 = p_in;
            let mut a1 = p_out;
            let mut params: [*mut std::ffi::c_void; 2] = [(&raw mut a0).cast(), (&raw mut a1).cast()];
            let mut attr = sys::CUlaunchAttribute {
                id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
                pad: [0; 4],
                value: sys::CUlaunchAttributeValue { programmaticStreamSerializationAllowed: 1 },
            };
            let cfg = sys::CUlaunchConfig {
                gridDimX: 1,
                gridDimY: 1,
                gridDimZ: 1,
                blockDimX: 32,
                blockDimY: 1,
                blockDimZ: 1,
                sharedMemBytes: 0,
                hStream: raw_s,
                attrs: &raw mut attr,
                numAttrs: 1,
            };
            // SAFETY: `pdl_fn` is loaded in `gpu.ctx`, `raw_s` belongs to `gpu.ctx`, and `[p_in, p_out]` are valid buffers.
            unsafe { sys::cuLaunchKernelEx(&raw const cfg, pdl_fn.cu_function(), params.as_mut_ptr(), std::ptr::null_mut()) }
                .result()
                .unwrap();
        };

        let capture_single_edge = |f: &dyn Fn(sys::CUstream)| -> sys::CUgraphEdgeData {
            let cap_stream = gpu.ctx.new_stream().unwrap();
            gpu.ctx.bind_to_thread().unwrap();
            let raw_s = cap_stream.cu_stream();
            // SAFETY: thread-local stream capture on a dedicated stream of `gpu.ctx`.
            unsafe {
                sys::cuStreamBeginCapture_v2(raw_s, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                    .result()
                    .unwrap();
                f(raw_s);
                let mut graph: sys::CUgraph = std::ptr::null_mut();
                sys::cuStreamEndCapture(raw_s, &mut graph).result().unwrap();
                let mut num_edges: usize = 0;
                sys::cuGraphGetEdges_v2(
                    graph,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut num_edges,
                )
                .result()
                .unwrap();
                assert_eq!(num_edges, 1, "expected 1 edge between two sequential launches");
                let mut from = vec![std::ptr::null_mut(); num_edges];
                let mut to = vec![std::ptr::null_mut(); num_edges];
                let mut edata = vec![
                    sys::CUgraphEdgeData { from_port: 0, to_port: 0, type_: 0, reserved: [0; 5] };
                    num_edges
                ];
                sys::cuGraphGetEdges_v2(graph, from.as_mut_ptr(), to.as_mut_ptr(), edata.as_mut_ptr(), &mut num_edges)
                    .result()
                    .unwrap();
                sys::cuGraphDestroy(graph).result().unwrap();
                edata[0]
            }
        };

        let mut pdl_out = gpu.stream.alloc_zeros::<u8>(512).unwrap();
        let (base_in, _g1) = buf.device_ptr_mut(&gpu.stream);
        let (base_out, _g2) = pdl_out.device_ptr_mut(&gpu.stream);

        let e_up = capture_single_edge(&|s| {
            launch_pdl(s, base_in, base_out);
            // SAFETY: `[base_in, base_in + 512)` lies in `buf`.
            unsafe { zk.launch_raw(s, base_in, 512) }.unwrap();
        });
        assert_eq!(e_up.type_, sys::CUgraphDependencyType::CU_GRAPH_DEPENDENCY_TYPE_DEFAULT as u8);
        assert_eq!(e_up.from_port, sys::CU_GRAPH_KERNEL_NODE_PORT_DEFAULT as u8);
        assert_eq!(e_up.to_port, sys::CU_GRAPH_KERNEL_NODE_PORT_DEFAULT as u8);

        let e_down_small = capture_single_edge(&|s| {
            // SAFETY: `[base_in, base_in + 512)` lies in `buf`.
            unsafe { zk.launch_raw(s, base_in, 512) }.unwrap();
            launch_pdl(s, base_in, base_out);
        });
        assert_eq!(e_down_small.type_, sys::CUgraphDependencyType::CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC as u8);
        assert_eq!(e_down_small.from_port, sys::CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC as u8);
        assert_eq!(e_down_small.to_port, sys::CU_GRAPH_KERNEL_NODE_PORT_DEFAULT as u8);

        let e_down_large = capture_single_edge(&|s| {
            // SAFETY: `[base_in, base_in + ZERO_KERNEL_MAX_BYTES + 16)` lies in `buf`.
            unsafe { zk.launch_raw(s, base_in, ZERO_KERNEL_MAX_BYTES + 16) }.unwrap();
            launch_pdl(s, base_in, base_out);
        });
        assert_eq!(e_down_large.type_, sys::CUgraphDependencyType::CU_GRAPH_DEPENDENCY_TYPE_DEFAULT as u8);
    }
}

/// With `CUDA_DISABLE_PTX_JIT=1` and a cold JIT cache, Rust's `ZeroKernels::try_load` and `PlanRun::instantiate`
/// fall back cleanly to `cuMemsetD8Async` (remembering the fallback per context) and zero small buffers in both
/// eager launch and `CapturedPlan::replay`, without breaking plans that previously worked on `main`.
#[test]
fn small_memset_falls_back_to_cu_memset_when_ptx_jit_disabled() {
    use std::process::Command;
    use tilefish::{Arch, Manifest, ZeroKernels};

    const CHILD_ENV: &str = "TILEFISH_TEST_NO_JIT_CHILD";
    if std::env::var(CHILD_ENV).ok().as_deref() != Some("1") {
        // Check whether device 0 is in Exclusive_Process compute mode without activating a CUDA context.
        // SAFETY: `cuInit` + `cuDeviceGet` + `cuDeviceGetAttribute` do not create a CUDA context.
        let exclusive = unsafe {
            let mut mode = 0i32;
            let mut dev = 0i32;
            sys::cuInit(0) == sys::CUresult::CUDA_SUCCESS
                && sys::cuDeviceGet(&mut dev, 0) == sys::CUresult::CUDA_SUCCESS
                && sys::cuDeviceGetAttribute(&mut mode, sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_MODE, dev)
                    == sys::CUresult::CUDA_SUCCESS
                && mode == sys::CUcomputemode::CU_COMPUTEMODE_EXCLUSIVE_PROCESS as i32
        };
        if exclusive {
            // Only skip if this parent test process already holds an active primary context.
            // SAFETY: checking primary ctx state does not activate it.
            let active = unsafe {
                let mut dev = 0i32;
                let mut flags = 0u32;
                let mut act = 0i32;
                sys::cuDeviceGet(&mut dev, 0) == sys::CUresult::CUDA_SUCCESS
                    && sys::cuDevicePrimaryCtxGetState(dev, &mut flags, &mut act) == sys::CUresult::CUDA_SUCCESS
                    && act != 0
            };
            if active {
                eprintln!("skipping subprocess no-JIT test: GPU is in Exclusive_Process mode with active parent ctx");
                return;
            }
        }
        let cache_dir = std::env::temp_dir().join(format!("tilefish-nojit-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache_dir);
        std::fs::create_dir_all(&cache_dir).unwrap();
        let exe = std::env::current_exe().expect("current_exe");
        let output = Command::new(exe)
            .args(["--exact", "small_memset_falls_back_to_cu_memset_when_ptx_jit_disabled", "--nocapture"])
            .env(CHILD_ENV, "1")
            .env("CUDA_DISABLE_PTX_JIT", "1")
            .env("CUDA_CACHE_DISABLE", "1")
            .env("CUDA_CACHE_PATH", &cache_dir)
            .output()
            .expect("spawn no-JIT child");
        let _ = std::fs::remove_dir_all(&cache_dir);
        assert!(
            output.status.success(),
            "no-JIT child failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        return;
    }

    let gpu = Gpu::new();
    // 1. Confirm PTX JIT is genuinely disabled in this child process: direct `load()` fails with JIT disabled.
    let err = ZeroKernels::load(&gpu.ctx).expect_err("direct ZeroKernels::load must fail under CUDA_DISABLE_PTX_JIT=1");
    assert!(
        matches!(err, Error::Driver { source, .. } if source.0 == sys::CUresult::CUDA_ERROR_JIT_COMPILATION_DISABLED),
        "expected CUDA_ERROR_JIT_COMPILATION_DISABLED, got {err:?}",
    );

    // 2. `try_load()` falls back cleanly (`Ok(None)`) and caches the fallback for this context.
    assert!(ZeroKernels::try_load(&gpu.ctx).expect("try_load first call").is_none());
    assert!(ZeroKernels::try_load(&gpu.ctx).expect("try_load cached fallback").is_none());

    // 3. A real LaunchPlan with a 2048-byte (<= 1 MiB) memset step instantiates, launches, and captures/replays cleanly.
    let arch = Arch::of_context(&gpu.ctx).unwrap().to_string();
    let work = std::env::temp_dir().join(format!("tilefish-nojit-plan-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).unwrap();

    let manifest_json = serde_json::json!({
        "schema": 3,
        "tilefish": "0.0.23",
        "kernels": [],
        "library": [],
    });
    std::fs::write(work.join("manifest.json"), serde_json::to_string_pretty(&manifest_json).unwrap()).unwrap();
    let manifest = Manifest::load(&work, Pin::TrustDirectory).expect("load empty manifest");

    let mut plan_doc = serde_json::json!({
        "schema": "tilefish.plan.v1",
        "tilefish": "0.0.23",
        "graph": "zero_only",
        "arch": arch,
        "manifest_digest": manifest.digest(),
        "dims": {},
        "reuse": false,
        "arena_alignment": 256,
        "arena_bytes": 0,
        "buffers": [
            {"name": "x", "role": "weight", "dtype": "f32", "shape": [512], "offset": null, "bytes": 2048},
            {"name": "out0", "role": "output", "dtype": "f32", "shape": [512], "offset": null, "bytes": 2048}
        ],
        "outputs": ["out0"],
        "buckets": [
            {
                "values": {},
                "steps": [
                    {"kind": "memset", "args": [{"name": "dst", "binding": "out0"}]}
                ]
            }
        ]
    });
    let digest = plan_digest(&plan_doc);
    plan_doc["plan_digest"] = Value::String(digest.clone());
    std::fs::write(work.join("plan.json"), serde_json::to_string_pretty(&plan_doc).unwrap()).unwrap();

    let plan = LaunchPlan::load(&work, Pin::Digest(&digest)).expect("load small-memset plan");
    let run = plan.instantiate_all(&gpu.stream).expect("instantiate small-memset plan under CUDA_DISABLE_PTX_JIT=1");

    let x_slice = gpu.stream.alloc_zeros::<u8>(2048).unwrap();
    let mut out_slice = gpu.stream.alloc_zeros::<u8>(2048).unwrap();
    let shape = [512usize];

    // Eager launch zeroes a 0x5A-filled buffer.
    let fill = vec![0x5Au8; 2048];
    gpu.stream.memcpy_htod(&fill, &mut out_slice).unwrap();
    let x_ref = TensorRef::<F32>::from_cuda(&x_slice, &shape).unwrap();
    let out_mut = TensorMut::<F32>::from_cuda(&mut out_slice, &shape).unwrap();
    run.launch(&gpu.stream, &mut [("x", x_ref.into_arg()), ("out0", out_mut.into_arg())], &[])
        .expect("launch small-memset plan with cuMemsetD8Async fallback");
    let got = gpu.stream.clone_dtoh(&out_slice).unwrap();
    assert!(got.iter().all(|&b| b == 0), "eager fallback launch did not zero output");

    // Capture and replay also zeroes after refilling with 0x5A.
    let x_ref2 = TensorRef::<F32>::from_cuda(&x_slice, &shape).unwrap();
    let out_mut2 = TensorMut::<F32>::from_cuda(&mut out_slice, &shape).unwrap();
    let mut cap = run
        .capture(&gpu.stream, vec![("x", x_ref2.into_arg()), ("out0", out_mut2.into_arg())], &[])
        .expect("capture small-memset plan with cuMemsetD8Async fallback");
    gpu.stream.memcpy_htod(&fill, &mut cap.external_mut("out0").unwrap()).unwrap();
    cap.replay(&gpu.stream).expect("replay small-memset plan with cuMemsetD8Async fallback");
    let got_cap = gpu.stream.clone_dtoh(&cap.external("out0").unwrap()).unwrap();
    assert!(got_cap.iter().all(|&b| b == 0), "captured fallback replay did not zero output");
    drop(cap);
    drop(run);
    assert!(ZeroKernels::unload_deferred() >= 1, "expected deferred partial zero library to unload cleanly");
    assert_eq!(ZeroKernels::deferred_unload_count(), 0);

    let _ = std::fs::remove_dir_all(&work);
}

/// With `CUDA_DISABLE_PTX_JIT=1` and a cold JIT cache, if stream A is actively capturing a CUDA graph
/// (`thread_local` or `global`) on this thread and an unwarmed shared-arena `instantiate_all_in` + eager launch on
/// another non-capturing stream B triggers the first PTX JIT fallback, unloading the partially loaded `CUlibrary`
/// must be deferred so stream A's capture is never invalidated.
#[test]
fn small_memset_fallback_on_capturing_thread_does_not_invalidate_capture() {
    use std::process::Command;
    use tilefish::{Arch, Manifest, SharedArena, ZeroKernels};

    const MODE_ENV: &str = "TILEFISH_TEST_NO_JIT_CAPTURE_MODE";
    let Some(mode_name) = std::env::var(MODE_ENV).ok() else {
        // Check whether device 0 is in Exclusive_Process compute mode without activating a CUDA context.
        // SAFETY: `cuInit` + `cuDeviceGet` + `cuDeviceGetAttribute` do not create a CUDA context.
        let exclusive = unsafe {
            let mut mode = 0i32;
            let mut dev = 0i32;
            sys::cuInit(0) == sys::CUresult::CUDA_SUCCESS
                && sys::cuDeviceGet(&mut dev, 0) == sys::CUresult::CUDA_SUCCESS
                && sys::cuDeviceGetAttribute(&mut mode, sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_MODE, dev)
                    == sys::CUresult::CUDA_SUCCESS
                && mode == sys::CUcomputemode::CU_COMPUTEMODE_EXCLUSIVE_PROCESS as i32
        };
        if exclusive {
            // SAFETY: checking primary ctx state does not activate it.
            let active = unsafe {
                let mut dev = 0i32;
                let mut flags = 0u32;
                let mut act = 0i32;
                sys::cuDeviceGet(&mut dev, 0) == sys::CUresult::CUDA_SUCCESS
                    && sys::cuDevicePrimaryCtxGetState(dev, &mut flags, &mut act) == sys::CUresult::CUDA_SUCCESS
                    && act != 0
            };
            if active {
                eprintln!(
                    "skipping subprocess no-JIT capture test: GPU is in Exclusive_Process mode with active parent ctx"
                );
                return;
            }
        }
        let exe = std::env::current_exe().expect("current_exe");
        for cap_mode in ["thread_local", "global"] {
            let cache_dir =
                std::env::temp_dir().join(format!("tilefish-nojit-cap-cache-{}-{cap_mode}", std::process::id()));
            let _ = std::fs::remove_dir_all(&cache_dir);
            std::fs::create_dir_all(&cache_dir).unwrap();
            let output = Command::new(&exe)
                .args([
                    "--exact",
                    "small_memset_fallback_on_capturing_thread_does_not_invalidate_capture",
                    "--nocapture",
                ])
                .env(MODE_ENV, cap_mode)
                .env("CUDA_DISABLE_PTX_JIT", "1")
                .env("CUDA_CACHE_DISABLE", "1")
                .env("CUDA_CACHE_PATH", &cache_dir)
                .output()
                .expect("spawn no-JIT capture child");
            let _ = std::fs::remove_dir_all(&cache_dir);
            assert!(
                output.status.success(),
                "no-JIT capture child ({cap_mode}) failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
        }
        return;
    };

    let capture_mode = match mode_name.as_str() {
        "thread_local" => sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        "global" => sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_GLOBAL,
        other => panic!("unexpected capture mode {other:?}"),
    };

    let gpu = Gpu::new();
    let cap_stream = gpu.ctx.new_stream().unwrap();
    let other_stream = gpu.ctx.new_stream().unwrap();

    // Build a minimal 2048-byte (<= 1 MiB) small-memset plan and a SharedArena BEFORE capture starts.
    let arch = Arch::of_context(&gpu.ctx).unwrap().to_string();
    let work = std::env::temp_dir().join(format!("tilefish-nojit-cap-plan-{}-{mode_name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).unwrap();

    let manifest_json = serde_json::json!({
        "schema": 3,
        "tilefish": "0.0.23",
        "kernels": [],
        "library": [],
    });
    std::fs::write(work.join("manifest.json"), serde_json::to_string_pretty(&manifest_json).unwrap()).unwrap();
    let manifest = Manifest::load(&work, Pin::TrustDirectory).expect("load empty manifest");

    let mut plan_doc = serde_json::json!({
        "schema": "tilefish.plan.v1",
        "tilefish": "0.0.23",
        "graph": "zero_only_shared",
        "arch": arch,
        "manifest_digest": manifest.digest(),
        "dims": {},
        "reuse": false,
        "arena_alignment": 256,
        "arena_bytes": 0,
        "buffers": [
            {"name": "x", "role": "weight", "dtype": "f32", "shape": [512], "offset": null, "bytes": 2048},
            {"name": "out0", "role": "output", "dtype": "f32", "shape": [512], "offset": null, "bytes": 2048}
        ],
        "outputs": ["out0"],
        "buckets": [
            {
                "values": {},
                "steps": [
                    {"kind": "memset", "args": [{"name": "dst", "binding": "out0"}]}
                ]
            }
        ]
    });
    let digest = plan_digest(&plan_doc);
    plan_doc["plan_digest"] = Value::String(digest.clone());
    std::fs::write(work.join("plan.json"), serde_json::to_string_pretty(&plan_doc).unwrap()).unwrap();

    let plan = LaunchPlan::load(&work, Pin::Digest(&digest)).expect("load small-memset plan");
    let shared = SharedArena::new(&other_stream, &[&plan]).expect("create shared arena");

    let fill = vec![0x5Au8; 2048];
    let x_slice = other_stream.alloc_zeros::<u8>(2048).unwrap();
    let mut buf_a = cap_stream.alloc_zeros::<u8>(2048).unwrap();
    let mut buf_b = other_stream.alloc_zeros::<u8>(2048).unwrap();
    cap_stream.memcpy_htod(&fill, &mut buf_a).unwrap();
    other_stream.memcpy_htod(&fill, &mut buf_b).unwrap();
    cap_stream.synchronize().unwrap();
    other_stream.synchronize().unwrap();
    assert_eq!(ZeroKernels::deferred_unload_count(), 0);

    // Resolve `buf_a`'s raw device pointer before capture so cudarc's event tracking does not record a
    // wait on an external pre-capture event inside stream A's capture.
    let ptr_a = {
        let (p, _guard) = buf_a.device_ptr(&cap_stream);
        p
    };
    cap_stream.synchronize().unwrap();

    // Begin CUDA graph capture on stream A (cap_stream).
    cap_stream.begin_capture(capture_mode).expect("begin_capture on stream A");
    gpu.ctx.bind_to_thread().unwrap();
    // SAFETY: `buf_a` is a live 2048-byte device buffer on `gpu.ctx` and `cap_stream` is live.
    unsafe { cudarc::driver::result::memset_d8_async(ptr_a, 0, 2048, cap_stream.cu_stream()) }
        .expect("captured memset on stream A");

    // While stream A is actively capturing on this thread, instantiate the unwarmed small-memset plan in the
    // shared arena (triggering the FIRST ZeroKernels::try_load PTX JIT fallback!) and launch eagerly on stream B.
    let run =
        plan.instantiate_all_in(&shared).expect("instantiate_all_in during capture on another stream must not fail");
    assert_eq!(
        ZeroKernels::deferred_unload_count(),
        1,
        "partial zero CUlibrary unload must be deferred during capture ({mode_name})"
    );
    let shape = [512usize];
    let x_ref = TensorRef::<F32>::from_cuda(&x_slice, &shape).unwrap();
    let out_b_mut = TensorMut::<F32>::from_cuda(&mut buf_b, &shape).unwrap();
    run.launch(&other_stream, &mut [("x", x_ref.into_arg()), ("out0", out_b_mut.into_arg())], &[])
        .expect("eager launch on non-capturing stream B while stream A captures");

    assert_eq!(
        cap_stream.capture_status().unwrap(),
        sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE,
        "stream A capture must stay ACTIVE ({mode_name})"
    );
    let graph = cap_stream
        .end_capture(sys::CUgraphInstantiate_flags(0))
        .expect("end_capture on stream A must succeed after cross-stream fallback")
        .expect("captured graph on stream A");

    // Verify stream B's eager fallback zeroed buf_b.
    other_stream.synchronize().unwrap();
    let got_b = other_stream.clone_dtoh(&buf_b).unwrap();
    assert!(got_b.iter().all(|&b| b == 0), "eager stream B fallback did not zero buf_b ({mode_name})");

    // Verify stream A's captured graph replays and zeroes buf_a.
    cap_stream.memcpy_htod(&fill, &mut buf_a).unwrap();
    cap_stream.synchronize().unwrap();
    graph.launch().expect("replay captured graph on stream A");
    cap_stream.synchronize().unwrap();
    let got_a = cap_stream.clone_dtoh(&buf_a).unwrap();
    assert!(got_a.iter().all(|&b| b == 0), "captured stream A graph did not zero buf_a ({mode_name})");

    // Outside capture, explicit unload_deferred drains the deferred handle cleanly.
    drop(graph);
    drop(run);
    drop(shared);
    assert_eq!(ZeroKernels::unload_deferred(), 1, "unload_deferred must unload the deferred CUlibrary ({mode_name})");
    assert_eq!(ZeroKernels::deferred_unload_count(), 0);

    let _ = std::fs::remove_dir_all(&work);
}
