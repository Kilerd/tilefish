//! Real-GPU regression tests for concurrent multi-`GreenContext` cuDNN convolution cold-start,
//! asymmetric SM partitions (including MIG devices), and concurrent `Conv::launch` bit-exactness.
//!
//! Run on an NVIDIA GPU (CUDA 12.4+ driver and cuDNN 9.x) with:
//! ```text
//! cargo test -p tilefish --test gpu_green_conv_concurrent -- --ignored --nocapture
//! ```

use std::sync::{Arc, Barrier};
use std::thread;

use cudarc::driver::CudaContext;
use serde_json::{Value, json};
use tilefish::{
    Arch, Conv, ConvLayout, ConvMath, ConvPin, ConvProblem, DType, GreenContext, Manifest, Pin, TensorMut, TensorRef,
    U8, canary_digest, canary_operands, cudnn_version, driver_available, elf::sha256_hex,
};

fn build_problem(length: u64) -> ConvProblem {
    ConvProblem {
        dtype: DType::F16,
        layout: ConvLayout::Nhwc,
        n: 1,
        c: 64,
        k: 64,
        groups: 1,
        input: vec![length],
        filter: vec![7],
        stride: vec![1],
        padding: vec![6],
        dilation: vec![1],
        math: ConvMath::TensorOp,
        alignment: 16,
    }
    .checked()
    .expect("valid f16 NHWC 1D conv problem")
}

fn conv_entry_json(
    op: &str,
    length: u64,
    arch: &str,
    sm_count: u64,
    cudnn_ver: u64,
    pin: &ConvPin,
    canary: Option<(u64, &str)>,
) -> Value {
    let problem = build_problem(length);
    let out_len = problem.output()[0];
    let stem = format!("{op}.T{length}");
    let (choice, pin_json) = match pin {
        ConvPin::Legacy { algo } => ("v7", json!({"api": "legacy", "algo": algo})),
        ConvPin::Backend { engine, knobs } => (
            "instant",
            json!({
                "api": "backend",
                "engine": engine,
                "knobs": knobs.iter().map(|(t, v)| json!([t, v])).collect::<Vec<_>>(),
            }),
        ),
    };
    let mut entry = json!({
        "stem": stem,
        "op": op,
        "arch": arch,
        "impl": "cudnn.conv_fwd",
        "abi": {
            "params": [
                {"index": 0, "name": "x", "kind": "pointer", "dtype": "f16", "access": "in", "shape": [1, "T", 64]},
                {"index": 1, "name": "w", "kind": "pointer", "dtype": "f16", "access": "in", "shape": [64, 7, 64]},
                {"index": 2, "name": "out", "kind": "pointer", "dtype": "f16", "access": "out", "shape": [1, format!("T + {}", out_len - length), 64]},
            ]
        },
        "buckets": {"T": length},
        "dims": {"T": {"bucket": length, "buckets": [length]}},
        "preconditions": [
            {"kind": "pointer_alignment", "arg": "x", "index": 0, "bytes": 16},
            {"kind": "pointer_alignment", "arg": "w", "index": 1, "bytes": 16},
            {"kind": "pointer_alignment", "arg": "out", "index": 2, "bytes": 16},
            {"kind": "static_size", "arg": "x", "index": 0, "axis": 0, "value": 1},
            {"kind": "static_size", "arg": "x", "index": 0, "axis": 2, "value": 64},
            {"kind": "static_size", "arg": "w", "index": 1, "axis": 0, "value": 64},
            {"kind": "static_size", "arg": "w", "index": 1, "axis": 1, "value": 7},
            {"kind": "static_size", "arg": "w", "index": 1, "axis": 2, "value": 64},
            {"kind": "static_size", "arg": "out", "index": 2, "axis": 0, "value": 1},
            {"kind": "static_size", "arg": "out", "index": 2, "axis": 2, "value": 64},
            {"kind": "bucket", "dim": "T", "value": length, "buckets": [length]},
        ],
        "dtypes": {"x": "f16", "w": "f16", "y": "f16"},
        "compute_type": "CUDNN_DATA_FLOAT",
        "math": "tensor_op",
        "layout": "NHWC",
        "n": 1,
        "c": 64,
        "k": 64,
        "groups": 1,
        "input": [length],
        "filter": [7],
        "output": [out_len],
        "stride": [1],
        "padding": [6],
        "dilation": [1],
        "alignment": 16,
        "workspace_bytes": 67_108_864u64,
        "choice": choice,
        "pin": pin_json,
        "cudnn_version": cudnn_ver,
        "sm_count": sm_count,
        "declaration_digest": sha256_hex(format!("{stem}:{arch}:{cudnn_ver}:{sm_count}").as_bytes()),
    });
    if let Some((seed, digest)) = canary {
        entry["canary"] = json!({"seed": seed, "y_digest": digest});
    }
    entry
}

fn manifest_from_entries(entries: Vec<Value>) -> Manifest {
    let doc = json!({"schema": 3, "kernels": [], "library": entries});
    Manifest::from_embedded(doc.to_string().as_bytes(), &[], Pin::TrustDirectory)
        .expect("embedded conv manifest parses cleanly")
}

/// Run `conv` once on a fresh stream with the given host byte slices and return the `canary_digest` of `y`.
fn eval_conv_digest(conv: &Conv, x_bytes: &[u8], w_bytes: &[u8]) -> String {
    let ctx = conv.context();
    let stream = ctx.new_stream().expect("new_stream");
    let x_d = stream.clone_htod(x_bytes).expect("htod x");
    let w_d = stream.clone_htod(w_bytes).expect("htod w");
    let y_shape: Vec<usize> = conv.problem().tilefish_shape("y").iter().map(|&d| d as usize).collect();
    let x_shape: Vec<usize> = conv.problem().tilefish_shape("x").iter().map(|&d| d as usize).collect();
    let w_shape: Vec<usize> = conv.problem().tilefish_shape("w").iter().map(|&d| d as usize).collect();
    let y_elems: usize = y_shape.iter().product();
    let mut y_d = stream.alloc_zeros::<u8>(y_elems * DType::F16.size()).expect("alloc y");
    let mut ws_d = conv.alloc_workspace(&stream).expect("alloc workspace");
    let ws_shape = [ws_d.len()];
    let mut args = [
        TensorRef::<tilefish::F16>::from_cuda(&x_d, &x_shape).expect("x arg").into_arg(),
        TensorRef::<tilefish::F16>::from_cuda(&w_d, &w_shape).expect("w arg").into_arg(),
        TensorMut::<tilefish::F16>::from_cuda(&mut y_d, &y_shape).expect("y arg").into_arg(),
        TensorMut::<U8>::from_cuda(&mut ws_d, &ws_shape).expect("ws arg").into_arg(),
    ];
    conv.launch(&stream, &mut args).expect("conv.launch");
    let y_host = stream.clone_dtoh(&y_d).expect("dtoh y");
    canary_digest(&y_host)
}

/// Probe which backend cuDNN pins finalize on this GPU, prioritizing the Blackwell `sm_103` engine 73 pin.
fn discover_pins(ctx: &Arc<CudaContext>, arch: Arch, sm_count: u64, cudnn_ver: u64, length: u64) -> Vec<ConvPin> {
    let candidates = vec![
        ConvPin::Backend {
            engine: 73,
            knobs: vec![(13, 3), (17, 1), (27, 2), (28, 1), (37, 1), (38, 0), (40, 4), (41, 2)],
        },
        ConvPin::Backend { engine: 0, knobs: vec![] },
        ConvPin::Backend { engine: 1, knobs: vec![] },
        ConvPin::Backend { engine: 2, knobs: vec![] },
        ConvPin::Legacy { algo: 1 },
    ];
    let arch_str = arch.to_string();
    let mut accepted = Vec::new();
    let mut found_backend = false;
    for pin in candidates {
        if matches!(pin, ConvPin::Backend { .. }) && found_backend {
            continue;
        }
        let m = manifest_from_entries(vec![conv_entry_json("probe_conv", length, &arch_str, sm_count, cudnn_ver, &pin, None)]);
        if m.conv(ctx, "probe_conv", &[("T", length)], arch).is_ok() {
            if matches!(pin, ConvPin::Backend { .. }) {
                found_backend = true;
            }
            accepted.push(pin);
        }
    }
    assert!(
        accepted.iter().any(|p| matches!(p, ConvPin::Backend { .. })),
        "expected at least one backend cuDNN pin to finalize on {arch_str}"
    );
    accepted
}

fn require_gpu_and_cudnn() -> Option<(Arc<CudaContext>, Arch, u64, u64)> {
    if !driver_available() {
        eprintln!("skipping: no NVIDIA CUDA driver available");
        return None;
    }
    let Some(cudnn_ver) = cudnn_version() else {
        eprintln!("skipping: libcudnn not available");
        return None;
    };
    let ctx = CudaContext::new(0).expect("primary CudaContext(0)");
    let arch = Arch::of_context(&ctx).expect("Arch::of_context");
    let sm_count = ctx
        .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        .expect("MULTIPROCESSOR_COUNT") as u64;
    Some((ctx, arch, sm_count, cudnn_ver))
}

/// Regression test for concurrent multi-`GreenContext` cold-start (`preload_library_entries_retained`)
/// with distinct backend and legacy cuDNN pins, verifying 5 consecutive cold-start rounds with zero
/// silent all-zero canary failures and strict per-context compiled-plan isolation.
#[test]
#[ignore = "requires an NVIDIA GPU with CUDA 12.4+ GreenContext and cuDNN 9"]
fn concurrent_green_context_cold_start_and_plan_isolation() {
    let Some((primary, arch, sm_count, cudnn_ver)) = require_gpu_and_cudnn() else {
        return;
    };
    let arch_str = arch.to_string();
    let lengths: &[u64] = &[8_192, 65_536, 262_144, 524_288];
    let pins = discover_pins(&primary, arch, sm_count, cudnn_ver, lengths[3]);
    eprintln!(
        "GPU {arch_str} (total_sms={sm_count}, cudnn={cudnn_ver}): testing pins {pins:?}"
    );

    // Compute exact reference canary digests on the primary context.
    let mut reference_entries = Vec::new();
    for (pi, pin) in pins.iter().enumerate() {
        for &len in lengths {
            let op = format!("conv_p{pi}");
            let probe_m = manifest_from_entries(vec![conv_entry_json(&op, len, &arch_str, sm_count, cudnn_ver, pin, None)]);
            let conv = probe_m.conv(&primary, &op, &[("T", len)], arch).expect("reference conv load");
            let (x_bytes, w_bytes) = canary_operands(conv.problem(), 1);
            let digest = eval_conv_digest(&conv, &x_bytes, &w_bytes);
            assert_ne!(digest, "0".repeat(32), "reference canary digest must be non-zero");
            reference_entries.push((op, len, pin.clone(), digest));
        }
    }

    // Choose split SM count matching MIG (16/30) or half of larger GPUs.
    let split_sms: u32 = if sm_count == 30 { 16 } else { (sm_count as u32 / 2).max(2) };

    // Run 5 consecutive concurrent cold-start rounds with unique canary seeds so PASSED_CONV_CANARIES
    // never short-circuits the concurrent execution stress!
    for round in 0..5u64 {
        let seed = 100 + round;
        let mut entries = Vec::new();
        let mut stems = Vec::new();
        for (op, len, pin, _) in &reference_entries {
            // Recompute reference digest for this round's unique seed on primary context.
            let probe_m = manifest_from_entries(vec![conv_entry_json(op, *len, &arch_str, sm_count, cudnn_ver, pin, None)]);
            let conv = probe_m.conv(&primary, op, &[("T", *len)], arch).expect("seed ref conv");
            let (x_bytes, w_bytes) = canary_operands(conv.problem(), seed);
            let digest = eval_conv_digest(&conv, &x_bytes, &w_bytes);
            entries.push(conv_entry_json(op, *len, &arch_str, sm_count, cudnn_ver, pin, Some((seed, &digest))));
            stems.push(format!("{op}.T{len}"));
        }
        let manifest = Arc::new(manifest_from_entries(entries));
        let g0 = GreenContext::split(0, split_sms).expect("GreenContext 0");
        let g1 = GreenContext::split(0, split_sms).expect("GreenContext 1");
        let ctx0 = Arc::clone(g0.context());
        let ctx1 = Arc::clone(g1.context());
        let bar = Arc::new(Barrier::new(2));

        let m0 = Arc::clone(&manifest);
        let m1 = Arc::clone(&manifest);
        let s0 = stems.clone();
        let s1 = stems.clone();
        let b0 = Arc::clone(&bar);
        let b1 = Arc::clone(&bar);

        let t0 = thread::spawn(move || {
            let refs: Vec<&str> = s0.iter().map(String::as_str).collect();
            b0.wait();
            let preloaded = m0.preload_library_entries_retained(&ctx0, &refs).expect("worker 0 preload");
            let conv = m0.conv(&ctx0, &s0[0], &[], arch).expect("worker 0 conv");
            let conv_again = m0.conv(&ctx0, &s0[0], &[], arch).expect("worker 0 conv repeat");
            assert!(conv.shares_compiled_plan(&conv_again), "same context must share compiled plan");
            assert!(conv.shares_cudnn_handle(&conv_again), "same context must share cudnn handle");
            (preloaded, conv)
        });
        let t1 = thread::spawn(move || {
            let refs: Vec<&str> = s1.iter().map(String::as_str).collect();
            b1.wait();
            let preloaded = m1.preload_library_entries_retained(&ctx1, &refs).expect("worker 1 preload");
            let conv = m1.conv(&ctx1, &s1[0], &[], arch).expect("worker 1 conv");
            (preloaded, conv)
        });

        let (p0, conv0) = t0.join().expect("worker 0 join");
        let (p1, conv1) = t1.join().expect("worker 1 join");
        assert!(
            !conv0.shares_compiled_plan(&conv1),
            "distinct GreenContexts must never share a finalized cuDNN compiled plan"
        );
        assert!(
            !conv0.shares_cudnn_handle(&conv1),
            "distinct GreenContexts must never share a cuDNN handle"
        );
        drop((p0, conv0, p1, conv1, manifest));
        g0.try_destroy().expect("g0 has no remaining refs").expect("destroy g0");
        g1.try_destroy().expect("g1 has no remaining refs").expect("destroy g1");
        eprintln!("round {round}: PASS (2x {split_sms}/{sm_count} SM concurrent cold start)");
    }
}

/// Regression test for asymmetric SM partitions (e.g. primary full SMs + `GreenContext::split_with_remainder`
/// producing two asymmetric slices) plus 100 concurrent `Conv::launch` iterations with distinct per-worker
/// inputs, verifying 100% bit-exact outputs with zero silent zeros and zero cross-worker corruption.
#[test]
#[ignore = "requires an NVIDIA GPU with CUDA 12.4+ GreenContext and cuDNN 9"]
fn asymmetric_green_contexts_concurrent_launch_bit_exact() {
    let Some((primary, arch, sm_count, cudnn_ver)) = require_gpu_and_cudnn() else {
        return;
    };
    let arch_str = arch.to_string();
    let length = 262_144u64;
    let pins = discover_pins(&primary, arch, sm_count, cudnn_ver, length);
    let backend_pin = pins
        .iter()
        .find(|p| matches!(p, ConvPin::Backend { .. }))
        .expect("backend pin discovered")
        .clone();

    let probe_m =
        manifest_from_entries(vec![conv_entry_json("stress_conv", length, &arch_str, sm_count, cudnn_ver, &backend_pin, None)]);
    let ref_conv = probe_m.conv(&primary, "stress_conv", &[("T", length)], arch).expect("ref conv");
    let (x0_bytes, w_bytes) = canary_operands(ref_conv.problem(), 7);
    let (x1_bytes, _) = canary_operands(ref_conv.problem(), 42);
    let ref0 = eval_conv_digest(&ref_conv, &x0_bytes, &w_bytes);
    let ref1 = eval_conv_digest(&ref_conv, &x1_bytes, &w_bytes);
    assert_ne!(ref0, "0".repeat(32));
    assert_ne!(ref1, "0".repeat(32));
    assert_ne!(ref0, ref1, "distinct inputs must yield distinct reference digests");

    let split_sms: u32 = if sm_count == 30 { 16 } else { (sm_count as u32 / 3).max(2) };
    let (g_small, g_rem) = GreenContext::split_with_remainder(0, split_sms).expect("split_with_remainder");
    let (g0, g1_opt) = (g_small, g_rem);
    let (ctx0, ctx1, label1) = match &g1_opt {
        Some(rem) => (
            Arc::clone(g0.context()),
            Arc::clone(rem.context()),
            format!("remainder {}/{} SMs", rem.sm_count(), rem.total_sm_count()),
        ),
        None => (Arc::clone(g0.context()), Arc::clone(&primary), format!("primary {sm_count}/{sm_count} SMs")),
    };
    eprintln!(
        "asymmetric stress: worker0={}/{} SMs vs worker1={label1} on {arch_str}",
        g0.sm_count(),
        g0.total_sm_count()
    );

    let (cx, cw) = canary_operands(ref_conv.problem(), 1);
    let canary_ref = eval_conv_digest(&ref_conv, &cx, &cw);
    let manifest = Arc::new(manifest_from_entries(vec![conv_entry_json(
        "stress_conv",
        length,
        &arch_str,
        sm_count,
        cudnn_ver,
        &backend_pin,
        Some((1, &canary_ref)),
    )]));

    let bar = Arc::new(Barrier::new(2));
    let m0 = Arc::clone(&manifest);
    let m1 = Arc::clone(&manifest);
    let b0 = Arc::clone(&bar);
    let b1 = Arc::clone(&bar);
    let w0_bytes = w_bytes.clone();
    let w1_bytes = w_bytes;

    let run_worker = move |wid: usize,
                           ctx: Arc<CudaContext>,
                           m: Arc<Manifest>,
                           b: Arc<Barrier>,
                           xb: Vec<u8>,
                           wb: Vec<u8>,
                           expected: String| {
        b.wait();
        let conv = m.conv(&ctx, "stress_conv", &[("T", length)], arch).expect("worker conv load");
        let stream = ctx.new_stream().expect("worker stream");
        let x_d = stream.clone_htod(&xb).expect("htod x");
        let w_d = stream.clone_htod(&wb).expect("htod w");
        let x_shape: Vec<usize> = conv.problem().tilefish_shape("x").iter().map(|&d| d as usize).collect();
        let w_shape: Vec<usize> = conv.problem().tilefish_shape("w").iter().map(|&d| d as usize).collect();
        let y_shape: Vec<usize> = conv.problem().tilefish_shape("y").iter().map(|&d| d as usize).collect();
        let y_bytes = y_shape.iter().product::<usize>() * DType::F16.size();
        let mut y_d = stream.alloc_zeros::<u8>(y_bytes).expect("alloc y");
        let mut ws_d = conv.alloc_workspace(&stream).expect("alloc ws");
        let ws_shape = [ws_d.len()];
        for iter in 0..100usize {
            stream.memset_zeros(&mut y_d).expect("zero y");
            b.wait();
            let mut args = [
                TensorRef::<tilefish::F16>::from_cuda(&x_d, &x_shape).expect("x").into_arg(),
                TensorRef::<tilefish::F16>::from_cuda(&w_d, &w_shape).expect("w").into_arg(),
                TensorMut::<tilefish::F16>::from_cuda(&mut y_d, &y_shape).expect("y").into_arg(),
                TensorMut::<U8>::from_cuda(&mut ws_d, &ws_shape).expect("ws").into_arg(),
            ];
            conv.launch(&stream, &mut args).expect("conv.launch");
            let y_host = stream.clone_dtoh(&y_d).expect("dtoh y");
            let got = canary_digest(&y_host);
            assert_eq!(
                got, expected,
                "worker {wid} iter {iter}: silent data corruption or mismatch (got {got}, expected {expected})"
            );
        }
        drop((x_d, w_d, y_d, ws_d, stream, conv));
    };

    let t0 = thread::spawn(move || run_worker(0, ctx0, m0, b0, x0_bytes, w0_bytes, ref0));
    let t1 = thread::spawn(move || run_worker(1, ctx1, m1, b1, x1_bytes, w1_bytes, ref1));
    t0.join().expect("worker 0");
    t1.join().expect("worker 1");

    drop(manifest);
    if let Some(rem) = g1_opt {
        rem.try_destroy().expect("rem has no remaining refs").expect("destroy remainder green ctx");
    }
    g0.try_destroy().expect("g0 has no remaining refs").expect("destroy g0 green ctx");
    eprintln!("asymmetric 100-iter concurrent stress: PASS");
}
