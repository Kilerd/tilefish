//! The Rust host of the GPT-2 example (`docs/en/guide/migrate.md`, step 5): load the exported plan with its pin, bind the weights once, run
//! every case `python -m gpt2.export` wrote, and hold the logits to Python's replay byte for byte, from a launch and from a CUDA graph.
//!
//!     cargo run --release --manifest-path gpt2/runner/Cargo.toml -- build/ $(cat build/plan.pin)
use std::path::Path;
use std::time::Instant;

use serde_json::Value;
use tilefish::cudarc::driver::CudaSlice;
use tilefish::{Bf16, CudaContext, Element, F32, I64, LaunchPlan, Pin, TensorArg, TensorMut, TensorRef};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let (dir, pin) = match (args.next(), args.next()) {
        (Some(d), Some(p)) => (d, p),
        _ => return Err("usage: gpt2-runner <export directory> <plan digest>".into()),
    };
    let dir = Path::new(&dir);
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("cases.json"))?)?;
    match doc["dtype"].as_str() {
        Some("bf16") => run::<Bf16>(dir, &pin, &doc),
        Some("f32") => run::<F32>(dir, &pin, &doc),
        other => Err(format!("cases.json: dtype {other:?}").into()),
    }
}

fn run<E: Element>(dir: &Path, pin: &str, doc: &Value) -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.new_stream()?;
    let t0 = Instant::now();
    let plan = LaunchPlan::load(dir.join("plan"), Pin::Digest(pin))?; // every digest checked against the pin
    let run = plan.instantiate_all(&stream)?; // binaries loaded, one arena for every bucket

    // the weights: copied to the device once, bound once
    let shape = |v: &Value| -> Vec<usize> {
        v["shape"].as_array().unwrap().iter().map(|d| d.as_u64().unwrap() as usize).collect()
    };
    let mut weights = Vec::new();
    for w in doc["weights"].as_array().ok_or("cases.json: weights")? {
        let bytes = std::fs::read(dir.join(w["file"].as_str().unwrap()))?;
        weights.push((w["name"].as_str().unwrap().to_owned(), shape(w), stream.clone_htod(&bytes)?));
    }
    let bound = run.bind_weights(
        weights
            .iter()
            .map(|(n, s, slice)| Ok((n.as_str(), TensorRef::<E>::from_cuda(slice, s)?.into_arg())))
            .collect::<tilefish::Result<_>>()?,
    )?;
    stream.synchronize()?;
    println!("loaded, verified and bound in {:.2} s", t0.elapsed().as_secs_f64());

    let vocab = doc["vocab"].as_u64().unwrap() as usize;
    for case in doc["cases"].as_array().ok_or("cases.json: cases")? {
        let tokens = case["tokens"].as_u64().unwrap() as usize;
        let idx = stream.clone_htod(&std::fs::read(dir.join(case["idx"].as_str().unwrap()))?)?;
        let expected = std::fs::read(dir.join(case["logits"].as_str().unwrap()))?;
        let (idx_shape, logits_shape) = ([tokens], [tokens, vocab]);
        let mut logits: CudaSlice<u8> = stream.alloc_zeros(expected.len())?;

        bound.launch(&stream, &mut externals::<E>(&idx, &idx_shape, &mut logits, &logits_shape)?, &[])?; // every step checked first
        let launched = stream.clone_dtoh(&logits)?;
        let t = Instant::now();
        for _ in 0..20 {
            bound.launch(&stream, &mut externals::<E>(&idx, &idx_shape, &mut logits, &logits_shape)?, &[])?;
        }
        stream.synchronize()?;
        let launch_ms = t.elapsed().as_secs_f64() * 1e3 / 20.0;

        let mut graph_out: CudaSlice<u8> = stream.alloc_zeros(expected.len())?;
        let mut graph =
            bound.capture(&stream, externals::<E>(&idx, &idx_shape, &mut graph_out, &logits_shape)?, &[])?; // a CUDA graph
        graph.replay(&stream)?;
        let replayed = stream.clone_dtoh(&graph.external("logits")?)?;
        let t = Instant::now();
        for _ in 0..20 {
            graph.replay(&stream)?;
        }
        stream.synchronize()?;
        let graph_ms = t.elapsed().as_secs_f64() * 1e3 / 20.0;

        let same = |got: &[u8]| if got == expected.as_slice() { "identical" } else { "DIFFERENT" };
        println!(
            "T={tokens}: logits {} to Python's replay (launch), {} (CUDA graph); ms per forward: launch {launch_ms:.3}, graph {graph_ms:.3}",
            same(&launched),
            same(&replayed)
        );
        if launched != expected || replayed != expected {
            return Err(format!("T={tokens}: the logits are not Python's").into());
        }
    }
    Ok(())
}

/// The plan's externals: the token ids and the logits.
fn externals<'a, E: Element>(
    idx: &'a CudaSlice<u8>,
    idx_shape: &'a [usize],
    logits: &'a mut CudaSlice<u8>,
    logits_shape: &'a [usize],
) -> tilefish::Result<Vec<(&'static str, TensorArg<'a>)>> {
    Ok(vec![
        ("idx", TensorRef::<I64>::from_cuda(idx, idx_shape)?.into_arg()),
        ("logits", TensorMut::<E>::from_cuda(logits, logits_shape)?.into_arg()),
    ])
}
