use std::fs;

use tilefish::{Bf16, CudaContext, LaunchPlan, Pin, TensorMut, TensorRef};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let pin = std::env::args().nth(1).ok_or("usage: host <plan digest>")?;
    let ctx = CudaContext::new(0)?;
    let stream = ctx.new_stream()?;

    // verify build/ against the pin, load its binaries, allocate its arena
    let plan = LaunchPlan::load("build/", Pin::Digest(&pin))?;
    let run = plan.instantiate_all(&stream)?;

    // the weights, bound once
    let w_norm = stream.clone_htod(&fs::read("data/w_norm.bin")?)?;
    let w = stream.clone_htod(&fs::read("data/w.bin")?)?;
    let b = stream.clone_htod(&fs::read("data/b.bin")?)?;
    let model = run.bind_weights(vec![
        ("w_norm", TensorRef::<Bf16>::from_cuda(&w_norm, &[512])?.into_arg()),
        ("w", TensorRef::<Bf16>::from_cuda(&w, &[512, 512])?.into_arg()),
        ("b", TensorRef::<Bf16>::from_cuda(&b, &[512])?.into_arg()),
    ])?;

    // one forward step: 64 tokens, the bucket T = 64
    let x = stream.clone_htod(&fs::read("data/x.bin")?)?;
    let mut y = stream.alloc_zeros::<u8>(64 * 512 * 2)?;
    model.launch(
        &stream,
        &mut [
            ("x", TensorRef::<Bf16>::from_cuda(&x, &[64, 512])?.into_arg()),
            ("out0", TensorMut::<Bf16>::from_cuda(&mut y, &[64, 512])?.into_arg()),
        ],
        &[],
    )?;
    fs::write("data/y_rust.bin", stream.clone_dtoh(&y)?)?;
    println!("wrote data/y_rust.bin");
    Ok(())
}
