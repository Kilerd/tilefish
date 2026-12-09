//! PyO3 bindings for the `tilefish` Rust host (`tilefish._native`).
//!
//! Exposes a single source of truth to Python for:
//! - Phase 1 (CPU, no GPU needed): strict JSON parsing & canonicalization, ELF64 parsing &
//!   `code_digest`, Manifest / LaunchPlan / PlanSet schema validation and digest computation.
//! - Phase 2 (GPU replay): CUDA contexts, kernels, pinned cuBLASLt GEMMs, pinned cuDNN
//!   convolutions, launch plans, weighted runs, shared arenas, CUDA graph capture/replay,
//!   and probe collection.

mod context;
mod error;
mod json_elf;
mod manifest;
mod plan;
mod plan_exec;
mod tensor;

use pyo3::prelude::*;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Phase 1: JSON, digests, ELF64
    m.add_function(wrap_pyfunction!(json_elf::parse_strict_json, m)?)?;
    m.add_function(wrap_pyfunction!(json_elf::canonical_json, m)?)?;
    m.add_function(wrap_pyfunction!(json_elf::manifest_digest, m)?)?;
    m.add_function(wrap_pyfunction!(json_elf::plan_digest, m)?)?;
    m.add_function(wrap_pyfunction!(json_elf::plan_set_digest, m)?)?;
    m.add_function(wrap_pyfunction!(json_elf::elf_is_debug_section, m)?)?;
    m.add_function(wrap_pyfunction!(json_elf::elf_parse, m)?)?;
    m.add_function(wrap_pyfunction!(json_elf::elf_code_digest, m)?)?;
    m.add_function(wrap_pyfunction!(json_elf::elf_sm, m)?)?;
    m.add_function(wrap_pyfunction!(json_elf::elf_uses_shared, m)?)?;
    m.add_function(wrap_pyfunction!(json_elf::elf_shared_sizes, m)?)?;
    m.add_function(wrap_pyfunction!(json_elf::validate_library_entry, m)?)?;
    m.add_function(wrap_pyfunction!(json_elf::swizzle_scales_128x4, m)?)?;
    m.add_function(wrap_pyfunction!(json_elf::unswizzle_scales_128x4, m)?)?;
    m.add_function(wrap_pyfunction!(json_elf::plan_zero, m)?)?;
    m.add_function(wrap_pyfunction!(json_elf::is_ptx_jit_fallback_code, m)?)?;
    m.add_function(wrap_pyfunction!(json_elf::unload_deferred_zero_kernels, m)?)?;
    m.add_function(wrap_pyfunction!(json_elf::deferred_zero_unload_count, m)?)?;
    m.add("ZERO_KERNEL_MAX_BYTES", tilefish::ZERO_KERNEL_MAX_BYTES)?;

    // Phase 2: CUDA context & library queries
    m.add_function(wrap_pyfunction!(context::driver_available, m)?)?;
    m.add_function(wrap_pyfunction!(context::stream_is_capturing, m)?)?;
    m.add_function(wrap_pyfunction!(context::stream_id, m)?)?;
    m.add_function(wrap_pyfunction!(context::exchange_stream_capture_mode, m)?)?;
    m.add_function(wrap_pyfunction!(context::this_thread_is_capturing, m)?)?;
    m.add_function(wrap_pyfunction!(context::bind_primary_context, m)?)?;
    m.add_function(wrap_pyfunction!(context::synchronize_streams, m)?)?;
    m.add_function(wrap_pyfunction!(context::drain_device, m)?)?;
    m.add_function(wrap_pyfunction!(context::watch_graph, m)?)?;
    m.add_function(wrap_pyfunction!(context::device_info, m)?)?;
    m.add_function(wrap_pyfunction!(context::cublaslt_version, m)?)?;
    m.add_function(wrap_pyfunction!(context::cudnn_version, m)?)?;
    m.add_function(wrap_pyfunction!(context::preload_cuda_lib, m)?)?;
    m.add_function(wrap_pyfunction!(tensor::_tensor_meta, m)?)?;

    // Phase 1 + Phase 2 classes
    m.add_class::<context::NativeContext>()?;
    m.add_class::<context::NativeCudnnHandle>()?;
    m.add_class::<context::NativeCublasLtHandle>()?;
    m.add_class::<context::NativeGraphWatch>()?;
    m.add_class::<context::NativeZeroKernels>()?;
    m.add_class::<context::NativeGreenContext>()?;
    m.add_class::<manifest::NativeManifest>()?;
    m.add_class::<manifest::NativePreloadedEntries>()?;
    m.add_class::<manifest::NativeKernel>()?;
    m.add_class::<manifest::NativeGemm>()?;
    m.add_class::<manifest::NativeConv>()?;
    m.add_class::<manifest::NativeProbeBuffer>()?;
    m.add_class::<plan::NativeLaunchPlan>()?;
    m.add_class::<plan::NativePlanSet>()?;
    m.add_class::<plan::NativeSharedArena>()?;
    m.add_class::<plan::NativeSetRun>()?;
    m.add_class::<plan::NativePlanRun>()?;
    m.add_class::<plan_exec::NativePlanExecutor>()?;
    m.add_class::<plan::NativeWeightedRun>()?;
    m.add_class::<plan::NativeCapturedPlan>()?;

    Ok(())
}
