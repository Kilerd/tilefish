//! cuBLASLt through `cudarc::cublaslt::sys` types and `crate::ffi::dl`'s dynamic loader: what one pinned GEMM needs, as safe items
//! over the `unsafe` calls.
//!
//! cudarc's safe `CudaBlasLT::matmul` always asks the heuristic for an algorithm and cannot take a pinned one, so this crate calls the
//! library the way Python's `_cublaslt.py` does: a matmul descriptor and the matrix layouts of the problem, `cublasLtMatmulAlgoInit` and
//! the configuration and capability attributes (to vet 64 bytes of an algorithm that only the library that made them can judge),
//! `cublasLtMatmulAlgoCheck` and `cublasLtMatmul`. Every `unsafe` call is in this file (and `crate::ffi::dl`), with the reason it is sound
//! beside it; what is decided with the answers (the vetting, the order of the calls) is `crate::gemm`, which has no `unsafe`.
//!
//! On Unix, symbols are resolved through `crate::ffi::dl` (preferring an explicitly preloaded handle, `RTLD_DEFAULT`, or `RTLD_NOLOAD`
//! before touching disk) so a process that already mapped a wheel's `libcublasLt.so.13` never dual-loads a system `libcublasLt.so`.
//! On non-Unix targets, calls delegate to `cudarc::cublaslt::sys`. Every entry point here is behind [`available`], which callers check first.

use std::ffi::c_void;
use std::mem::size_of;

use cudarc::cublaslt::sys;
use cudarc::driver::CudaContext;

use crate::error::{Error, Result};
#[cfg(feature = "cuda-12040")]
use crate::library::ScaleMode;
use crate::library::{GemmEpilogue, GemmForm};
use crate::quant::ScalarFormat;
use crate::tensor::DType;

#[allow(unsafe_code)]
mod raw {
    #[cfg(unix)]
    use std::ffi::c_int;
    use std::ffi::c_void;
    #[cfg(unix)]
    use std::sync::{Mutex, OnceLock};

    use cudarc::cublaslt::sys;

    #[cfg(unix)]
    use crate::ffi::dl::{load_sym, resolve_cublaslt_handle};

    #[cfg(unix)]
    struct Syms {
        get_version: unsafe extern "C" fn() -> usize,
        create: unsafe extern "C" fn(*mut sys::cublasLtHandle_t) -> sys::cublasStatus_t,
        destroy: unsafe extern "C" fn(sys::cublasLtHandle_t) -> sys::cublasStatus_t,
        matmul_algo_init: unsafe extern "C" fn(
            sys::cublasLtHandle_t,
            sys::cublasComputeType_t,
            sys::cudaDataType,
            sys::cudaDataType,
            sys::cudaDataType,
            sys::cudaDataType,
            sys::cudaDataType,
            c_int,
            *mut sys::cublasLtMatmulAlgo_t,
        ) -> sys::cublasStatus_t,
        matmul_algo_config_get_attribute: unsafe extern "C" fn(
            *const sys::cublasLtMatmulAlgo_t,
            sys::cublasLtMatmulAlgoConfigAttributes_t,
            *mut c_void,
            usize,
            *mut usize,
        ) -> sys::cublasStatus_t,
        matmul_algo_config_set_attribute: unsafe extern "C" fn(
            *mut sys::cublasLtMatmulAlgo_t,
            sys::cublasLtMatmulAlgoConfigAttributes_t,
            *const c_void,
            usize,
        ) -> sys::cublasStatus_t,
        matmul_algo_cap_get_attribute: unsafe extern "C" fn(
            *const sys::cublasLtMatmulAlgo_t,
            sys::cublasLtMatmulAlgoCapAttributes_t,
            *mut c_void,
            usize,
            *mut usize,
        ) -> sys::cublasStatus_t,
        matrix_layout_create: unsafe extern "C" fn(
            *mut sys::cublasLtMatrixLayout_t,
            sys::cudaDataType,
            u64,
            u64,
            i64,
        ) -> sys::cublasStatus_t,
        matrix_layout_destroy: unsafe extern "C" fn(sys::cublasLtMatrixLayout_t) -> sys::cublasStatus_t,
        matmul_desc_create: unsafe extern "C" fn(
            *mut sys::cublasLtMatmulDesc_t,
            sys::cublasComputeType_t,
            sys::cudaDataType,
        ) -> sys::cublasStatus_t,
        matmul_desc_set_attribute: unsafe extern "C" fn(
            sys::cublasLtMatmulDesc_t,
            sys::cublasLtMatmulDescAttributes_t,
            *const c_void,
            usize,
        ) -> sys::cublasStatus_t,
        matmul_desc_destroy: unsafe extern "C" fn(sys::cublasLtMatmulDesc_t) -> sys::cublasStatus_t,
        matmul_algo_check: unsafe extern "C" fn(
            sys::cublasLtHandle_t,
            sys::cublasLtMatmulDesc_t,
            sys::cublasLtMatrixLayout_t,
            sys::cublasLtMatrixLayout_t,
            sys::cublasLtMatrixLayout_t,
            sys::cublasLtMatrixLayout_t,
            *const sys::cublasLtMatmulAlgo_t,
            *mut sys::cublasLtMatmulHeuristicResult_t,
        ) -> sys::cublasStatus_t,
        matmul: unsafe extern "C" fn(
            sys::cublasLtHandle_t,
            sys::cublasLtMatmulDesc_t,
            *const c_void,
            *const c_void,
            sys::cublasLtMatrixLayout_t,
            *const c_void,
            sys::cublasLtMatrixLayout_t,
            *const c_void,
            *const c_void,
            sys::cublasLtMatrixLayout_t,
            *mut c_void,
            sys::cublasLtMatrixLayout_t,
            *const sys::cublasLtMatmulAlgo_t,
            *mut c_void,
            usize,
            sys::cudaStream_t,
        ) -> sys::cublasStatus_t,
    }

    #[cfg(unix)]
    static SYMS: OnceLock<Syms> = OnceLock::new();
    #[cfg(unix)]
    static SYMS_INIT: Mutex<()> = Mutex::new(());

    #[cfg(unix)]
    fn resolve() -> Option<Syms> {
        let h = resolve_cublaslt_handle()?;
        Some(Syms {
            get_version: load_sym!(h, c"cublasLtGetVersion", unsafe extern "C" fn() -> usize),
            create: load_sym!(
                h,
                c"cublasLtCreate",
                unsafe extern "C" fn(*mut sys::cublasLtHandle_t) -> sys::cublasStatus_t
            ),
            destroy: load_sym!(
                h,
                c"cublasLtDestroy",
                unsafe extern "C" fn(sys::cublasLtHandle_t) -> sys::cublasStatus_t
            ),
            matmul_algo_init: load_sym!(
                h,
                c"cublasLtMatmulAlgoInit",
                unsafe extern "C" fn(
                    sys::cublasLtHandle_t,
                    sys::cublasComputeType_t,
                    sys::cudaDataType,
                    sys::cudaDataType,
                    sys::cudaDataType,
                    sys::cudaDataType,
                    sys::cudaDataType,
                    c_int,
                    *mut sys::cublasLtMatmulAlgo_t,
                ) -> sys::cublasStatus_t
            ),
            matmul_algo_config_get_attribute: load_sym!(
                h,
                c"cublasLtMatmulAlgoConfigGetAttribute",
                unsafe extern "C" fn(
                    *const sys::cublasLtMatmulAlgo_t,
                    sys::cublasLtMatmulAlgoConfigAttributes_t,
                    *mut c_void,
                    usize,
                    *mut usize,
                ) -> sys::cublasStatus_t
            ),
            matmul_algo_config_set_attribute: load_sym!(
                h,
                c"cublasLtMatmulAlgoConfigSetAttribute",
                unsafe extern "C" fn(
                    *mut sys::cublasLtMatmulAlgo_t,
                    sys::cublasLtMatmulAlgoConfigAttributes_t,
                    *const c_void,
                    usize,
                ) -> sys::cublasStatus_t
            ),
            matmul_algo_cap_get_attribute: load_sym!(
                h,
                c"cublasLtMatmulAlgoCapGetAttribute",
                unsafe extern "C" fn(
                    *const sys::cublasLtMatmulAlgo_t,
                    sys::cublasLtMatmulAlgoCapAttributes_t,
                    *mut c_void,
                    usize,
                    *mut usize,
                ) -> sys::cublasStatus_t
            ),
            matrix_layout_create: load_sym!(
                h,
                c"cublasLtMatrixLayoutCreate",
                unsafe extern "C" fn(
                    *mut sys::cublasLtMatrixLayout_t,
                    sys::cudaDataType,
                    u64,
                    u64,
                    i64,
                ) -> sys::cublasStatus_t
            ),
            matrix_layout_destroy: load_sym!(
                h,
                c"cublasLtMatrixLayoutDestroy",
                unsafe extern "C" fn(sys::cublasLtMatrixLayout_t) -> sys::cublasStatus_t
            ),
            matmul_desc_create: load_sym!(
                h,
                c"cublasLtMatmulDescCreate",
                unsafe extern "C" fn(
                    *mut sys::cublasLtMatmulDesc_t,
                    sys::cublasComputeType_t,
                    sys::cudaDataType,
                ) -> sys::cublasStatus_t
            ),
            matmul_desc_set_attribute: load_sym!(
                h,
                c"cublasLtMatmulDescSetAttribute",
                unsafe extern "C" fn(
                    sys::cublasLtMatmulDesc_t,
                    sys::cublasLtMatmulDescAttributes_t,
                    *const c_void,
                    usize,
                ) -> sys::cublasStatus_t
            ),
            matmul_desc_destroy: load_sym!(
                h,
                c"cublasLtMatmulDescDestroy",
                unsafe extern "C" fn(sys::cublasLtMatmulDesc_t) -> sys::cublasStatus_t
            ),
            matmul_algo_check: load_sym!(
                h,
                c"cublasLtMatmulAlgoCheck",
                unsafe extern "C" fn(
                    sys::cublasLtHandle_t,
                    sys::cublasLtMatmulDesc_t,
                    sys::cublasLtMatrixLayout_t,
                    sys::cublasLtMatrixLayout_t,
                    sys::cublasLtMatrixLayout_t,
                    sys::cublasLtMatrixLayout_t,
                    *const sys::cublasLtMatmulAlgo_t,
                    *mut sys::cublasLtMatmulHeuristicResult_t,
                ) -> sys::cublasStatus_t
            ),
            matmul: load_sym!(
                h,
                c"cublasLtMatmul",
                unsafe extern "C" fn(
                    sys::cublasLtHandle_t,
                    sys::cublasLtMatmulDesc_t,
                    *const c_void,
                    *const c_void,
                    sys::cublasLtMatrixLayout_t,
                    *const c_void,
                    sys::cublasLtMatrixLayout_t,
                    *const c_void,
                    *const c_void,
                    sys::cublasLtMatrixLayout_t,
                    *mut c_void,
                    sys::cublasLtMatrixLayout_t,
                    *const sys::cublasLtMatmulAlgo_t,
                    *mut c_void,
                    usize,
                    sys::cudaStream_t,
                ) -> sys::cublasStatus_t
            ),
        })
    }

    #[cfg(unix)]
    fn syms() -> Option<&'static Syms> {
        if let Some(s) = SYMS.get() {
            return Some(s);
        }
        let _guard = SYMS_INIT.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = SYMS.get() {
            return Some(s);
        }
        let resolved = resolve()?;
        Some(SYMS.get_or_init(|| resolved))
    }

    pub(super) fn available() -> bool {
        #[cfg(unix)]
        {
            syms().is_some()
        }
        #[cfg(not(unix))]
        {
            // SAFETY: `is_culib_present` only tries to open the library by its usual names and calls no function in it.
            unsafe { sys::is_culib_present() }
        }
    }

    pub(super) unsafe fn get_version() -> usize {
        #[cfg(unix)]
        {
            // SAFETY: caller checked `available()`; `get_version` takes no arguments.
            syms().map_or(0, |s| unsafe { (s.get_version)() })
        }
        #[cfg(not(unix))]
        {
            // SAFETY: caller checked `available()`; `cublasLtGetVersion` takes no arguments.
            unsafe { sys::cublasLtGetVersion() }
        }
    }

    pub(super) unsafe fn create(handle: *mut sys::cublasLtHandle_t) -> sys::cublasStatus_t {
        #[cfg(unix)]
        {
            let Some(s) = syms() else {
                return sys::cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
            };
            // SAFETY: caller upholds `cublasLtCreate` preconditions.
            unsafe { (s.create)(handle) }
        }
        #[cfg(not(unix))]
        {
            // SAFETY: caller upholds `cublasLtCreate` preconditions.
            unsafe { sys::cublasLtCreate(handle) }
        }
    }

    pub(super) unsafe fn destroy(handle: sys::cublasLtHandle_t) -> sys::cublasStatus_t {
        #[cfg(unix)]
        {
            let Some(s) = syms() else {
                return sys::cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
            };
            // SAFETY: caller upholds `cublasLtDestroy` preconditions.
            unsafe { (s.destroy)(handle) }
        }
        #[cfg(not(unix))]
        {
            // SAFETY: caller upholds `cublasLtDestroy` preconditions.
            unsafe { sys::cublasLtDestroy(handle) }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn matmul_algo_init(
        handle: sys::cublasLtHandle_t,
        compute_type: sys::cublasComputeType_t,
        scale_type: sys::cudaDataType,
        a_type: sys::cudaDataType,
        b_type: sys::cudaDataType,
        c_type: sys::cudaDataType,
        d_type: sys::cudaDataType,
        algo_id: i32,
        algo: *mut sys::cublasLtMatmulAlgo_t,
    ) -> sys::cublasStatus_t {
        #[cfg(unix)]
        {
            let Some(s) = syms() else {
                return sys::cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
            };
            // SAFETY: caller upholds `cublasLtMatmulAlgoInit` preconditions.
            unsafe {
                (s.matmul_algo_init)(handle, compute_type, scale_type, a_type, b_type, c_type, d_type, algo_id, algo)
            }
        }
        #[cfg(not(unix))]
        {
            // SAFETY: caller upholds `cublasLtMatmulAlgoInit` preconditions.
            unsafe {
                sys::cublasLtMatmulAlgoInit(
                    handle,
                    compute_type,
                    scale_type,
                    a_type,
                    b_type,
                    c_type,
                    d_type,
                    algo_id,
                    algo,
                )
            }
        }
    }

    pub(super) unsafe fn matmul_algo_config_get_attribute(
        algo: *const sys::cublasLtMatmulAlgo_t,
        attr: sys::cublasLtMatmulAlgoConfigAttributes_t,
        buf: *mut c_void,
        size_in_bytes: usize,
        size_written: *mut usize,
    ) -> sys::cublasStatus_t {
        #[cfg(unix)]
        {
            let Some(s) = syms() else {
                return sys::cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
            };
            // SAFETY: caller upholds `cublasLtMatmulAlgoConfigGetAttribute` preconditions.
            unsafe { (s.matmul_algo_config_get_attribute)(algo, attr, buf, size_in_bytes, size_written) }
        }
        #[cfg(not(unix))]
        {
            // SAFETY: caller upholds `cublasLtMatmulAlgoConfigGetAttribute` preconditions.
            unsafe { sys::cublasLtMatmulAlgoConfigGetAttribute(algo, attr, buf, size_in_bytes, size_written) }
        }
    }

    pub(super) unsafe fn matmul_algo_config_set_attribute(
        algo: *mut sys::cublasLtMatmulAlgo_t,
        attr: sys::cublasLtMatmulAlgoConfigAttributes_t,
        buf: *const c_void,
        size_in_bytes: usize,
    ) -> sys::cublasStatus_t {
        #[cfg(unix)]
        {
            let Some(s) = syms() else {
                return sys::cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
            };
            // SAFETY: caller upholds `cublasLtMatmulAlgoConfigSetAttribute` preconditions.
            unsafe { (s.matmul_algo_config_set_attribute)(algo, attr, buf, size_in_bytes) }
        }
        #[cfg(not(unix))]
        {
            // SAFETY: caller upholds `cublasLtMatmulAlgoConfigSetAttribute` preconditions.
            unsafe { sys::cublasLtMatmulAlgoConfigSetAttribute(algo, attr, buf, size_in_bytes) }
        }
    }

    pub(super) unsafe fn matmul_algo_cap_get_attribute(
        algo: *const sys::cublasLtMatmulAlgo_t,
        attr: sys::cublasLtMatmulAlgoCapAttributes_t,
        buf: *mut c_void,
        size_in_bytes: usize,
        size_written: *mut usize,
    ) -> sys::cublasStatus_t {
        #[cfg(unix)]
        {
            let Some(s) = syms() else {
                return sys::cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
            };
            // SAFETY: caller upholds `cublasLtMatmulAlgoCapGetAttribute` preconditions.
            unsafe { (s.matmul_algo_cap_get_attribute)(algo, attr, buf, size_in_bytes, size_written) }
        }
        #[cfg(not(unix))]
        {
            // SAFETY: caller upholds `cublasLtMatmulAlgoCapGetAttribute` preconditions.
            unsafe { sys::cublasLtMatmulAlgoCapGetAttribute(algo, attr, buf, size_in_bytes, size_written) }
        }
    }

    pub(super) unsafe fn matrix_layout_create(
        mat_layout: *mut sys::cublasLtMatrixLayout_t,
        data_type: sys::cudaDataType,
        rows: u64,
        cols: u64,
        ld: i64,
    ) -> sys::cublasStatus_t {
        #[cfg(unix)]
        {
            let Some(s) = syms() else {
                return sys::cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
            };
            // SAFETY: caller upholds `cublasLtMatrixLayoutCreate` preconditions.
            unsafe { (s.matrix_layout_create)(mat_layout, data_type, rows, cols, ld) }
        }
        #[cfg(not(unix))]
        {
            // SAFETY: caller upholds `cublasLtMatrixLayoutCreate` preconditions.
            unsafe { sys::cublasLtMatrixLayoutCreate(mat_layout, data_type, rows, cols, ld) }
        }
    }

    pub(super) unsafe fn matrix_layout_destroy(mat_layout: sys::cublasLtMatrixLayout_t) -> sys::cublasStatus_t {
        #[cfg(unix)]
        {
            let Some(s) = syms() else {
                return sys::cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
            };
            // SAFETY: caller upholds `cublasLtMatrixLayoutDestroy` preconditions.
            unsafe { (s.matrix_layout_destroy)(mat_layout) }
        }
        #[cfg(not(unix))]
        {
            // SAFETY: caller upholds `cublasLtMatrixLayoutDestroy` preconditions.
            unsafe { sys::cublasLtMatrixLayoutDestroy(mat_layout) }
        }
    }

    pub(super) unsafe fn matmul_desc_create(
        matmul_desc: *mut sys::cublasLtMatmulDesc_t,
        compute_type: sys::cublasComputeType_t,
        scale_type: sys::cudaDataType,
    ) -> sys::cublasStatus_t {
        #[cfg(unix)]
        {
            let Some(s) = syms() else {
                return sys::cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
            };
            // SAFETY: caller upholds `cublasLtMatmulDescCreate` preconditions.
            unsafe { (s.matmul_desc_create)(matmul_desc, compute_type, scale_type) }
        }
        #[cfg(not(unix))]
        {
            // SAFETY: caller upholds `cublasLtMatmulDescCreate` preconditions.
            unsafe { sys::cublasLtMatmulDescCreate(matmul_desc, compute_type, scale_type) }
        }
    }

    pub(super) unsafe fn matmul_desc_set_attribute(
        matmul_desc: sys::cublasLtMatmulDesc_t,
        attr: sys::cublasLtMatmulDescAttributes_t,
        buf: *const c_void,
        size_in_bytes: usize,
    ) -> sys::cublasStatus_t {
        #[cfg(unix)]
        {
            let Some(s) = syms() else {
                return sys::cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
            };
            // SAFETY: caller upholds `cublasLtMatmulDescSetAttribute` preconditions.
            unsafe { (s.matmul_desc_set_attribute)(matmul_desc, attr, buf, size_in_bytes) }
        }
        #[cfg(not(unix))]
        {
            // SAFETY: caller upholds `cublasLtMatmulDescSetAttribute` preconditions.
            unsafe { sys::cublasLtMatmulDescSetAttribute(matmul_desc, attr, buf, size_in_bytes) }
        }
    }

    pub(super) unsafe fn matmul_desc_destroy(matmul_desc: sys::cublasLtMatmulDesc_t) -> sys::cublasStatus_t {
        #[cfg(unix)]
        {
            let Some(s) = syms() else {
                return sys::cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
            };
            // SAFETY: caller upholds `cublasLtMatmulDescDestroy` preconditions.
            unsafe { (s.matmul_desc_destroy)(matmul_desc) }
        }
        #[cfg(not(unix))]
        {
            // SAFETY: caller upholds `cublasLtMatmulDescDestroy` preconditions.
            unsafe { sys::cublasLtMatmulDescDestroy(matmul_desc) }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn matmul_algo_check(
        handle: sys::cublasLtHandle_t,
        operation_desc: sys::cublasLtMatmulDesc_t,
        a_desc: sys::cublasLtMatrixLayout_t,
        b_desc: sys::cublasLtMatrixLayout_t,
        c_desc: sys::cublasLtMatrixLayout_t,
        d_desc: sys::cublasLtMatrixLayout_t,
        algo: *const sys::cublasLtMatmulAlgo_t,
        result: *mut sys::cublasLtMatmulHeuristicResult_t,
    ) -> sys::cublasStatus_t {
        #[cfg(unix)]
        {
            let Some(s) = syms() else {
                return sys::cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
            };
            // SAFETY: caller upholds `cublasLtMatmulAlgoCheck` preconditions.
            unsafe { (s.matmul_algo_check)(handle, operation_desc, a_desc, b_desc, c_desc, d_desc, algo, result) }
        }
        #[cfg(not(unix))]
        {
            // SAFETY: caller upholds `cublasLtMatmulAlgoCheck` preconditions.
            unsafe {
                sys::cublasLtMatmulAlgoCheck(handle, operation_desc, a_desc, b_desc, c_desc, d_desc, algo, result)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn matmul(
        handle: sys::cublasLtHandle_t,
        compute_desc: sys::cublasLtMatmulDesc_t,
        alpha: *const c_void,
        a: *const c_void,
        a_desc: sys::cublasLtMatrixLayout_t,
        b: *const c_void,
        b_desc: sys::cublasLtMatrixLayout_t,
        beta: *const c_void,
        c: *const c_void,
        c_desc: sys::cublasLtMatrixLayout_t,
        d: *mut c_void,
        d_desc: sys::cublasLtMatrixLayout_t,
        algo: *const sys::cublasLtMatmulAlgo_t,
        workspace: *mut c_void,
        workspace_size_in_bytes: usize,
        stream: sys::cudaStream_t,
    ) -> sys::cublasStatus_t {
        #[cfg(unix)]
        {
            let Some(s) = syms() else {
                return sys::cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
            };
            // SAFETY: caller upholds `cublasLtMatmul` preconditions.
            unsafe {
                (s.matmul)(
                    handle,
                    compute_desc,
                    alpha,
                    a,
                    a_desc,
                    b,
                    b_desc,
                    beta,
                    c,
                    c_desc,
                    d,
                    d_desc,
                    algo,
                    workspace,
                    workspace_size_in_bytes,
                    stream,
                )
            }
        }
        #[cfg(not(unix))]
        {
            // SAFETY: caller upholds `cublasLtMatmul` preconditions.
            unsafe {
                sys::cublasLtMatmul(
                    handle,
                    compute_desc,
                    alpha,
                    a,
                    a_desc,
                    b,
                    b_desc,
                    beta,
                    c,
                    c_desc,
                    d,
                    d_desc,
                    algo,
                    workspace,
                    workspace_size_in_bytes,
                    stream,
                )
            }
        }
    }
}

const COMPUTE_32F: sys::cublasComputeType_t = sys::cublasComputeType_t::CUBLAS_COMPUTE_32F;
const R_32F: sys::cudaDataType = sys::cudaDataType::CUDA_R_32F;

/// The `cudaDataType_t` of a physical output/bias buffer type (`bf16`, `f16`, `f32`, `e4m3`, `e5m2`).
fn data_type(dtype: DType) -> sys::cudaDataType {
    match dtype {
        DType::F16 => sys::cudaDataType::CUDA_R_16F,
        DType::F32 => sys::cudaDataType::CUDA_R_32F,
        DType::E4m3 => sys::cudaDataType::CUDA_R_8F_E4M3,
        DType::E5m2 => sys::cudaDataType::CUDA_R_8F_E5M2,
        _ => sys::cudaDataType::CUDA_R_16BF,
    }
}

/// The `cudaDataType_t` of a logical operand [`ScalarFormat`] (including FP8 `e4m3`/`e5m2` and CUDA 12.8+ FP4 `e2m1`).
fn format_data_type(fmt: ScalarFormat) -> Result<sys::cudaDataType> {
    if fmt == ScalarFormat::E2M1 {
        #[cfg(not(feature = "cuda-12040"))]
        {
            return Ok(sys::cudaDataType::CUDA_R_4F_E2M1);
        }
        #[cfg(feature = "cuda-12040")]
        {
            return Err(Error::Launch(
                "FP4 (e2m1) cuBLASLt GEMM requires CUDA >= 12.8 (enable feature `cuda-12080` or newer)".to_owned(),
            ));
        }
    }
    Ok(data_type(fmt.storage_dtype))
}

/// Device scale factor addresses for a `cublaslt.scaled_gemm` call (in tilefish operand naming: `a_scale` is tilefish's `a`,
/// `b_scale` is tilefish's `b`; cuBLASLt swaps A/B internally).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ScalePointers {
    pub a_scale: u64,
    pub b_scale: u64,
}
/// `cublasOperation_t`: `CUBLAS_OP_N` and `CUBLAS_OP_T`.
const OP_N: i32 = 0;
const OP_T: i32 = 1;

/// Whether libcublasLt can be loaded on this machine (it is opened and kept open when it is there; nothing in it is called).
pub(crate) fn available() -> bool {
    raw::available()
}

/// `cublasLtGetVersion()`: the version of the library this process has (`120804` for 12.8.4). The caller has checked [`available`].
#[allow(unsafe_code)]
pub(crate) fn version() -> u64 {
    // SAFETY: the function takes no arguments, and the library is there (the caller checked).
    unsafe { raw::get_version() as u64 }
}

/// A cuBLASLt handle, destroyed when it is dropped. It holds no per-call state (the workspace, the descriptors and the pointers are arguments
/// of a call), so one handle serves every launch of a GEMM, from any thread.
#[derive(Debug)]
pub(crate) struct Handle {
    raw: sys::cublasLtHandle_t,
}

// SAFETY: a cuBLASLt handle is not tied to a thread, and the library documents its calls on one handle as thread safe (as cudarc's own
// `CudaBlasLT`, which holds the same raw handle, asserts); this crate's calls on it (`cublasLtMatmul`, `cublasLtMatmulAlgoCheck` and the
// algorithm queries) take everything else as arguments.
#[allow(unsafe_code)]
unsafe impl Send for Handle {}
#[allow(unsafe_code)]
unsafe impl Sync for Handle {}

impl Handle {
    /// A handle for the device of `ctx`, made with that context current on this thread.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub(crate) fn new(ctx: &CudaContext) -> Result<Self> {
        ctx.bind_to_thread().map_err(Error::driver("cuCtxSetCurrent"))?;
        let mut raw: sys::cublasLtHandle_t = std::ptr::null_mut();
        // SAFETY: `raw` is a live local out-pointer that `cublasLtCreate` initializes on success.
        unsafe { raw::create(&mut raw) }.result().map_err(Error::cublas("cublasLtCreate"))?;
        Ok(Self { raw })
    }
}

impl Drop for Handle {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        // SAFETY: `raw` was made by `cublasLtCreate` and is destroyed once, here. A failure is ignored: there is nothing to do about it in a
        // destructor.
        let _ = unsafe { raw::destroy(self.raw) };
    }
}

/// The 64 bytes of a `cublasLtMatmulAlgo_t` (eight `uint64_t`, in memory order, as the host stores them).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Algo(sys::cublasLtMatmulAlgo_t);

impl Algo {
    /// The algorithm of these bytes (little-endian host: the crate refuses to build on another).
    pub(crate) fn from_bytes(bytes: &[u8; 64]) -> Self {
        let mut data = [0u64; 8];
        let (words, _) = bytes.as_chunks::<8>();
        for (word, chunk) in data.iter_mut().zip(words) {
            *word = u64::from_le_bytes(*chunk);
        }
        Self(sys::cublasLtMatmulAlgo_t { data })
    }

    /// The 64 bytes of the algorithm.
    pub(crate) fn to_bytes(self) -> [u8; 64] {
        let mut out = [0u8; 64];
        let (words, _) = out.as_chunks_mut::<8>();
        for (chunk, word) in words.iter_mut().zip(self.0.data) {
            *chunk = word.to_le_bytes();
        }
        out
    }

    /// A fresh algorithm of the library's id `id` for the operand and result types of `form` and an f32 accumulator and scale
    /// (`cublasLtMatmulAlgoInit`): what the library itself would write for that configuration, to compare 64 bytes with.
    #[allow(unsafe_code)]
    pub(crate) fn init(handle: &Handle, id: i32, form: &GemmForm) -> Result<Self> {
        let mut algo = sys::cublasLtMatmulAlgo_t { data: [0; 8] };
        let (ab, cd) = (format_data_type(form.elem)?, data_type(form.out));
        // SAFETY: `handle` is live; `algo` is a live local struct the library fills.
        let status = unsafe { raw::matmul_algo_init(handle.raw, COMPUTE_32F, R_32F, ab, ab, cd, cd, id, &mut algo) };
        status.result().map_err(Error::cublas("cublasLtMatmulAlgoInit"))?;
        Ok(Self(algo))
    }
}

/// What an algorithm is made of (`cublasLtMatmulAlgoConfigGetAttribute`), each field in the integer type the header gives it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AlgoConfig {
    pub id: i32,
    pub tile_id: u32,
    pub splitk_num: i32,
    pub reduction_scheme: u32,
    pub cta_swizzling: u32,
    pub custom_option: u32,
    pub stages_id: u32,
    pub inner_shape_id: u16,
    pub cluster_shape_id: u16,
}

type ConfigAttr = sys::cublasLtMatmulAlgoConfigAttributes_t;

#[allow(unsafe_code)]
fn config_get<T: Copy + Default>(algo: &Algo, attr: ConfigAttr, call: &'static str) -> Result<T> {
    let (mut value, mut written) = (T::default(), 0usize);
    // SAFETY: `algo` is a live algorithm struct; the buffer is the live local `value`, of the `size_of::<T>()` bytes it is told, a plain integer.
    let status = unsafe {
        raw::matmul_algo_config_get_attribute(
            &algo.0,
            attr,
            std::ptr::from_mut(&mut value).cast::<c_void>(),
            size_of::<T>(),
            &mut written,
        )
    };
    status.result().map_err(Error::cublas(call))?;
    Ok(value)
}

#[allow(unsafe_code)]
fn config_set<T: Copy>(algo: &mut Algo, attr: ConfigAttr, value: T, call: &'static str) -> Result<()> {
    // SAFETY: `algo` is a live algorithm struct; the buffer is the live local `value`, of the `size_of::<T>()` bytes it is told, a plain integer.
    let status = unsafe {
        raw::matmul_algo_config_set_attribute(
            &mut algo.0,
            attr,
            std::ptr::from_ref(&value).cast::<c_void>(),
            size_of::<T>(),
        )
    };
    status.result().map_err(Error::cublas(call))
}

impl Algo {
    /// The configuration the bytes read back as.
    pub(crate) fn config(&self) -> Result<AlgoConfig> {
        use sys::cublasLtMatmulAlgoConfigAttributes_t as A;
        const CALL: &str = "cublasLtMatmulAlgoConfigGetAttribute";
        Ok(AlgoConfig {
            id: config_get(self, A::CUBLASLT_ALGO_CONFIG_ID, CALL)?,
            tile_id: config_get(self, A::CUBLASLT_ALGO_CONFIG_TILE_ID, CALL)?,
            splitk_num: config_get(self, A::CUBLASLT_ALGO_CONFIG_SPLITK_NUM, CALL)?,
            reduction_scheme: config_get(self, A::CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CALL)?,
            cta_swizzling: config_get(self, A::CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CALL)?,
            custom_option: config_get(self, A::CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, CALL)?,
            stages_id: config_get(self, A::CUBLASLT_ALGO_CONFIG_STAGES_ID, CALL)?,
            inner_shape_id: config_get(self, A::CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, CALL)?,
            cluster_shape_id: config_get(self, A::CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, CALL)?,
        })
    }

    /// Set every field of `config` but the id on this algorithm (`cublasLtMatmulAlgoConfigSetAttribute`).
    pub(crate) fn set_config(&mut self, config: &AlgoConfig) -> Result<()> {
        use sys::cublasLtMatmulAlgoConfigAttributes_t as A;
        const CALL: &str = "cublasLtMatmulAlgoConfigSetAttribute";
        config_set(self, A::CUBLASLT_ALGO_CONFIG_TILE_ID, config.tile_id, CALL)?;
        config_set(self, A::CUBLASLT_ALGO_CONFIG_SPLITK_NUM, config.splitk_num, CALL)?;
        config_set(self, A::CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, config.reduction_scheme, CALL)?;
        config_set(self, A::CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, config.cta_swizzling, CALL)?;
        config_set(self, A::CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, config.custom_option, CALL)?;
        config_set(self, A::CUBLASLT_ALGO_CONFIG_STAGES_ID, config.stages_id, CALL)?;
        config_set(self, A::CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, config.inner_shape_id, CALL)?;
        config_set(self, A::CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, config.cluster_shape_id, CALL)
    }
}

type CapAttr = sys::cublasLtMatmulAlgoCapAttributes_t;

#[allow(unsafe_code)]
fn cap_get<T: Copy + Default>(algo: &Algo, attr: CapAttr) -> Result<T> {
    let (mut value, mut written) = (T::default(), 0usize);
    // SAFETY: as `config_get`.
    let status = unsafe {
        raw::matmul_algo_cap_get_attribute(
            &algo.0,
            attr,
            std::ptr::from_mut(&mut value).cast::<c_void>(),
            size_of::<T>(),
            &mut written,
        )
    };
    status.result().map_err(Error::cublas("cublasLtMatmulAlgoCapGetAttribute"))?;
    Ok(value)
}

/// A capability that is a list of `u32` (the first call, with no buffer, says how many bytes the list has).
#[allow(unsafe_code)]
fn cap_get_list(algo: &Algo, attr: CapAttr) -> Result<Vec<u32>> {
    const CALL: &str = "cublasLtMatmulAlgoCapGetAttribute";
    let mut written = 0usize;
    // SAFETY: a size query: a null buffer of size 0 is the documented way to ask how many bytes the list has.
    let status = unsafe { raw::matmul_algo_cap_get_attribute(&algo.0, attr, std::ptr::null_mut(), 0, &mut written) };
    status.result().map_err(Error::cublas(CALL))?;
    let mut values = vec![0u32; written / size_of::<u32>()];
    // SAFETY: the buffer is `values`, of exactly the `size_of_val(&values)` bytes it is told.
    let status = unsafe {
        raw::matmul_algo_cap_get_attribute(
            &algo.0,
            attr,
            values.as_mut_ptr().cast::<c_void>(),
            std::mem::size_of_val(values.as_slice()),
            &mut written,
        )
    };
    status.result().map_err(Error::cublas(CALL))?;
    Ok(values)
}

/// What an algorithm can do (`cublasLtMatmulAlgoCapGetAttribute`).
#[derive(Debug, Clone)]
pub(crate) struct Caps {
    pub tile_ids: Vec<u32>,
    pub stages_ids: Vec<u32>,
    pub cta_swizzling: u32,
    pub custom_option_max: i32,
    pub numerical_impl_flags: u64,
    /// The alignment in bytes the algorithm needs of A, B, C and D.
    pub min_alignment: [u32; 4],
}

impl Algo {
    /// The capabilities of this algorithm (its id's: ask a fresh one made by [`Algo::init`]).
    pub(crate) fn caps(&self) -> Result<Caps> {
        use sys::cublasLtMatmulAlgoCapAttributes_t as C;
        Ok(Caps {
            tile_ids: cap_get_list(self, C::CUBLASLT_ALGO_CAP_TILE_IDS)?,
            stages_ids: cap_get_list(self, C::CUBLASLT_ALGO_CAP_STAGES_IDS)?,
            cta_swizzling: cap_get(self, C::CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT)?,
            custom_option_max: cap_get(self, C::CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX)?,
            numerical_impl_flags: cap_get(self, C::CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS)?,
            min_alignment: [
                cap_get(self, C::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES)?,
                cap_get(self, C::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES)?,
                cap_get(self, C::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES)?,
                cap_get(self, C::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES)?,
            ],
        })
    }
}

/// A matrix layout, destroyed when it is dropped.
#[derive(Debug)]
struct Layout(sys::cublasLtMatrixLayout_t);

// SAFETY: a `cublasLtMatrixLayout_t` is a host-side immutable descriptor once created by `cublasLtMatrixLayoutCreate`;
// it is not tied to an OS thread, is never mutated after construction, and is only read by cuBLASLt calls until `Drop`.
#[allow(unsafe_code)]
unsafe impl Send for Layout {}
#[allow(unsafe_code)]
unsafe impl Sync for Layout {}

impl Layout {
    #[allow(unsafe_code)]
    fn create(dtype: sys::cudaDataType, rows: u64, cols: u64, ld: i64) -> Result<Self> {
        let mut raw: sys::cublasLtMatrixLayout_t = std::ptr::null_mut();
        // SAFETY: `raw` is a live local out-pointer initialized on success.
        unsafe { raw::matrix_layout_create(&mut raw, dtype, rows, cols, ld) }
            .result()
            .map_err(Error::cublas("cublasLtMatrixLayoutCreate"))?;
        Ok(Self(raw))
    }

    /// A column-major matrix of `dtype`, `rows` x `cols` with leading dimension `ld`.
    fn new(dtype: DType, rows: u64, cols: u64, ld: i64) -> Result<Self> {
        Self::create(data_type(dtype), rows, cols, ld)
    }

    /// A column-major matrix of logical [`ScalarFormat`] (including FP8 and 4-bit FP4 `E2M1`), `rows` x `cols` in logical elements.
    fn new_format(fmt: ScalarFormat, rows: u64, cols: u64, ld: i64) -> Result<Self> {
        Self::create(format_data_type(fmt)?, rows, cols, ld)
    }
}

impl Drop for Layout {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        if self.0.is_null() {
            return; // a problem whose construction failed before this layout was made
        }
        // SAFETY: made by `cublasLtMatrixLayoutCreate`, destroyed once, here; a failure is ignored in a destructor.
        let _ = unsafe { raw::matrix_layout_destroy(self.0) };
    }
}

/// The descriptors of a GEMM call: the matmul descriptor and the layouts of the two operands and of `D` (`C` is the same).
/// When the descriptor carries no per-call pointers (no bias and no scale pointers), one `Problem` is immutable after construction
/// and may be shared across threads and reused across launches and captures.
///
/// The problem is the one `docs/en/manifest-schema-3.md` (section 9) gives, tilefish's `out[m, n] = a[m, k] @ b[n, k]^T (+ bias[n])` posed to the
/// column-major library as the TN gemm `m_cublas = n`, `n_cublas = m`, `k_cublas = k`: the cuBLAS "A" operand is tilefish's `b` (`transa = T`,
/// a `k x n` column-major matrix with `lda = k`), the "B" operand is tilefish's `a` (`transb = N`, `k x m`, `ldb = k`), and `C` and `D` are
/// tilefish's `out` (`n x m` column-major, `ldc = ldd = n`). For the layouts NN and NT, `b` is `[k, n]`: an `n x k` column-major matrix with
/// `lda = n`, used with `transa = N`; for TT and NT, `a` is `[k, m]`: an `m x k` column-major matrix with `ldb = m`, used with `transb = T`. `a`
/// and `b` have the operand type of the form, `C`, `D` and a bias its result type; the compute type is
/// `CUBLAS_COMPUTE_32F`, the scale type `CUDA_R_32F`. The descriptor's `EPILOGUE` is the entry's ([`GemmEpilogue::cublaslt_value`]: `DEFAULT` for
/// `gemm`, `BIAS` for `gemm_bias`, any of the four for a `cublaslt.matmul`, section 9.5), and an epilogue with a bias has `BIAS_DATA_TYPE` the result
/// type and `BIAS_POINTER` the bias. Python's `describe` and `_Problem` are the reference.
#[derive(Debug)]
pub(crate) struct Problem {
    desc: sys::cublasLtMatmulDesc_t,
    a: Layout,
    b: Layout,
    d: Layout,
}

// SAFETY: `Problem` owns its `cublasLtMatmulDesc_t` and `Layout` handles; none are thread-affine, and `Problem` has no
// mutating methods after `Problem::new` finishes setting attributes. Both `cublasLtMatmulAlgoCheck` and `cublasLtMatmul`
// treat the descriptors as read-only inputs, and `Drop` destroys them only once no references remain.
#[allow(unsafe_code)]
unsafe impl Send for Problem {}
#[allow(unsafe_code)]
unsafe impl Sync for Problem {}

#[allow(unsafe_code)]
fn desc_set<T: Copy>(
    desc: sys::cublasLtMatmulDesc_t,
    attr: sys::cublasLtMatmulDescAttributes_t,
    value: T,
) -> Result<()> {
    // SAFETY: `desc` is a live descriptor (the caller made it and has not destroyed it); the buffer is the live local `value`, of the
    // `size_of::<T>()` bytes it is told, a plain integer or pointer.
    unsafe { raw::matmul_desc_set_attribute(desc, attr, std::ptr::from_ref(&value).cast::<c_void>(), size_of::<T>()) }
        .result()
        .map_err(Error::cublas("cublasLtMatmulDescSetAttribute"))
}

impl Problem {
    /// The problem of sizes `m`, `n`, `k` (tilefish's) of `form` with `epilogue`, `bias` the address of the bias vector of an epilogue that has
    /// one (and only of one), for `sm_count_target` SMs (`CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET`; `None`: unset, the device's count).
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub(crate) fn new(
        m: u64,
        n: u64,
        k: u64,
        epilogue: GemmEpilogue,
        bias: Option<u64>,
        form: &GemmForm,
        sm_count_target: Option<u64>,
        scales: Option<ScalePointers>,
    ) -> Result<Self> {
        use sys::cublasLtMatmulDescAttributes_t as D;
        let ld = |v: u64| {
            i64::try_from(v).map_err(|_| Error::Launch("a size of the problem does not fit 64 bits".to_owned()))
        };
        let mut desc: sys::cublasLtMatmulDesc_t = std::ptr::null_mut();
        // SAFETY: `desc` is a live local out-pointer initialized on success.
        unsafe { raw::matmul_desc_create(&mut desc, COMPUTE_32F, R_32F) }
            .result()
            .map_err(Error::cublas("cublasLtMatmulDescCreate"))?;
        // from here on the descriptor is owned by `problem`, so an error destroys it
        let mut problem = Self {
            desc,
            a: Layout(std::ptr::null_mut()),
            b: Layout(std::ptr::null_mut()),
            d: Layout(std::ptr::null_mut()),
        };
        let transa = if form.layout.b_transposed() { OP_T } else { OP_N };
        let transb = if form.layout.a_transposed() { OP_T } else { OP_N };
        desc_set(desc, D::CUBLASLT_MATMUL_DESC_TRANSA, transa)?;
        desc_set(desc, D::CUBLASLT_MATMUL_DESC_TRANSB, transb)?;
        // the epilogue is set for every one, DEFAULT included (as Python's `_Problem` does)
        desc_set(desc, D::CUBLASLT_MATMUL_DESC_EPILOGUE, epilogue.cublaslt_value())?;
        match (epilogue.has_bias(), bias) {
            (true, Some(pointer)) => {
                // the bias has the type of D: the only one the library takes (an other is CUBLAS_STATUS_INVALID_VALUE, measured on 12.8.4)
                desc_set(desc, D::CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, data_type(form.out) as i32)?;
                desc_set(desc, D::CUBLASLT_MATMUL_DESC_BIAS_POINTER, pointer as *const c_void)?;
            }
            (false, None) => {}
            (true, None) => {
                return Err(Error::Launch(format!("the {epilogue} epilogue needs a bias, and none is given")));
            }
            (false, Some(_)) => {
                return Err(Error::Launch(format!("the {epilogue} epilogue has no bias, and one is given")));
            }
        }
        match (form.scale_mode, scales) {
            (Some(mode), Some(s)) => {
                // cuBLAS A operand = tilefish b; cuBLAS B operand = tilefish a.
                desc_set(desc, D::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, s.b_scale as *const c_void)?;
                desc_set(desc, D::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, s.a_scale as *const c_void)?;
                #[cfg(not(feature = "cuda-12040"))]
                {
                    let raw_mode = mode.cublaslt_value();
                    desc_set(desc, D::CUBLASLT_MATMUL_DESC_A_SCALE_MODE, raw_mode)?;
                    desc_set(desc, D::CUBLASLT_MATMUL_DESC_B_SCALE_MODE, raw_mode)?;
                }
                #[cfg(feature = "cuda-12040")]
                if mode != ScaleMode::Scalar32f {
                    return Err(Error::Launch(format!(
                        "block-scaled cuBLASLt GEMM ({}) requires CUDA >= 12.8 (enable feature `cuda-12080` or newer)",
                        mode.as_str()
                    )));
                }
            }
            (None, None) => {}
            (Some(mode), None) => {
                return Err(Error::Launch(format!(
                    "scaled GEMM ({}) requires a__scale and b__scale pointers",
                    mode.as_str()
                )));
            }
            (None, Some(_)) => {
                return Err(Error::Launch("unscaled GEMM cannot be given scale pointers".to_owned()));
            }
        }
        if let Some(target) = sm_count_target {
            let target = i32::try_from(target)
                .map_err(|_| Error::Launch("the SM count target does not fit an int32".to_owned()))?;
            desc_set(desc, D::CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET, target)?;
        }
        problem.a = if form.layout.b_transposed() {
            // TN, TT: the "A operand" is tilefish's b[n, k]: stored k x n column-major, lda = k, used transposed (n x k)
            Layout::new_format(form.elem, k, n, ld(k)?)?
        } else {
            // NN, NT: the "A operand" is tilefish's b[k, n]: stored n x k column-major, lda = n, used as it is
            Layout::new_format(form.elem, n, k, ld(n)?)?
        };
        problem.b = if form.layout.a_transposed() {
            // TT, NT: the "B operand" is tilefish's a[k, m]: stored m x k column-major, ldb = m, used transposed (k x m)
            Layout::new_format(form.elem, m, k, ld(m)?)?
        } else {
            // TN, NN: the "B operand" is tilefish's a[m, k]: stored k x m column-major, ldb = k, used as it is
            Layout::new_format(form.elem, k, m, ld(k)?)?
        };
        // out[m, n] row-major is n x m column-major, ldd = n; C has the layout (and the type) of D
        problem.d = Layout::new(form.out, n, m, ld(n)?)?;
        Ok(problem)
    }
}

impl Drop for Problem {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        // SAFETY: made by `cublasLtMatmulDescCreate`, destroyed once, here; a failure is ignored in a destructor.
        let _ = unsafe { raw::matmul_desc_destroy(self.desc) };
    }
}

/// What `cublasLtMatmulAlgoCheck` says of an algorithm for a problem: the workspace it needs.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Checked {
    /// The bytes of workspace the algorithm needs for the problem.
    pub workspace: usize,
}

/// Ask the library whether `algo` is valid for `problem` (`cublasLtMatmulAlgoCheck`), and how much workspace it needs.
#[allow(unsafe_code)]
pub(crate) fn check(handle: &Handle, problem: &Problem, algo: &Algo) -> Result<Checked> {
    let mut answer = sys::cublasLtMatmulHeuristicResult_t {
        algo: sys::cublasLtMatmulAlgo_t { data: [0; 8] },
        workspaceSize: 0,
        state: sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS,
        wavesCount: 0.0,
        reserved: [0; 4],
    };
    // SAFETY: the handle, the descriptor and the layouts are live; `algo` and `answer` are live locals.
    let status = unsafe {
        raw::matmul_algo_check(
            handle.raw,
            problem.desc,
            problem.a.0,
            problem.b.0,
            problem.d.0,
            problem.d.0,
            &algo.0,
            &mut answer,
        )
    };
    status.result().map_err(Error::cublas("cublasLtMatmulAlgoCheck"))?;
    answer.state.result().map_err(Error::cublas("cublasLtMatmulAlgoCheck (its state)"))?;
    Ok(Checked { workspace: answer.workspaceSize })
}

/// The addresses of one call: tilefish's `a`, `b`, `c` (of a `cublaslt.matmul` with `beta` 1), `out` (and, in the descriptor of the problem, the
/// bias) and the workspace.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Addresses {
    pub a: u64,
    pub b: u64,
    /// `C`: `beta` is 1 with it, and 0 without it (`C` is then `out`, which is never read).
    pub c: Option<u64>,
    pub out: u64,
    /// The workspace, or 0 (a null pointer) when the algorithm needs none.
    pub workspace: u64,
}

/// Enqueue `cublasLtMatmul` of the pinned algorithm on `stream`: `out = epilogue(1.0 * (a @ b^T) + 0.0 * out)` (`a @ b` for the layout NN; the
/// problem's epilogue), or `out = epilogue(1.0 * (a @ b^T) + 1.0 * c)` when the call has `c` (of the layout and the type of `out`), the workspace
/// being `workspace_size` bytes at `addresses.workspace`.
///
/// # Safety
///
/// `stream` must be a valid `CUstream` of the context the handle was made in, which must be current on this thread; the addresses must be
/// device memory of that context holding what `problem` says (`a` `[m, k]` or `[k, m]`, `b` `[n, k]` or `[k, n]`, `out` and `c` `[m, n]`, of its
/// types, and the bias `[n]` of the problem), allocated until the work has completed on `stream`, and the workspace at least `workspace_size` bytes.
#[allow(unsafe_code)]
pub(crate) unsafe fn matmul(
    handle: &Handle,
    problem: &Problem,
    algo: &Algo,
    addresses: &Addresses,
    workspace_size: usize,
    stream: cudarc::driver::sys::CUstream,
) -> Result<()> {
    let (alpha, beta) = (1.0f32, if addresses.c.is_some() { 1.0f32 } else { 0.0f32 });
    // cuBLAS A operand = tilefish b, cuBLAS B operand = tilefish a; C is D when beta = 0 (so it is never read), else the call's c (the layout of D)
    let c = addresses.c.unwrap_or(addresses.out);
    // SAFETY: the handle, the descriptor, the layouts and the algorithm are live; alpha and beta are live locals (host pointer mode); the
    // rest is the caller's contract.
    unsafe {
        raw::matmul(
            handle.raw,
            problem.desc,
            std::ptr::from_ref(&alpha).cast::<c_void>(),
            addresses.b as *const c_void,
            problem.a.0,
            addresses.a as *const c_void,
            problem.b.0,
            std::ptr::from_ref(&beta).cast::<c_void>(),
            c as *const c_void,
            problem.d.0,
            addresses.out as *mut c_void,
            problem.d.0,
            &algo.0,
            addresses.workspace as *mut c_void,
            workspace_size,
            stream.cast(),
        )
    }
    .result()
    .map_err(Error::cublas("cublasLtMatmul"))
}
