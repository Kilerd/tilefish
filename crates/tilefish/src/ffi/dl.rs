//! Dynamic library resolution for `libcublasLt` and `libcudnn` on Unix.
//!
//! `cudarc`'s built-in `dynamic-loading` uses `libloading::Library::new`, which tries unversioned `libcublasLt.so` / `libcudnn.so`
//! first and only a single CUDA-feature-specific SONAME. When a host process (such as Python with PyTorch CUDA 13 wheels) has already
//! mapped `libcublasLt.so.13` alongside a system CUDA 12 toolkit in `/usr/local/cuda/lib64`, `cudarc` opens a second conflicting copy
//! from disk.
//!
//! This module resolves symbols directly via POSIX `dlopen` / `dlsym` in strict precedence order:
//! 1. An explicit handle registered by [`preload_cuda_lib`];
//! 2. `dlsym(RTLD_DEFAULT, probe_symbol)` when the library is already in the global symbol scope;
//! 3. `dlopen(soname, RTLD_LAZY | RTLD_NOLOAD)` across known versioned SONAMEs (zero disk search);
//! 4. Fallback `dlopen(soname, RTLD_LAZY | RTLD_LOCAL)` trying versioned SONAMEs before unversioned `.so`.
//!
//! All `unsafe` FFI calls for library loading live here.

#[cfg(unix)]
use std::ffi::{CStr, CString, c_void};
#[cfg(unix)]
use std::path::Path;
#[cfg(unix)]
use std::sync::OnceLock;
#[cfg(unix)]
use std::sync::atomic::{AtomicBool, Ordering};

/// An opaque dynamic-library handle (`dlopen` handle or `RTLD_DEFAULT`), never `dlclose`d once returned to callers.
#[cfg(unix)]
#[derive(Clone, Copy)]
pub(crate) struct LibHandle(*mut c_void);

// SAFETY: a `dlopen` handle (or `RTLD_DEFAULT`) is an opaque process-global linker handle that is kept open for the
// lifetime of the process; POSIX `dlsym` on it is thread-safe.
#[cfg(unix)]
#[allow(unsafe_code)]
unsafe impl Send for LibHandle {}
#[cfg(unix)]
#[allow(unsafe_code)]
unsafe impl Sync for LibHandle {}

#[cfg(unix)]
static PRELOADED_CUBLASLT: OnceLock<LibHandle> = OnceLock::new();
#[cfg(unix)]
static PRELOADED_CUDNN: OnceLock<LibHandle> = OnceLock::new();
#[cfg(unix)]
static CUBLASLT_BOUND: AtomicBool = AtomicBool::new(false);
#[cfg(unix)]
static CUDNN_BOUND: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
impl LibHandle {
    /// Look up `symbol` in this handle, returning `None` if it is not exported.
    #[allow(unsafe_code)]
    pub(crate) fn sym(self, symbol: &CStr) -> Option<*mut c_void> {
        // SAFETY: `self.0` is either a valid handle from `dlopen` or `libc::RTLD_DEFAULT`; `symbol` is a valid NUL-terminated string.
        let ptr = unsafe { libc::dlsym(self.0, symbol.as_ptr()) };
        (!ptr.is_null()).then_some(ptr)
    }

    fn rtld_default() -> Self {
        Self(libc::RTLD_DEFAULT)
    }

    #[allow(unsafe_code)]
    fn dlopen_noload(soname: &CStr) -> Option<Self> {
        // SAFETY: `soname` is a valid NUL-terminated string; `RTLD_NOLOAD` only queries already-mapped libraries.
        let handle = unsafe { libc::dlopen(soname.as_ptr(), libc::RTLD_LAZY | libc::RTLD_NOLOAD) };
        (!handle.is_null()).then_some(Self(handle))
    }

    #[allow(unsafe_code)]
    fn dlopen_local(soname: &CStr) -> Option<Self> {
        // SAFETY: `soname` is a valid NUL-terminated string.
        let handle = unsafe { libc::dlopen(soname.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
        (!handle.is_null()).then_some(Self(handle))
    }

    #[allow(unsafe_code)]
    fn close(self) {
        // SAFETY: `self.0` was returned by `dlopen` and has not been exposed to any caller.
        let _ = unsafe { libc::dlclose(self.0) };
    }
}

/// Promote or open a shared library (such as PyTorch's bundled `libcublasLt.so.13` or `libcudnn.so.9`) on Unix and pin
/// its handle for `tilefish`'s cuBLASLt / cuDNN dynamic loaders.
///
/// Must be called **before** the first cuBLASLt / cuDNN lookup in this process (such as `cublaslt_version`,
/// `cudnn_version`, or loading a manifest with library steps). Once `tilefish` has already bound a cuBLASLt or cuDNN
/// handle, calling `preload_cuda_lib` for a different unmapped `libcublasLt*` / `libcudnn*` file returns `false`
/// without `dlopen`ing a second conflicting copy.
///
/// On Unix, this first tries `dlopen(path, RTLD_NOW | RTLD_GLOBAL | RTLD_NOLOAD)` to reuse and promote an already-mapped
/// library without loading a second copy, falling back to `dlopen(path, RTLD_NOW | RTLD_GLOBAL)`. When non-null, it probes
/// `cublasLtGetVersion` and `cudnnGetVersion` via `dlsym` and registers the handle for the matching library if none has been
/// registered yet. Returns `true` if `path` was opened/promoted, and `false` if opening failed, if `path` contains an
/// interior NUL byte, if a conflicting library is already bound, or on non-Unix platforms.
#[allow(unsafe_code)]
pub fn preload_cuda_lib(path: &str) -> bool {
    #[cfg(unix)]
    {
        let Ok(c_path) = CString::new(path) else {
            return false;
        };
        // First try promoting an already-mapped library (`RTLD_NOLOAD`) so no duplicate copy is loaded.
        // SAFETY: `c_path` is a valid NUL-terminated path string.
        let mut handle =
            unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL | libc::RTLD_NOLOAD) };
        if handle.is_null() {
            // Avoid dual-loading a second conflicting cuBLASLt/cuDNN copy if one is already bound.
            let file_name = Path::new(path).file_name().and_then(|s| s.to_str()).unwrap_or("");
            if (file_name.starts_with("libcublasLt") && CUBLASLT_BOUND.load(Ordering::Acquire))
                || (file_name.starts_with("libcudnn") && CUDNN_BOUND.load(Ordering::Acquire))
            {
                return false;
            }
            // Fallback: open it globally by explicit path.
            // SAFETY: as above.
            handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
        }
        if handle.is_null() {
            return false;
        }
        let lib = LibHandle(handle);
        if lib.sym(c"cublasLtGetVersion").is_some() {
            let _ = PRELOADED_CUBLASLT.set(lib);
        }
        if lib.sym(c"cudnnGetVersion").is_some() {
            let _ = PRELOADED_CUDNN.set(lib);
        }
        true
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        false
    }
}

#[cfg(unix)]
fn resolve_handle(
    preloaded: &'static OnceLock<LibHandle>,
    probe_symbol: &CStr,
    noload_sonames: &[&CStr],
    fallback_sonames: &[&CStr],
) -> Option<LibHandle> {
    // 1. Explicitly registered handle from `preload_cuda_lib(path)`.
    if let Some(&handle) = preloaded.get() {
        return Some(handle);
    }
    // 2. Already loaded in the process's global symbol namespace (zero `dlopen`).
    let default = LibHandle::rtld_default();
    if default.sym(probe_symbol).is_some() {
        return Some(default);
    }
    // 3. Already mapped in the process under a known SONAME (zero disk search).
    for &soname in noload_sonames {
        if let Some(handle) = LibHandle::dlopen_noload(soname) {
            if handle.sym(probe_symbol).is_some() {
                return Some(handle);
            }
            handle.close();
        }
    }
    // 4. Fallback fresh `dlopen` trying versioned SONAMEs before unversioned `.so`.
    for &soname in fallback_sonames {
        if let Some(handle) = LibHandle::dlopen_local(soname) {
            if handle.sym(probe_symbol).is_some() {
                return Some(handle);
            }
            handle.close();
        }
    }
    None
}

#[cfg(unix)]
const CUBLASLT_NOLOAD: &[&CStr] = &[
    c"libcublasLt.so.13",
    c"libcublasLt.so.12",
    c"libcublasLt.so.11",
    c"libcublasLt.so",
    #[cfg(target_os = "macos")]
    c"libcublasLt.13.dylib",
    #[cfg(target_os = "macos")]
    c"libcublasLt.12.dylib",
    #[cfg(target_os = "macos")]
    c"libcublasLt.dylib",
];

#[cfg(all(unix, any(feature = "cuda-13000", feature = "cuda-13020")))]
const CUBLASLT_FALLBACK: &[&CStr] = &[
    c"libcublasLt.so.13",
    c"libcublasLt.so.12",
    c"libcublasLt.so",
    #[cfg(target_os = "macos")]
    c"libcublasLt.13.dylib",
    #[cfg(target_os = "macos")]
    c"libcublasLt.12.dylib",
    #[cfg(target_os = "macos")]
    c"libcublasLt.dylib",
];

#[cfg(all(unix, not(any(feature = "cuda-13000", feature = "cuda-13020"))))]
const CUBLASLT_FALLBACK: &[&CStr] = &[
    c"libcublasLt.so.12",
    c"libcublasLt.so.13",
    c"libcublasLt.so",
    #[cfg(target_os = "macos")]
    c"libcublasLt.12.dylib",
    #[cfg(target_os = "macos")]
    c"libcublasLt.13.dylib",
    #[cfg(target_os = "macos")]
    c"libcublasLt.dylib",
];

#[cfg(unix)]
const CUDNN_SONAMES: &[&CStr] = &[
    c"libcudnn.so.9",
    c"libcudnn.so.10",
    c"libcudnn.so.11",
    c"libcudnn.so.12",
    c"libcudnn.so.8",
    c"libcudnn.so",
    #[cfg(target_os = "macos")]
    c"libcudnn.9.dylib",
    #[cfg(target_os = "macos")]
    c"libcudnn.dylib",
];

/// Resolve the dynamic library handle for `libcublasLt` without dual-loading.
#[cfg(unix)]
pub(crate) fn resolve_cublaslt_handle() -> Option<LibHandle> {
    let handle = resolve_handle(&PRELOADED_CUBLASLT, c"cublasLtGetVersion", CUBLASLT_NOLOAD, CUBLASLT_FALLBACK);
    if handle.is_some() {
        CUBLASLT_BOUND.store(true, Ordering::Release);
    }
    handle
}

/// Resolve the dynamic library handle for `libcudnn` without dual-loading.
#[cfg(unix)]
pub(crate) fn resolve_cudnn_handle() -> Option<LibHandle> {
    let handle = resolve_handle(&PRELOADED_CUDNN, c"cudnnGetVersion", CUDNN_SONAMES, CUDNN_SONAMES);
    if handle.is_some() {
        CUDNN_BOUND.store(true, Ordering::Release);
    }
    handle
}

/// Resolve a C function pointer of type `$ty` from a [`LibHandle`], returning `None` from the enclosing function if missing.
#[cfg(unix)]
macro_rules! load_sym {
    ($handle:expr, $name:expr, $ty:ty) => {{
        let ptr = $handle.sym($name)?;
        // SAFETY: `ptr` is a non-null symbol address returned by `dlsym` for `$name`, and `$ty` is the exact C ABI
        // function pointer type matching `cudarc`'s bindings for that symbol.
        unsafe { std::mem::transmute::<*mut std::ffi::c_void, $ty>(ptr) }
    }};
}

#[cfg(unix)]
pub(crate) use load_sym;
