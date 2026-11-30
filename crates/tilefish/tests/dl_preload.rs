//! Integration test for Unix `preload_cuda_lib` handle pinning and dual-load prevention.

#![cfg(unix)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "{prefix}_{}_{}",
            std::process::id(),
            std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_nanos())
        ));
        fs::create_dir_all(&dir).expect("create tempdir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cc_available() -> bool {
    Command::new("cc").arg("--version").output().is_ok_and(|o| o.status.success())
}

fn compile_shared(src: &Path, out: &Path) {
    let mut cmd = Command::new("cc");
    if cfg!(target_os = "macos") {
        cmd.arg("-dynamiclib");
    } else {
        cmd.arg("-shared");
    }
    let output = cmd.args(["-fPIC", "-O1", "-o"]).arg(out).arg(src).output().expect("spawn cc");
    assert!(
        output.status.success(),
        "cc failed compiling {} -> {}:\n{}",
        src.display(),
        out.display(),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn cublaslt_stub_source(version: usize) -> String {
    format!(
        r#"
#include <stddef.h>
size_t cublasLtGetVersion(void) {{ return {version}; }}
int cublasLtCreate(void *h) {{ (void)h; return 0; }}
int cublasLtDestroy(void *h) {{ (void)h; return 0; }}
int cublasLtMatmulAlgoInit(void *h, int c, int s, int a, int b, int cc, int d, int id, void *algo) {{
    (void)h; (void)c; (void)s; (void)a; (void)b; (void)cc; (void)d; (void)id; (void)algo; return 0;
}}
int cublasLtMatmulAlgoConfigGetAttribute(const void *algo, int attr, void *buf, size_t sz, size_t *w) {{
    (void)algo; (void)attr; (void)buf; (void)sz; (void)w; return 0;
}}
int cublasLtMatmulAlgoConfigSetAttribute(void *algo, int attr, const void *buf, size_t sz) {{
    (void)algo; (void)attr; (void)buf; (void)sz; return 0;
}}
int cublasLtMatmulAlgoCapGetAttribute(const void *algo, int attr, void *buf, size_t sz, size_t *w) {{
    (void)algo; (void)attr; (void)buf; (void)sz; (void)w; return 0;
}}
int cublasLtMatrixLayoutCreate(void *l, int t, unsigned long long r, unsigned long long c, long long ld) {{
    (void)l; (void)t; (void)r; (void)c; (void)ld; return 0;
}}
int cublasLtMatrixLayoutDestroy(void *l) {{ (void)l; return 0; }}
int cublasLtMatmulDescCreate(void *d, int c, int s) {{ (void)d; (void)c; (void)s; return 0; }}
int cublasLtMatmulDescSetAttribute(void *d, int a, const void *b, size_t s) {{
    (void)d; (void)a; (void)b; (void)s; return 0;
}}
int cublasLtMatmulDescDestroy(void *d) {{ (void)d; return 0; }}
int cublasLtMatmulAlgoCheck(void *h, void *d, void *a, void *b, void *c, void *dd, const void *algo, void *res) {{
    (void)h; (void)d; (void)a; (void)b; (void)c; (void)dd; (void)algo; (void)res; return 0;
}}
int cublasLtMatmul(void *h, void *d, const void *al, const void *a, void *ad, const void *b, void *bd,
                   const void *be, const void *c, void *cd, void *dd, void *ddd, const void *algo,
                   void *ws, size_t wss, void *st) {{
    (void)h; (void)d; (void)al; (void)a; (void)ad; (void)b; (void)bd; (void)be;
    (void)c; (void)cd; (void)dd; (void)ddd; (void)algo; (void)ws; (void)wss; (void)st; return 0;
}}
"#
    )
}

fn cudnn_stub_source(version: usize) -> String {
    format!(
        r#"
#include <stddef.h>
size_t cudnnGetVersion(void) {{ return {version}; }}
int cudnnCreate(void *h) {{ (void)h; return 0; }}
int cudnnDestroy(void *h) {{ (void)h; return 0; }}
int cudnnSetStream(void *h, void *s) {{ (void)h; (void)s; return 0; }}
int cudnnCreateTensorDescriptor(void *d) {{ (void)d; return 0; }}
int cudnnSetTensorNdDescriptorEx(void *d, int f, int dt, int n, const int *dims) {{
    (void)d; (void)f; (void)dt; (void)n; (void)dims; return 0;
}}
int cudnnDestroyTensorDescriptor(void *d) {{ (void)d; return 0; }}
int cudnnCreateFilterDescriptor(void *d) {{ (void)d; return 0; }}
int cudnnSetFilterNdDescriptor(void *d, int dt, int f, int n, const int *dims) {{
    (void)d; (void)dt; (void)f; (void)n; (void)dims; return 0;
}}
int cudnnDestroyFilterDescriptor(void *d) {{ (void)d; return 0; }}
int cudnnCreateConvolutionDescriptor(void *d) {{ (void)d; return 0; }}
int cudnnSetConvolutionNdDescriptor(void *d, int n, const int *p, const int *s, const int *dl, int m, int c) {{
    (void)d; (void)n; (void)p; (void)s; (void)dl; (void)m; (void)c; return 0;
}}
int cudnnSetConvolutionGroupCount(void *d, int g) {{ (void)d; (void)g; return 0; }}
int cudnnSetConvolutionMathType(void *d, int m) {{ (void)d; (void)m; return 0; }}
int cudnnDestroyConvolutionDescriptor(void *d) {{ (void)d; return 0; }}
int cudnnGetConvolutionForwardAlgorithmMaxCount(void *h, int *c) {{ (void)h; (void)c; return 0; }}
int cudnnGetConvolutionForwardAlgorithm_v7(void *h, void *x, void *w, void *c, void *y, int req, int *ret, void *p) {{
    (void)h; (void)x; (void)w; (void)c; (void)y; (void)req; (void)ret; (void)p; return 0;
}}
int cudnnGetConvolutionForwardWorkspaceSize(void *h, void *x, void *w, void *c, void *y, int a, size_t *sz) {{
    (void)h; (void)x; (void)w; (void)c; (void)y; (void)a; (void)sz; return 0;
}}
int cudnnConvolutionForward(void *h, const void *al, void *xd, const void *x, void *wd, const void *w, void *cd,
                            int a, void *ws, size_t wss, const void *be, void *yd, void *y) {{
    (void)h; (void)al; (void)xd; (void)x; (void)wd; (void)w; (void)cd; (void)a;
    (void)ws; (void)wss; (void)be; (void)yd; (void)y; return 0;
}}
int cudnnBackendCreateDescriptor(int t, void *d) {{ (void)t; (void)d; return 0; }}
int cudnnBackendDestroyDescriptor(void *d) {{ (void)d; return 0; }}
int cudnnBackendSetAttribute(void *d, int a, int t, long long c, const void *v) {{
    (void)d; (void)a; (void)t; (void)c; (void)v; return 0;
}}
int cudnnBackendGetAttribute(void *d, int a, int t, long long req, long long *c, void *v) {{
    (void)d; (void)a; (void)t; (void)req; (void)c; (void)v; return 0;
}}
int cudnnBackendFinalize(void *d) {{ (void)d; return 0; }}
int cudnnBackendExecute(void *h, void *p, void *v) {{ (void)h; (void)p; (void)v; return 0; }}
"#
    )
}

#[test]
fn preload_rejects_nonexistent_and_nul_paths() {
    assert!(!tilefish::preload_cuda_lib("/nonexistent/tilefish/libcublasLt.so.13"));
    assert!(!tilefish::preload_cuda_lib("invalid\0path"));
}

#[test]
fn preload_pins_cu13_cublaslt_and_cudnn_without_loading_decoy() {
    if !cc_available() {
        eprintln!("skipping dl_preload test: no C compiler (`cc`) available");
        return;
    }

    let tmp = TempDir::new("tilefish_dl_preload");
    let (lt13_name, lt_decoy_name, cudnn9_name, cudnn_decoy_name) = if cfg!(target_os = "macos") {
        ("libcublasLt.13.dylib", "libcublasLt.dylib", "libcudnn.9.dylib", "libcudnn.dylib")
    } else {
        ("libcublasLt.so.13", "libcublasLt.so", "libcudnn.so.9", "libcudnn.so")
    };

    let lt13_src = tmp.path().join("lt13.c");
    let lt_decoy_src = tmp.path().join("lt_decoy.c");
    let cudnn9_src = tmp.path().join("cudnn9.c");
    let cudnn_decoy_src = tmp.path().join("cudnn_decoy.c");

    fs::write(&lt13_src, cublaslt_stub_source(130_100)).unwrap();
    fs::write(&lt_decoy_src, cublaslt_stub_source(120_805)).unwrap();
    fs::write(&cudnn9_src, cudnn_stub_source(91_002)).unwrap();
    fs::write(&cudnn_decoy_src, cudnn_stub_source(89_000)).unwrap();

    let lt13_lib = tmp.path().join(lt13_name);
    let lt_decoy_lib = tmp.path().join(lt_decoy_name);
    let cudnn9_lib = tmp.path().join(cudnn9_name);
    let cudnn_decoy_lib = tmp.path().join(cudnn_decoy_name);

    compile_shared(&lt13_src, &lt13_lib);
    compile_shared(&lt_decoy_src, &lt_decoy_lib);
    compile_shared(&cudnn9_src, &cudnn9_lib);
    compile_shared(&cudnn_decoy_src, &cudnn_decoy_lib);

    assert!(tilefish::preload_cuda_lib(lt13_lib.to_str().unwrap()));
    assert_eq!(tilefish::cublaslt_version(), Some(130_100));

    assert!(tilefish::preload_cuda_lib(cudnn9_lib.to_str().unwrap()));
    assert_eq!(tilefish::cudnn_version(), Some(91_002));

    #[cfg(target_os = "linux")]
    {
        let maps = fs::read_to_string("/proc/self/maps").expect("read /proc/self/maps");
        let lt13_real = fs::canonicalize(&lt13_lib).unwrap();
        let lt_decoy_real = fs::canonicalize(&lt_decoy_lib).unwrap();
        let cudnn9_real = fs::canonicalize(&cudnn9_lib).unwrap();
        let cudnn_decoy_real = fs::canonicalize(&cudnn_decoy_lib).unwrap();

        assert!(maps.contains(lt13_real.to_str().unwrap()), "pinned libcublasLt.so.13 should be mapped");
        assert!(!maps.contains(lt_decoy_real.to_str().unwrap()), "decoy libcublasLt.so must NOT be mapped");
        assert!(maps.contains(cudnn9_real.to_str().unwrap()), "pinned libcudnn.so.9 should be mapped");
        assert!(!maps.contains(cudnn_decoy_real.to_str().unwrap()), "decoy libcudnn.so must NOT be mapped");
    }
}
