# 锁定导出：没有 GPU 的导出

[English](../../en/guide/locked-export.md) | **简体中文**

一次导出会从它运行的设备上得知一些事实，其余的一切都是源码、声明和工具链的函数。**lock（锁定表）** 在目标设备的一块 GPU 上把这些最小设备事实记录一次；之后 **锁定导出（locked export）** 在一台没有 GPU、没有 CUDA 驱动、也没有 torch 的机器上（例如 CI runner 或镜像构建）逐字节一致地写出同样的文件，某个文件不是 lock 中记录的那个时就失败。每次导出还会写出 `selection.json`（为每个算子说明运行的是哪个实现、是什么选择了它：`by_arch=`、`by_bucket=`、`algos=`、tilefish 的一条规则，或库的启发式；[见下文](#什么选择了每个实现selectionjson)），lock 通过 sha256 约束该文件而不在 lock 内重复拷贝。

```python
# on a GPU of the target device, into an empty directory; once per device, and again whenever an implementation changes
tilefish.runtime.export([encoder, decoder], "build/sm_103")
tilefish.runtime.write_lock("build/sm_103", "locks/sm_103.lock.json")          # commit the lock

# in CI and the image build, on a machine without a GPU
s = tilefish.runtime.export([encoder, decoder], "plans/sm_103", lock="locks/sm_103.lock.json")
s.digest   # the lock's digests.set: the pin the hosts load the plans with
```

`write_lock(directory, path)` 只读文件（manifest（清单）、各个 plan（计划）、融合报告、`selection.json` 以及每个文件的 sha256），它不做导出。`export(..., lock=path)` 接受与它所锁定的那次导出相同的算子和选项（`buckets=`、`reuse=`、`verify=`），架构取自 lock（给出 `arch=` 时，它必须是 lock 的架构）。plan set（plan 集）、单个 graph（计算图），以及单独的 kernel（核函数）和 extern（外部 kernel），都以同样的方式锁定。两者都会抛出 `tilefish.TilefishLockError`，它指出第一处差异以及该怎么做。

## 设备提供了什么

| 事实 | 在设备上由什么产生 | 导出把它写在哪里 | lock 把它保存在哪里 |
|---|---|---|---|
| 架构 | 设备 | 每个条目的 `arch`、每个 plan 的 `arch` | `device.arch` |
| SM（流式多处理器）数 | 设备 | 每个库条目的 `sm_count` 和 `declaration_digest` | `device.sm_count`（没有库条目时为 `null`） |
| 一个 cuBLASLt 算法（`cublaslt.gemm`、`gemm_bias`、`matmul`） | 启发式，或一张导入的表，由 `cublasLtMatmulAlgoCheck` 检查 | 条目的 `algo` | `pins.<id>.algo`（由 `library.<op>.entries.<stem>` 引用） |
| 一个 cuBLASLt 算法由什么构成（它的九个配置属性） | cuBLASLt 读回这个 pin（`cublasLtMatmulAlgoConfigGetAttribute`） | `selection.json` | `pins.<id>.config`（每个不同算法只去重保存一次） |
| 一个 `cublaslt.matmul` pin（固定）的验证 | 在特殊操作数上运行这个 pin | 条目的 `contract` 和 `verification` | `library.<op>.entries.<stem>.contract`、`.verification` |
| 一个 cuDNN pin（一个 engine 及其 knob，或一个 legacy 算法） | cuDNN 的启发式，或一张导入的表，并经过检查 | 条目的 `pin` | `pins.<id>`（由 `library.<op>.entries.<stem>.pin` 引用） |
| 一个 canary（哨兵值；`cublaslt.matmul`、`cudnn.conv_fwd`） | 在由种子生成的操作数上运行这个 pin | 条目的 `canary` | `library.<op>.entries.<stem>.canary` |
| cuBLASLt 和 cuDNN 的版本 | 这两个库 | 每个条目的 `cublaslt_version`、`cudnn_version` | `toolchain.cublaslt`、`toolchain.cudnn` |
| 融合区域的验证 | 每个区域与其算子逐个运行的结果对比 | `<graph>.fusion.json`，每个区域的 `verified` | `fusion.<graph>` |

其余的都不需要设备。Triton 针对一个架构做提前编译（Triton 和 Gluon kernel、生成的 kernel 和融合区域），`ptxas` 汇编预构建的 PTX，预构建的 cubin 原样使用；plan（步骤、缓冲区、arena（内存池）、workspace（工作区）：声明的 `workspace_bytes` 和 Triton 报告的全局 scratch）、每个 bucket（分桶）的 warp（线程束）数（`by_bucket=`）、TF32 保护和 SASS 断言（`nvdisasm`，即 `tilefish[sass]` extra）都由声明和二进制文件得出，是什么选择了每个实现（`selection.json`）也是如此，只有 cuBLASLt pin 的配置例外，它由 cuBLASLt 读回。实测：`python/tests/locked_graphs.py` 的 plan set（一个生成的 kernel、一个 Triton extern、一个 Gluon extern、一个预构建的 PTX 和 cubin、一个已 pin 的 cuBLASLt GEMM（通用矩阵乘）、一个带 epilogue（尾部）的 `cublaslt.matmul`、一个 cuDNN 卷积、两个融合区域、一个全局 scratch 是 plan 的 workspace 的 kernel、一个每个架构一个实现且每个 bucket 一种配置的 extern、每个 graph 两个 bucket、三个 canary），在一块 B300 MIG 切片（sm_103，30 个 SM，Python 3.11）上导出并锁定，然后在一台只有 CPU 的机器（Python 3.12，没有 torch，没有 CUDA 驱动）上用同样的 Triton 3.5.1 和 ptxas 12.9.86 按 lock 导出：17 个文件，0 处差异，包括 `selection.json`，构建缓存为空时用时 1.4 秒。在一块 RTX 5090（sm_120，170 个 SM）上锁定，再在同一台只有 CPU 的机器上按该 lock 导出：17 个文件，0 处差异。

## lock 文件（`tilefish.lock.v3`）

规范化紧凑叶节点 JSON（每个映射内按键排序，每条 pin、stem、kernel 和文件占一行，叶级对象单行输出，末尾一个换行），所以什么都没改变的重新锁定不会改变一个字节，即便在多 bucket 的大型模型上 diff 也精简可读。每个字段都是必需的：

| 字段 | 内容 |
|---|---|
| `schema` | `"tilefish.lock.v3"`（`"tilefish.lock.v1"` 与 `"tilefish.lock.v2"` 会被拒绝，并提示重新锁定） |
| `tilefish` | 写出 GPU 导出的版本号（锁定导出时会把该版本号写回 manifest 和 plan 以保持字节一致；兼容性由 `compiler_recipe` 控制，而非要求包 `__version__` 完全一致） |
| `compiler_recipe` | 整数编译/导出配方号（本版本为 `2`；早期 `tilefish.lock.v3` 省略该字段并默认为 `1`）。仅当生成的二进制文件、lowering、融合或导出 JSON 字节发生变化时递增 |
| `device` | `{"arch": "sm_103", "sm_count": 30}`：导出运行所在的设备（没有库条目记录 SM 数时，`sm_count` 为 `null`） |
| `toolchain` | 导出记录的版本，每一项只在有它的二进制文件或条目时出现：`triton` 和 `ptxas`（manifest 的 `toolchain` 文本），`cublaslt` 和 `cudnn`（整数） |
| `pins` | 去重后的设备 pin 字典，以内容寻址短 ID 为键（cuDNN pin 为 `c:<hex>`，cuBLASLt `{"algo", "config"}` 为 `g:<hex>`），新增 pin 不会导致既有 ID 重编号 |
| `library` | 按算子分组：共享的 `impl`、`declaration_digest` 和 `workspace_bytes`，以及 `entries` 把每个 stem 映射为一个 pin ID 字符串（`cublaslt.gemm` / `gemm_bias`）或单行对象（含 `pin` 与按 stem 变化的 `canary` / `contract` / `verification`） |
| `fusion` | 每个 graph 中导出验证过的区域：`[{"op": 它的 kernel, "region": 区域在融合报告中的下标, "verified": 报告记录的内容}]` |
| `kernels` | 每个 stem 一行：`cubin`（文件）、`sha256` 和 `sha256_code` |
| `digests` | `manifest`（manifest 的 digest（摘要））、`plans`（每个 plan 的 digest，按 graph），以及 plan set 的 `set`：各 host（宿主）使用的 pin |
| `files` | 目录中每个文件的 sha256，按路径（不包括 `trace/`，因为它在所有 digest 之外；包含 `selection.json`） |

`write_lock` 会拒绝不是一个设备的一次导出的目录：两种架构、两套工具链或两个 SM 数的条目，导出不会写出的文件，目录中没有 plan 对应的条目或融合报告（由另一个 graph 导出到该目录时遗留下来），区域未经验证的融合报告（不在设备上做的导出会发出警告并记录 `skipped`；请在设备上导出，或者用 `verify=False`），没有 `selection.json` 的目录（较早的导出）或其 `selection.json` 与旁边的 manifest 不符的目录，以及 CuTe DSL kernel（见下文）。

`tilefish-lock` 命令行工具无需 CUDA 或 torch 即可生成、查看和对比 lock 文件：

```bash
tilefish-lock write build/sm_103 locks/sm_103.lock.json
tilefish-lock inspect locks/sm_103.lock.json
tilefish-lock diff locks/old.lock.json locks/new.lock.json
```

## 什么选择了每个实现：`selection.json`

声明会说明运行哪个实现，或者把它交给 tilefish。每次导出都会在 manifest 旁边写出 `selection.json`，为每个**选择点**记录一条：一个 extern（用 `by_arch=` 声明的 extern 只记一条，无论运行哪个实现）、一个由 tilefish 生成的 kernel（`@tilefish.kernel`、融合区域、拷贝、在 epilogue hook（钩子）中带有区域的 extern），以及一个库声明。每条记录有：

* `candidates`：声明所提供的东西，按声明的样子。对 extern：每个实现（只有一个实现的 extern 为 `"declared"`；在 `by_arch=` 下为它的键：`sm_120`、一个名字或 `fallback`），包括它的 `kernel`（`triton module:function`、`gluon module:function`，或预构建二进制文件的种类、符号和 sha256）、它的 `launch`（grid、warp 数、stage 数、每个 const 参数的值）、它所 `for` 的架构，以及它的 `by_bucket` 配置和各自的 bucket。对生成的 kernel：是什么生成了它。对库声明：它导入的表（`algos`），或者启发式的姿态（posture）以及它被询问的内容（workspace 上限、split-K（K 维切分））。
* `chosen`：这次导出取了什么，取了同样东西的 bucket 放在一起：`at`（这些 bucket，或 `every call`）、所取的 `candidate`、`chosen_by`、有配置时的配置（`config`：`by_bucket` 配置或生成的 kernel 每个 bucket 的 warp 数，均为文本；对 cuBLASLt pin，是它的九个属性，即 `AlgoTable` 一行的形式；`pin`：带有 knob 名字的 cuDNN pin），以及它生成的 `entries`（stem）。
* `made_by`：对 tilefish 生成的算子：`rule:fusion.v2, <graph> region <i> (<its ops>)`、`rule:fusion.hook, ...`（epilogue hook 中带有一个区域的 extern）、`rule:fusion.library-epilogue, ...`（一个 cuBLASLt GEMM 和它之后的算术，合成一个 `cublaslt.matmul`）；以及 `problem`：库声明的签名和选项。

`chosen_by` 说明代码没有确定的部分由谁决定：

| `chosen_by` | 由什么决定 |
|---|---|
| `by_arch` | 声明的每架构实现（`@tilefish.extern(by_arch=..., fallback=...)`），针对有不止一个实现的 extern |
| `by_bucket` | 声明的每 bucket 配置（`by_bucket=lambda T: tilefish.config(...)`）；两者都作了选择时为 `by_arch, by_bucket` |
| `algos` | 声明中导入的表（`algos=AlgoTable(...)` 或 `CudnnTable(...)`） |
| `heuristic:<posture>` | 库的启发式，按声明的姿态询问：`tilefish` 或 `torch`（cuBLASLt），`instant`、`mode_b` 或 `v7`（cuDNN） |
| `rule:row.warps` | 生成的 kernel 的 warp 数，按 row 模板的规则：`BLOCK_D` 每 256 个 lane（通道）一个 warp，介于 1 到 16 之间（`tilefish/lower.py` 中的 `_row_warps`，其注释 6） |
| `rule:row.ordered-warps` | 修订版 2 中有序求和的 row 的规则（`tilefish/lower.py` 中的 `_ordered_row_warps`，注释 21） |
| `rule:row.chunk-warps` | 分块遍历的 `argmax` 或 `argmin` 使用 2 个 warp（`tilefish/lower.py` 中的 `ARG_CHUNK_WARPS`，注释 8） |
| `rule:elementwise.warps` | elementwise 模板的 4 个 warp（`tilefish/lower.py` 中的 `ELEMENTWISE_NUM_WARPS`） |
| `rule:copy` | tilefish 为其编写 Triton 的拷贝（`tilefish.contiguous`、`im2col`、`im2col1d`、`col2im1d`：`tilefish/_copyops.py`） |
| `call` | 没有什么需要决定：该算子没有声明的替代，由代码调用（声明了 `num_warps` 的 kernel，只有一个实现的 extern） |
| `measured` | 保留：没有导出会测量一个选择 |

声明了 `num_warps=` 的 `@tilefish.kernel` 为 `call`；没有声明的，为其模板的规则。由调用这些算子的代码作出的选择（一个 graph 用它自己的 `if` 调用这个 extern 或那个）不是 tilefish 能看到的选择：每个算子都为 `call`，由 `graphs` 说明每个步骤运行哪一个。用 `by_arch=`、`by_bucket=` 或 `algos=` 声明这样的选择，lock 就会把它记录为一个选择。例如（B300 上的锁定集合：`locked_graphs.py` 的一个 extern，以及一个由启发式选择的 cuBLASLt GEMM 的两个 bucket 之一）：

```json
"lk_rows": {
 "candidates": {
  "fallback": {
   "by_bucket": {"4 warps, 3 stages, grid (M,); ROWS=1 COLS=256": "M=32", "8 warps, 3 stages, grid (cdiv(M, 8),); ROWS=8 COLS=256": "M=64"},
   "for": "any other architecture (the fallback)",
   "kernel": "triton locked_graphs:_lk_rows",
   "launch": "grid (M,), 4 warps, 3 stages; ROWS=1 COLS=256"
  },
  "sm_120": {
   "by_bucket": {"2 warps, 3 stages, grid (cdiv(M, 2),); ROWS=2 COLS=256": "M=32", "4 warps, 3 stages, grid (cdiv(M, 4),); ROWS=4 COLS=256": "M=64"},
   "for": "sm_120",
   "kernel": "triton locked_graphs:_lk_rows",
   "launch": "grid (M,), 2 warps, 3 stages; ROWS=1 COLS=256"
  }
 },
 "chosen": [
  {"at": "M=32", "candidate": "fallback", "chosen_by": "by_arch, by_bucket", "config": "4 warps, 3 stages, grid (M,); ROWS=1 COLS=256", "entries": ["lk_rows.M32"]},
  {"at": "M=64", "candidate": "fallback", "chosen_by": "by_arch, by_bucket", "config": "8 warps, 3 stages, grid (cdiv(M, 8),); ROWS=8 COLS=256", "entries": ["lk_rows.M64"]}
 ]
},
"lk_up": {
 "candidates": {"heuristic": {"asks": "cuBLASLt's heuristic, the first of 8 answers, 16-byte alignment, within 8519680 B of workspace, no split-K (a bias or an epilogue)", "posture": "tilefish"}},
 "chosen": [
  {"at": "M=32", "candidate": "heuristic", "chosen_by": "heuristic:tilefish", "entries": ["lk_up.M32"],
   "config": {"cluster_shape_id": 4, "cta_swizzling": 0, "custom_option": 0, "id": 66, "inner_shape_id": 0, "reduction_scheme": 0, "splitk_num": 1, "stages_id": 35, "tile_id": 59}}
 ],
 "problem": "a: Tensor[M, 256, bf16], b: Tensor[512, 256, bf16], bias: Tensor[512, bf16] -> Tensor[M, 512, bf16]; layout TN, f32 accumulate, epilogue bias"
}
```

由启发式选择的 `config` 是 `AlgoTable` 一行的形式：要让这个选择成为代码的选择，把它写进声明（`algos=`），之后 selection 就为 `algos`。

**`selection.json`。** 每次导出都会在 manifest 旁边按架构写出它所构建内容的 selections（`{"schema": "tilefish.selection.v1", "selections": {"sm_103": {...}}}`），并像 manifest 一样按算子合并进已有的文件。它在所有 digest 之外，也没有 host 读取它：有它没它，manifest、plan、每个 digest 和每个 cubin 都一样。`write_lock` 会校验 `selection.json` 与 manifest 的一致性，仅把设备读回的 cuBLASLt 九属性配置去重写入 `pins`，并在 `files` 中用 sha256 锁定完整的 `selection.json` 文件。

## 锁定导出按顺序检查什么

1. lock 被严格读取（没有重复的键，每个字段都有类型，每个 pin ID 均被引用且与库类型匹配）；`arch=` 是 lock 的架构；`compiler_recipe`、Triton 和 ptxas 的版本是 lock 的版本（即 tilefish 为 `arch=` 解析出的 `ptxas`：设置了 `TRITON_PTXAS_PATH` 时优先使用它，否则在 `sm_100+` 上依次尝试 `TRITON_PTXAS_BLACKWELL_PATH` 以及自动探测的 `triton/backends/nvidia/bin/ptxas-blackwell` / `torch/bin/ptxas`，再回退到 Triton 默认的 `ptxas` 和 `PATH`；对只有预构建 PTX 的导出，`TILEFISH_PTXAS_PATH` 优先）。
2. 每个库步骤取 lock 中它的 stem 的记录（`library.<op>.entries.<stem>` + `pins.<id>`），其 `declaration_digest` 必须是该声明在一个 SM 数与 lock 相同的设备上的 digest（改变了的算子、选项或 bucket 会被拒绝）；声明了 `contract="measured-exact"` 的 `cublaslt.matmul` 会拒绝一个 `binary-defined` 的 pin，带 canary 的（默认如此）需要 lock 中的 canary，与导出一样；由它生成的条目必须通过 manifest 读取方的每一条规则（`docs/zh-CN/manifest-schema-3.md` 第 9 节）。**不询问任何启发式，不加载任何库，不在设备上运行任何东西，无论有没有设备。**
3. 导出会验证的每个融合区域（graph 的 `verify`，或 `verify=`）取 lock 中对它的记录。
4. 每个二进制文件构建出来后，在写出任何东西之前，先与 `kernels.<stem>` 对照（先比工具链，再比 `sha256`，并说明机器码是否不同）。
5. 根据声明重新生成 `selection.json`（cuBLASLt 九属性配置：声明的表给出时取自该表并核对 `pins.<id>.config`，否则取自 lock 的 `pins.<id>.config`）。
6. 文件按导出的方式写出，目录中的每个文件（包括 `selection.json`）都与 `files` 对照：缺少的文件、字节不同的文件（先是 cubin，然后是 manifest，然后是其余的）以及 lock 中没有的文件（请导出到一个空目录）都会被拒绝。在这一步被拒绝时留下的文件用于与 GPU 上的导出做比较；不要发布它们。
7. 对该目录重新锁定，得到的就是这个 lock 本身：要求 host pin 的 digest、二进制文件的 `sha256_code`、去重后的各 pin 以及各区域的记录，都与文件所说的一致，所以手工编辑了 lock 而没有任何文件体现出来的情况也会被拒绝（只编辑启发式的 `config` 会使 `selection.json` 的字节不同）。

lock 中没有的 stem、区域或二进制文件会被拒绝，并提示 **在目标设备的 GPU 上重新锁定**：不会回退到启发式。

## 什么在哪里检查

| 检查 | 在 GPU 上导出 | 锁定导出（没有 GPU） | 在 GPU 上加载（Python、Rust、C++） |
|---|---|---|---|
| 每个二进制文件都是它的源码针对其架构的产物 | 构建 | 构建，并与 lock 的 `sha256` 对照 | 每个 cubin 与 manifest 的 `sha256` 和 `sha256_code` 对照；manifest 和 plan 与 pin 对照 |
| pin 就是声明所要求的 | 按声明的姿态询问启发式 | lock 中对这个声明的记录（`declaration_digest`） | Python 的 replay（回放）把条目与声明比较（导入的表的算法也比较）；Rust 和 C++ 依靠 plan 的 pin |
| 算法有效：`cublasLtMatmulAlgoCheck`、重新编码、归约方案及其 opt-in、没有 TF32 或模拟的 f32、workspace | 检查 | 不检查（没有库） | 每次加载都检查（Rust 和 C++：`Manifest::gemm`；Python：在准备 plan 时以及每次运行之前） |
| cuBLASLt 和 cuDNN 的版本、SM 数、架构 | 记录 | 取自 lock | 拒绝不同的值 |
| cuDNN pin 是确定性的、其数值 note 被允许、knob 在范围内、其 plan 能够 finalize；没有设置 `NVIDIA_TF32_OVERRIDE` | 检查 | 不检查 | 每次加载都检查 |
| canary | 计算 | 取自 lock | 首次加载时运行，digest 不同则拒绝 |
| `cublaslt.matmul` pin 与其公式对照（契约 (ii)） | 测量 | lock 中的记录 | 该记录（声明说是 `measured-exact` 而 pin 是 `binary-defined` 时 Python 拒绝）；canary 把字节与做测量的那次运行联系起来 |
| 融合区域与其算子逐个对照 | 测量 | lock 中的记录 | 不重复 |
| 是什么选择了每个实现（`selections`） | 由声明得出；cuBLASLt pin 的配置由 cuBLASLt 读回（声明的配置必须按声明读回） | 由声明重新得出并与 lock 对照；启发式的 cuBLASLt 配置取自 lock，由 `selection.json` 的 sha256 约束 | 不读取（没有 host 读取 `selection.json`）；host 自己检查 pin，如上 |

所以导出所做的检查，在没有 GPU 时运行也没有一项被漏掉：加载所做的每项检查都和以前一样进行，而只有导出才测量的东西（启发式的选择、matmul pin 的验证和融合区域的验证）是在生成 lock 的那块 GPU 上测量的，测量的正是锁定导出被要求逐字节一致的那些二进制文件。lock 和 pin 一样是信任锚：一个手工编辑、pin 和哈希一起改过的 lock，会写出它所说的东西。请把 lock 的 diff 当作它所描述的产物的变更来审阅，并把它和代码提交在一起。

## 兼容性矩阵

兼容性分为两个彼此独立的边界——从 lock 文件重建导出产物，以及在运行时加载已导出的产物：

| 边界 | 决定因素 | 不受影响的因素 |
|---|---|---|
| `tilefish.lock.v3` ↔ Python 导出器 | `compiler_recipe`（省略时默认为 `1`）、精确的 `triton` 与 `ptxas` 版本，以及 `device.arch` | 精确的 `tilefish.__version__`（保持同一 `compiler_recipe` 的 patch/minor 导出器升级无需重新锁定，可逐字节重建；锁定导出会把 lock 的 `tilefish` 版本字符串写回输出 JSON） |
| 导出产物 ↔ Rust / C++ / Python 运行时 | `MANIFEST_SCHEMA`（`3`）、`PLAN_SCHEMA`（`tilefish.plan.v1`）、`PLAN_SET_SCHEMA`（`tilefish.plan-set.v1`），以及运行时 CUDA 库与设备检查（`cublaslt`、`cudnn`、`arch`、`sm_count`） | 导出器的 `tilefish.__version__` 和 `compiler_recipe`（顶层 `"tilefish"` 字段不计入 `manifest_digest`、`plan_digest` 和 `set_digest`） |

**哪些变更会递增 `compiler_recipe`，哪些不会：**

* **会递增 `compiler_recipe`（需要重新锁定）：** 改变 Triton/ptxas 构建标志或默认 cubin 字节（例如配方 `2` 默认剥离源码行号表）、kernel lowering 或代码生成、融合划分，或导出的 manifest / plan / `selection.json` 格式变更。
* **不会递增 `compiler_recipe`（既有 lock 继续可用）：** 纯 Rust/C++/Python 运行时改进、CLI 命令、`tilefish-explain` / advisor / PerfDB 更新、文档，或不改变导出字节的包 `__version__` 发布。

**默认剥离行号信息（`line_info=False`）：**

Triton 构建默认剥离源码行号表（`disable_line_info=True`），因此重新格式化 Python 源文件——增删注释、空行或把 `@tilefish.kernel` / `@tilefish.extern` 定义下移若干行——仍能生成逐字节一致的 cubin，不会破坏锁定导出或 CI 锁定构建。需要用 `tilefish-explain` 或 profiler 按源码行查看 SASS 时，可通过 `build(..., line_info=True)` 或 `TILEFISH_LINE_INFO=1` 显式开启（注意开启行号信息会改变 cubin 字节，因此锁定导出须与录制 lock 时的行号开关保持一致）。

## 何时重新锁定

当实现改变时（一个 kernel、一个声明、`by_arch=`、`by_bucket=` 或 `algos=` 所选择的东西、一个选项、一个 bucket、导出的算子），当 tilefish 的 `compiler_recipe` 变化时，当 Triton 或 ptxas 升级时，当 cuBLASLt 或 cuDNN 升级时（一个 pin 属于一个库版本：host 会拒绝别的版本），以及每个新的目标设备。失败的锁定导出会说明哪里不同；请在那个设备的 GPU 上重新锁定，并审阅 diff。

## 限制

* **CuTe DSL kernel** 由 DSL 在 GPU 上编译，它们的启动（grid、cluster（线程块簇）、编译出的 host 函数的参数）也在 GPU 上捕获（`docs/zh-CN/cute.md`）：锁定导出拒绝它们，`write_lock` 也拒绝。含有 CuTe DSL kernel 的 plan set 请在 GPU 上导出。
* **两台机器上使用同一套工具链**：`compiler_recipe`、Triton 和 ptxas 的版本会被检查（保持同一 `compiler_recipe` 的 tilefish 升级无需重新锁定）；其他任何改变二进制文件的东西（一个 Triton 设置、`TILEFISH_LINE_INFO`、`TILEFISH_DEBUG_PATHS`）都会改变它的 `sha256`，锁定导出会拒绝它。Python 版本不会影响二进制文件（上面的 3.11 和 3.12）。
* **每个设备一个 lock。** 架构会被检查；同一架构但 SM 数不同的两种设备（一块 MIG 切片、整块 GPU）在没有 GPU 时无法区分：用错 lock 的锁定导出会成功，而 host 在加载时会拒绝它的库条目（"pinned on a device with 30 SMs, but this device has 148"）。
* **每个目录一次导出**：lock 覆盖其目录中的每个文件，所以合并了多个架构的 manifest 的目录不能被锁定。
* lock 不是导入的表（`algos=`、`AlgoTable`、`CudnnTable`）：那些是声明的一部分，也是其 digest 的一部分，由它们生成的条目写着 `"algo_source": "imported"`，因此无法重现一次询问了启发式的导出。lock 记录导出 pin 了什么，无论它是怎么 pin 的，`cublaslt.matmul` 也包括在内（它不接受 `algos=`）。

门禁会在锁定的产物上运行各个 host：`python/tests/rust_gate.py prepare WORK --locked DIR --lock FILE` 从 `DIR`（一次锁定导出，在没有 GPU 的机器上生成，与 lock 对照，并在 lock 记录的 set digest 下回放）取 `locked_graphs.py` 的 plan set，而不是自己导出，于是 Python 的 replay、Rust host 和 C++ host 加载它、运行它的 canary 和用例，`compare` 再把它们的字节与 Python 的对照。
