# 迁移已有模型

[English](../../en/guide/migrate.md) | **简体中文**

你手上有一个能用的模型：一个 PyTorch module，或者一个用 CUDA、C++ 或 Rust 手写的引擎。本页讲怎样把它迁到 tilefish，同时不改变它算出的结果。内容分三部分：先是六步检查清单，然后是大多数移植都会踩的坑，最后是两种常见的起点：一个 torch 模型，以 GPT-2 为完整示例，代码在 [`python/examples/gpt2/`](https://github.com/Kilerd/tilefish/tree/main/python/examples/gpt2)；以及一个手写引擎。请先读 [`tutorial.md`](tutorial.md)：它在一个小 block 上演示了这里用到的每个部件，第 13 步还演示了一个 attention 层。tilefish 不能从 torch 导入模型：你要照着原模型手写一遍前向。带链接的术语在[术语表](glossary.md)里有解释。

## 方法

### 1. 从原始模型出发

- **移植真正在跑的代码，从它的源码出发。** 用今天在跑的代码，不要用论文或别人的重新实现。如果这个模型已经被移植过一次（比如从 Python 移植到 C++），就回到原始版本和完成那次移植的改动：它的算子顺序和那次移植做的融合，就是你要复现的东西，要改也得清楚自己在改什么。
- **写下一次前向**：按顺序列出每个算子、它输入输出的形状和 dtype，以及哪些尺寸在运行时变化（token 数、batch、序列长度）、变化范围是多少。
- **每个尺寸都变成一个 `Dim`。** 从不变化的尺寸是静态的（`Dim("D", 768)`），会编译进去。会变化的尺寸要分桶（`Dim("T", buckets=[64, 256, 1024])`）：[plan](glossary.md#plan)（计划）为每个 [bucket](glossary.md#bucket)（分桶）各有一份启动列表，运行时的尺寸必须恰好等于某个 bucket，库 GEMM（通用矩阵乘）为每个 bucket pin（固定）一个算法。根据产品实际遇到的尺寸挑选 bucket。
- **录一份参考数据**：一个固定的输入，以及每个 module 对它的输出（torch 里用 forward hook，引擎里用调试 dump）。第 4 步拿它来对照。

### 2. 为每个算子选择实现

| 原模型中 | tilefish 中 | 声明方式 | 与原模型的字节是否一致 |
|---|---|---|---|
| 线性层、`addmm`、带权重的 `mm` | 已 pin 的 cuBLASLt GEMM | `@tilefish.library(impl="cublaslt.gemm"` 或 `"cublaslt.gemm_bias", heuristic="torch")`，再加上 torch 的 split-K（K 维切分）开关（`allow_bf16_reduction=True` 等）；`layout=` 取决于权重的存储方式 | 与 torch 一致，bf16、f16 和 f32（关闭 TF32）都是 |
| 引擎 [pin](glossary.md#pin) 了 cuBLASLt 算法的 GEMM | 那个算法 | `algos=[tilefish.AlgoTable(arch, sm_count, cublaslt_version, {(m, n, k, bias): config})]` | 与引擎一致 |
| 卷积 | 已 pin 的 cuDNN 卷积 | `@tilefish.library(impl="cudnn.conv_fwd")`，默认用 torch 的选择；要用引擎的选择，写 `algos=tilefish.CudnnTable(...)` | 与 torch 或引擎一致 |
| 你已有的 kernel（核函数）：Triton、Gluon、CuTe DSL，或编译成 PTX 或 cubin 的 CUDA C++ | 这个 kernel，作为一个 [extern](glossary.md#operator)（外部 kernel） | `@tilefish.extern(triton=...)`、`gluon=`、`cute=`、`ptx=` 或 `cubin=`，带 `symbol=` 和 `block=` | 与 kernel 本身一致：cubin 原样运行，PTX 用 tilefish 固定的 `ptxas` 参数汇编 |
| 你没有源码的融合 kernel（torch 的 SDPA、厂商的 attention） | 你自己写或改写的 Triton kernel | `@tilefish.extern(triton=...)` | 在容差之内 |
| 逐元素运算、类型转换、激活、残差加、bias | 生成，每个[区域](glossary.md#fused-region)融合成一个 kernel | graph（计算图）函数体中的算术，一个算子对一个算子地写；要得到 torch eager 的算术，用 `tilefish.fusion(math="ieee", intermediates="opmath")`，见 [opmath](glossary.md#opmath-and-contraction) | 一个算子对一个算子地写时，与 torch 一致 |
| norm、softmax、归约 | 生成 | 带 `order=` 的 graph 函数体（融合进一个行区域），或 `@tilefish.kernel` | 只有采用原模型的加法顺序时才一致，见 [`order=`、`tilefish.tree(...)`](glossary.md#ordered-sum)；否则在容差之内 |
| embedding、gather、scatter | 生成 | `tilefish.gather_rows`、`tilefish.scatter_rows` | 一致：按位拷贝 |
| reshape、transpose、split、堆叠权重中某一层的权重 | [视图](glossary.md#view)：不拷贝 | `.reshape`、`.permute`、`.split`、`.select`、`x[i]` | 无 |

尽量选能保住原模型字节的实现：这样第 4 步凡是能逐位比较的地方，都可以逐位比较。在 graph 函数体里的算子和 `@tilefish.kernel` 之间，优先用 graph 函数体：融合可以把它和相邻的算子合并，而融合从不跨过 kernel 调用（见教程的[“哪种算子用哪种声明”](tutorial.md#哪种算子用哪种声明)）。每一行的细节见 [`operators.md`](operators.md)、[`lowering.md`](lowering.md) 和 [`fusion.md`](fusion.md)。

### 3. 按原始顺序写 graph，并绑定权重

- **每个前向步骤一个 graph**，或者每个阶段一个：prefill 和 decode 步骤是同一个 [plan set](glossary.md#plan-set-and-shared-arena)（plan 集）里的两个 graph，见 [`plans.md`](plans.md)。
- **原模型的算子，按原模型的顺序，用它的 dtype，在它的舍入点上舍入。** torch 模型里作用在 16 位张量上的每个算子都会对结果舍入；照写这个算子，graph 也会在那里舍入。在 f32 里算完一串运算、只舍入一次会更精确，但那就不是原模型的字节了（见常见陷阱）。
- **布局操作用视图**：对稠密值做 `reshape`，以及 `permute`、`split`、`select`，都不拷贝。读取视图的 extern 把参数声明为 `Strided[...]`，步长作为 `StrideOf` 标量传入；见[视图](glossary.md#view)，教程第 13 步就是这么做的。
- **权重。** `@tilefish.graph(inputs=("idx",))` 说明哪些参数每次调用都会变；其余的是权重，每个宿主程序（host）只绑定一次（`tilefish.runtime.bind_weights`；Rust 是 `PlanRun::bind_weights`）。把各层的权重堆叠成一个张量（`attn_w: Tensor[L, D, 3 * D]`），再取 `attn_w[i]`，它是一个视图：这样签名不会随层数增长。给输出命名（`outputs=("logits",)`）。
- **在笔记本上生成 plan**：`tilefish.plan(graph).describe()` 不需要 GPU，会列出每个 bucket 的每次启动、每个缓冲区和每个偏移。

### 4. 逐层对照原模型验证

在第 1 步的参考数据上做三种比较：

1. **每个算子单独跑，用原模型的输入。** 把原模型中每个算子的输入喂给移植后的对应算子，与原模型的输出比较。`tilefish.run(op, ...)` 运行单个算子；写成 graph 函数体代码的函数（比如 layer norm）作为一个小 graph 单独运行。这样能看出哪些算子给出原模型的字节、哪些在容差之内，不受前面算子漂移的影响。
2. **plan 里的每一层。** `tilefish.run(graph, ..., taps={"t12": tensor})` 在写某个缓冲区的步骤之后，把 plan 的这个缓冲区拷进你的张量，这就是 [tap](glossary.md#tap)（观测点）：看到的正是你将要交付的那个 plan 的中间值，plan 本身不变。缓冲区的名字不由你来起，它们按产生的顺序叫 `t0`、`t1`……：从 `plan.steps(T=...)` 读出每个算子写哪个缓冲区，教程第 13 步演示了这一点，`verify.py` 的 `plan_taps` 则对整个模型这样做。把每个中间值与原模型中该算子的输出比较：这就是一整次前向的漂移。
3. **输出**，用产品关心的指标比较（这里是 logits，以及贪心选出的下一个 token 有多少次一致）。

**逐字节一致，还是容差。** 在移植以同样顺序执行同样算术的地方，可以期待原模型的字节：`heuristic="torch"` 或导入的 pin 下的 GEMM、照 torch 的数学函数一个算子对一个算子写的逐元素代码、gather，以及用原模型自己的 kernel 做成的 extern。在加法顺序不同（layer norm、softmax、你自己写的 attention kernel）或者用了另一个 `exp` 的地方，只能期待在容差之内。**用原模型对比它自己来定容差**：在原模型自己的两种配置下各跑一次（torch 的 eager attention 对比它的 SDPA，或用两种编译器构建的引擎），取两者的差距；移植落在这个差距之内，就和原模型与它自己一样接近。

**从不一致处往回找。** tap 告诉你漂移第一次突然变大的是哪个算子。用原模型的输入单独运行这个算子：如果单独运行就不同，说明这个算子与原模型的不一样，可能是舍入点、加法顺序、被舍入到 bf16 的常量、只有一边把 `a * b + c` 合并成了一条 FMA，或者 `math="fast"`；如果单独运行一致，说明是它的输入更早就漂移了，那就往上移一个算子。在融合区域内部，`tilefish.fusion(grouping="none")` 让每个算子各自成为一个 kernel，`tilefish.barrier(x)` 给某一个值单独一个缓冲区；融合从不改变任何字节，所以两种做法显示的值都一样，见[融合区域](glossary.md#fused-region)。`tilefish.runtime.run_step(graph, i, buffers, mode="replay", plan=..., pin=...)` 用生产环境的 pin，在你的张量上回放（replay）导出的 plan 中的一个步骤。

### 5. 部署

- **导出**：每种目标 GPU 导出一次，`p = tilefish.runtime.export(graph, "build/")`（传入一组 graph 就导出一个 plan set），并在宿主程序中 [pin](glossary.md#pin) 住 `p.digest`，写在代码或配置里：如果目录中的文件不是这个 digest（摘要）覆盖的那些，宿主程序就会拒绝它。交付这个目录；或者提交一份 [lock](glossary.md#lock)（锁定表），在 CI 或镜像构建中、在没有 GPU 的 Linux 机器上导出（[`locked-export.md`](locked-export.md)）。
- **接入宿主程序**：Python 用 `bind_weights(...).run(x)`，用 `capture(...)` 捕获成 CUDA graph；Rust 用 `LaunchPlan::load`、`instantiate_all`、`bind_weights`、`launch`、`capture`（[`rust.md`](rust.md)）；C++ 是同样的调用（[`cpp.md`](cpp.md)）。
- **放在开关后面上线，并做影子运行**：
  1. 在旧路径旁边加上 tilefish 路径，放在一个默认关闭的开关后面；模型有多个阶段时（比如一个 encoder 和一个 decoder），每个阶段一个开关，各自单独上线。
  2. 在 **双跑模式（dual mode）** 下，仍由旧路径返回结果。tilefish 路径在旁边用同一个输入运行；比较两个输出（按字节，或按第 4 步的容差）并计数，不一致时连同输入一起记日志，以便离线复现。tilefish 路径失败绝不会让请求失败。
  3. 在每种目标 GPU 上、用真实流量跑双跑模式，直到计数器干净为止。然后把 tilefish 设为默认，旧路径作为回退，最后再删掉旧路径。

### 6. 到这时才考虑性能

先测量，再改动；一次只改一处，然后重新验证（第 4 步）。

- **时间花在哪里**：`tilefish.profile_plan(graph, "build/", pin=..., bucket={...}, out="timing.json")` 为 plan 的每个步骤计时，`tilefish-explain build/ --graph G --advise --timing timing.json` 按耗时给步骤排序，并列出哪些可以合成一个 kernel、为什么现在还不是一个，以及该怎么做（[`../advise.md`](../advise.md)）。
- **融合** 默认开启（`tilefish.fusion()`，版本 2）：调用之间的算术变成生成的 kernel；layer norm 和它前面的残差加合成一个 kernel，它写出的字节与这些算子逐个执行时写出的完全相同。cuBLASLt GEMM 的 bias、ReLU 或残差加可以在库里完成（`epilogues="library"`），extern 也可以通过 `tilefish.hook` 在自己的 kernel 里完成它的 [epilogue](glossary.md#epilogue-and-hook)（尾部）：见 [`fusion.md`](fusion.md)。
- **手写 kernel**：给耗时占大头的算子手写 kernel，作为 extern 接入；probe（探针）可以给一个 kernel 内部的各个阶段计时（[`../instrument.md`](../instrument.md)）。
- **内存与启动**：`export(..., reuse=True)` 让中间值共享字节；`capture` 把 plan 放进 CUDA graph。

每一处数值上的改变都对应一项声明（`tilefish.fusion` 的某种模式、一张导入的表、一个 kernel），所以它包含在 digest 里；没有声明，字节就不会变。

## 常见陷阱

**bucket 要求精确匹配，而填充可能改变归约。** plan 只按 bucket 的精确尺寸运行；其他尺寸会被拒绝，不会被自动填充。100 个 token 的请求要先由你填充，才能在 256 的 bucket 里运行；而只有在没有任何算子把填充行混进真实行时，填充才无害。逐行的算子（GEMM、沿特征维的 norm、逐元素代码）和因果 attention（query 从不读更靠后的 key）对右侧填充是安全的：GPT-2 示例检查了真实位置的 logits 与填充的内容无关。对 token 求均值、非因果 attention、沿被填充的轴做 softmax、batch 统计量则不安全：要用真实数量对它们做掩码，这个数量是一个[设备标量](glossary.md#device-scalar)，即 `n: DevScalar[i32]` 和 `tilefish.iota(x, axis) < tilefish.load(n)`（[`operators.md`](operators.md)、[`lowering.md`](lowering.md)）。填充行的结果是垃圾值，不要读。bucket 还决定了 GEMM 的算法：256 行的 GEMM 算出的那些行，不一定是 torch 对 100 行算出的字节。

**并非每个算子都接受视图。** reshape、permute、split 或 select 得到的是[视图](glossary.md#view)。生成的代码就地读取视图；声明的算子只有在参数注明时才接受视图（extern 上的 `Strided[...]`）；库 GEMM 只接受连续张量，堆叠权重中某一层的权重就是连续的。在其他任何地方传入带步长的视图，都会在调用处被拒绝，并告诉你该怎么做：

```text
p: argument 'a' is a strided view (View[T, 64, bf16]); this parameter takes a contiguous tensor: pass the unsplit tensor, compute from the view
(x + 0 is a contiguous copy), or have an extern declare the parameter Strided[...] (a chunk that does not start on a 16-byte boundary is a view too)
```

`tilefish.contiguous(view)` 把它物化，这是一次拷贝，plan 里多一个步骤；把参数声明为 `Strided` 的 extern 则就地读取它，就像 GPT-2 的 attention 读取 q、k 和 v 那样。

**舍入点与类型转换。** torch 中作用在 bf16 或 f16 张量上的每个算子都会对结果舍入，五个算子就舍入五次；tilefish 在 IR 指定的地方舍入，每个算子舍入到它自己的 dtype。按原模型的 dtype 一个对一个地写出它的算子，字节自然一致。决定字节的细节有三个：

- Python 标量：对 bf16 的 `x`，torch 在 f32 中计算 `0.044715 * x`，只舍入一次；tilefish 默认先把标量舍入到 bf16，`tilefish.fusion(intermediates="opmath")` 则按 torch 的方式做，见 [opmath](glossary.md#opmath-and-contraction)；
- f32 数学函数：torch 的 kernel 编译时不开 fast math；`math="ieee"`（可按 graph、kernel 或算子设置）给出 CUDA 的 `expf`、`tanhf`、`rsqrtf` 和 IEEE 除法；
- 合并成 FMA：把 `a * b + c` 算成一条 FMA，只舍入一次，见 [contraction](glossary.md#opmath-and-contraction)。graph 函数体从不这样做，`a * b + c` 会舍入两次，除非 `tilefish.fma` 或 `fp_contract="mul-add"` 明确要求；而原模型的融合 kernel（比如 layer norm）可能会这样做。

整数次幂是个经典的坑：CUDA 上的 `torch.pow(x, 3.0)` 在张量自身的类型里计算 `x * x * x`，在 bf16 中会舍入两次。

**Autocast。** 在 `torch.autocast` 下，每个算子以 autocast 的列表给它指定的 dtype 运行（矩阵乘和卷积用 16 位；layer norm、softmax、求和以及许多逐点运算用 f32；输入类型混合的算子用最宽的类型），而模型代码里没有任何地方写明是哪一种。要么记录下 autocast 实际做了什么：在 autocast 下跑一次模型，用 forward hook 打印每个 module 输出的 dtype，再把这些类型转换写进 graph；要么统一用一种 dtype 移植模型（`model.to(torch.bfloat16)`）并与之比较，GPT-2 示例就是这么做的。

**依赖数据的控制流放不进 plan。** plan 是每个 bucket 一份静态的启动列表。`if x.max() > t:`、循环直到某个 token 是 EOS、`nonzero`、每个 expert 分到的 token 数可变的路由、提前退出：这些都不是步骤。把这些决策留在宿主程序里，放在两次 plan 运行之间（decode 循环、采样）；把可变的数量做成分桶的尺寸，或者设备标量加掩码；或者每个分支一个 graph，放在同一个 plan set 里。

**Decode 与 KV cache。** decode 步骤原地更新状态，并读取一个每步都在移动的位置。调用方持有的 cache 是一个 [`InOut[...]`](glossary.md#out-and-inout) 参数，由一个把新行写进去的 extern 或 kernel 来写；只有 plan 自己用的状态可以是 [carried buffer](glossary.md#carried-buffer)（携带缓冲区），即 `@tilefish.graph(carried=("h",))`，由 [arena](glossary.md#arena) 在一个 plan set 的各个 plan 之间保存，arena 是 plan 一次性分配的那块设备内存；位置和有效长度是设备标量（`DevScalar[i32]`），所以一个 plan、一个 CUDA graph 就能服务每一步。prefill 和 decode 是同一个 plan set 中的两个 graph，位于同一个[共享 arena](glossary.md#plan-set-and-shared-arena) 上（[`plans.md`](plans.md)：plan set、共享 arena、carried buffer；[`operators.md`](operators.md)：设备标量）。GPT-2 示例只移植了 prefill，即一整个 prompt。

## 从 torch 模型出发：GPT-2 完整示例

参考实现是 Hugging Face transformers 的 `GPT2LMHeadModel`（`openai-community/gpt2`，124M 参数），eval 模式，分别用 bf16（`model.to(torch.bfloat16)`）和 f32。移植是手写的，一个 module 对一个 module；早先一次实验参考过 nanoGPT 的模型，但这里没有拷贝它的任何代码：

| 文件 | 内容 |
|---|---|
| [`model.py`](https://github.com/Kilerd/tilefish/blob/main/python/examples/gpt2/model.py) | 移植本身：`build(Config(), tilefish.bf16)` 返回 graph 及其算子；不依赖 torch，也不依赖 Triton |
| [`attention.py`](https://github.com/Kilerd/tilefish/blob/main/python/examples/gpt2/attention.py) | 用 Triton 写的因果 flash-attention kernel，唯一一个没有采用 torch 的 kernel 的算子 |
| [`verify.py`](https://github.com/Kilerd/tilefish/blob/main/python/examples/gpt2/verify.py) | 第 4 步：每个算子单独比较、通过 tap 比较每一层、logits、填充 |
| [`export.py`](https://github.com/Kilerd/tilefish/blob/main/python/examples/gpt2/export.py) | 第 5 步：导出、Python 的回放、Rust 宿主程序读取的文件、计时 |
| [`runner/`](https://github.com/Kilerd/tilefish/tree/main/python/examples/gpt2/runner) | Rust 宿主程序：plan、只绑定一次的权重、每个用例与 Python 的回放对照 |

`python/tests/test_example_gpt2.py` 不用 GPU 就为完整模型生成 plan；有 GPU 时，它用一个小的随机 `GPT2LMHeadModel` 在 bf16 和 f32 下检查移植。

要运行它，你需要仓库的一份克隆（Rust runner 通过路径依赖 crate）、教程第 1 步装好的环境，以及测试过的那个版本的 transformers：

```sh
git clone https://github.com/Kilerd/tilefish && cd tilefish/python/examples
pip install "transformers==5.24.1"
```

### 算子对应表

| transformers（module、torch 算子） | 移植 | 字节（bf16 和 f32） |
|---|---|---|
| `wte(input_ids) + wpe(arange(T))` | 两次 `tilefish.gather_rows` 加一次加法，写在 graph 函数体里 | 与 torch 一致 |
| `ln_1`、`ln_2`、`ln_f`：`nn.LayerNorm` | `layer_norm`：两个有序均值（`tilefish.tree(256)`）、`rsqrt`、仿射收尾；与它前面的残差加融合 | 容差（加法顺序不同） |
| `c_attn`、`c_proj`、`c_fc`、`mlp.c_proj`：`Conv1D`，即 `W` 按 `[in, out]` 存储的 `torch.addmm(b, x, W)` | `cublaslt.gemm_bias`、`layout="NN"`、`heuristic="torch"` | 与 torch 一致 |
| `.split(D, dim=2)`、`.view(...).transpose(1, 2)` | `qkv.reshape(T, 3, H, HD).select(1, j).permute(1, 0, 2)`：三个视图 | 不拷贝 |
| `scaled_dot_product_attention(is_causal=True)` | 读取这三个视图的 Triton flash-attention extern | 容差（另一个 kernel） |
| `NewGELUActivation`：八个 torch 算子 | `gelu_new`：同样的八个算子，在 `intermediates="opmath"` 和 `math="ieee"` 下 | 与 torch 一致 |
| 残差加 | graph 函数体中的 `x + a` | 与 torch 一致 |
| `lm_head`（与 `wte` 共享权重，没有 bias）：`x @ wte.T` | `cublaslt.gemm`、`heuristic="torch"` | 与 torch 一致 |

一层的 graph，各层的权重是堆叠张量的视图：

```python
def block(x, i, w):
    """``GPT2Block`` ``i``: ``x + attn(ln_1(x))``, then ``x + mlp(ln_2(x))``."""
    q, k, v = heads(c_attn(layer_norm(x, w["ln_1_w"][i], w["ln_1_b"][i]), w["attn_w"][i], w["attn_b"][i]))
    x = x + attn_proj(attention(q, k, v), w["attn_proj_w"][i], w["attn_proj_b"][i])
    h = c_fc(layer_norm(x, w["ln_2_w"][i], w["ln_2_b"][i]), w["fc_w"][i], w["fc_b"][i])
    return x + mlp_proj(gelu_new(h), w["mlp_proj_w"][i], w["mlp_proj_b"][i])
```

以及照 transformers 的写法写出的 GELU：`0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))`。

```python
def gelu_new(x):
    x3 = x * x * x
    inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x3)
    th = tilefish.tanh(inner.to(f32)).to(dt)
    return 0.5 * x * (1.0 + th)
```

整个模型不用 GPU 就能生成 plan：每个 bucket 98 个步骤，其中有 49 个已 pin 的 cuBLASLt GEMM（每层四个，加上 `lm_head`）、12 次 attention 启动和 37 个融合区域：embedding 连同第一个 layer norm，然后每层的 GELU 和两次残差加，各自连同它后面的 layer norm。

### 验证

在 `python/examples` 目录下运行，第一次运行时会从 Hugging Face 下载权重：

```sh
python -m gpt2.verify --dtype bf16 --tokens 256
```

```text
GPT-2 12 layers, bf16, T = 256, openai-community/gpt2; torch 2.9.1+cu128, NVIDIA B300 SXM6 AC MIG 1g.67gb
1. each op alone, on torch's input:
  embed        identical   max rel 0.0e+00
 layer 0:
  ln_1         100.00% equal   max rel 2.8e-07
  c_attn       identical   max rel 0.0e+00
  attention     92.28% equal   max rel 3.5e-03
  attn_proj    identical   max rel 0.0e+00
  ln_2         100.00% equal   max rel 4.2e-07
  c_fc         identical   max rel 0.0e+00
  gelu         identical   max rel 0.0e+00
  mlp_proj     identical   max rel 0.0e+00
  residual     identical   max rel 0.0e+00
 layer 11:
  ln_1         100.00% equal   max rel 9.1e-08
  c_attn       identical   max rel 0.0e+00
  attention     94.96% equal   max rel 2.3e-03
  attn_proj    identical   max rel 0.0e+00
  ln_2         100.00% equal   max rel 6.5e-04
  c_fc         identical   max rel 0.0e+00
  gelu         identical   max rel 0.0e+00
  mlp_proj     identical   max rel 0.0e+00
  residual     identical   max rel 0.0e+00
  ln_f         100.00% equal   max rel 4.3e-07
  lm_head      identical   max rel 0.0e+00
2. each layer inside the plan (taps), against torch:
  layer  0  max rel  ln_1: 2.8e-07  attention: 3.5e-03  gelu: 3.1e-03  out: 1.5e-03
  layer  1  max rel  ln_1: 5.6e-03  attention: 7.5e-03  gelu: 5.6e-03  out: 2.1e-04
  layer  2  max rel  ln_1: 5.1e-03  attention: 2.3e-02  gelu: 3.0e-03  out: 2.0e-04
  layer  3  max rel  ln_1: 7.8e-03  attention: 6.1e-02  gelu: 2.2e-02  out: 3.8e-04
  layer  4  max rel  ln_1: 1.5e-02  attention: 3.3e-02  gelu: 1.2e-02  out: 2.7e-04
  layer  5  max rel  ln_1: 8.2e-03  attention: 2.6e-02  gelu: 2.1e-02  out: 1.7e-04
  layer  6  max rel  ln_1: 8.7e-03  attention: 2.5e-02  gelu: 1.9e-02  out: 1.7e-04
  layer  7  max rel  ln_1: 9.2e-03  attention: 2.8e-02  gelu: 1.5e-02  out: 2.5e-04
  layer  8  max rel  ln_1: 1.5e-02  attention: 1.7e-02  gelu: 1.5e-02  out: 2.5e-04
  layer  9  max rel  ln_1: 1.2e-02  attention: 2.2e-02  gelu: 1.6e-02  out: 3.6e-04
  layer 10  max rel  ln_1: 1.4e-02  attention: 2.2e-02  gelu: 1.5e-02  out: 5.0e-04
  layer 11  max rel  ln_1: 1.2e-02  attention: 4.0e-02  gelu: 2.0e-02
  ln_f          15.27% equal   max rel 5.9e-02
3. logits [256, 50257], max |logit| 324:
  tilefish     67.3% of the elements equal, max |diff| 16 (rel 4.9e-02); argmax agrees at 253 of 256 positions (where not, torch's two best logits are at most 1 apart)
  torch eager  66.7% of the elements equal, max |diff| 9.81 (rel 3.0e-02); argmax agrees at 244 of 256 positions (where not, torch's two best logits are at most 1 apart)
4. padding: 219 tokens padded to the bucket T = 256 with zeros, then with random ids: the logits of the 219 real positions are identical
```

怎么读：

- **检查 1**：在 torch 的输入上，embedding、五个 GEMM、GELU 和残差加都与 torch 逐字节一致。layer norm 的加法顺序与 torch 不同，少数元素有差异（"100.00% equal" 是一个略小于 1 的比例四舍五入后的结果）；attention kernel 不是 torch 的，5% 到 8% 的元素不同，最多差它最大值的 3.5e-3，约一个 bf16 步长。
- **检查 2**：在 bf16 下，这些差异会随层数增大（一个 bf16 步长是数值的 2**-8），任何两种实现之间都会这样。
- **检查 3** 给出了参照：torch 自己的 eager attention 与 torch 的 SDPA 之间的距离，和移植与 SDPA 的距离一样（logits 相等的比例 67% 对 67%），而且它在贪心 token 上与 SDPA 一致的次数更少（256 个位置中 244 对 253）；在移植与 torch 不一致的位置，最好的两个 token 相差不到一个 bf16 步长。
- **检查 4**：右侧填充到 bucket 的尺寸不改变真实位置的 logits，所以 219 个 token 的 prompt 可以在 256 的 bucket 里运行。

在 f32 下（`--dtype f32`，两边都关闭 TF32），同样那些算子与 torch 逐字节一致，layer norm 和 attention 在最后几位上不同，相对误差 1e-7 到 1e-6，logits 的相对误差在 1e-5 之内：

| prompt | dtype | logits：tilefish 对比 torch（SDPA） | torch eager 对比 torch（SDPA） |
|---|---|---|---|
| T = 64 | bf16 | rel 8.1e-3，argmax 64 个中 64 个 | rel 1.1e-2，argmax 64 个中 62 个 |
| T = 256 | bf16 | rel 4.9e-2，argmax 256 个中 253 个 | rel 3.0e-2，argmax 256 个中 244 个 |
| T = 1024 | bf16 | rel 2.2e-1，argmax 1024 个中 1016 个 | rel 2.4e-1，argmax 1024 个中 1010 个 |
| T = 64 | f32 | rel 1.1e-6，argmax 64 个中 64 个 | rel 9.5e-7，argmax 64 个中 64 个 |
| T = 256 | f32 | rel 1.2e-5，argmax 256 个中 256 个 | rel 6.9e-6，argmax 256 个中 256 个 |
| T = 1024 | f32 | rel 1.5e-5，argmax 1024 个中 1024 个 | rel 1.4e-5，argmax 1024 个中 1024 个 |

（"rel" 是最大差值除以最大的 logit。GPT-2 的激活里有少数几个非常大的通道，所以在 bf16 下，一次完整的 1024 token 前向，在几百大小的 logits 上差值能达到几十；torch 对比它自己时如此，移植对比 torch 时也如此。）

### 导出、回放与 Rust 宿主程序

`gpt2.export` 把导出结果写到 `build/plan/`，用 `reuse=True` 导出，所以中间值共享字节；把 digest 写到 `build/plan.pin`；把 Rust 宿主程序要读的东西写到 `build/weights/`、`build/cases/` 和 `build/cases.json`：

```sh
python -m gpt2.export build/ --dtype bf16 --bench
export LD_LIBRARY_PATH=$(python -c "import nvidia.cublas as m; print(m.__path__[0])")/lib:$LD_LIBRARY_PATH   # cuBLASLt, as in the tutorial
cargo run --release --manifest-path gpt2/runner/Cargo.toml -- build/ $(cat build/plan.pin)
```

```text
exported <Plan 'gpt2': 3 buckets, 98 steps, arena 27394048 bytes, digest b12348bf2613> in 13 s: per bucket 98 steps, 49 cuBLASLt GEMMs and 49 kernels; arena 26.1 MiB; pin b12348bf2613db65781dfa0611a0609861d56f9d812194a34080722f0be1b676
T=64: replay equals jit: True; ms per forward: tilefish (CUDA graph) 0.735, torch eager 2.317
T=256: replay equals jit: True; ms per forward: tilefish (CUDA graph) 1.511, torch eager 2.309
T=1024: replay equals jit: True; ms per forward: tilefish (CUDA graph) 5.837, torch eager 6.661
```

```text
loaded, verified and bound in 0.45 s
T=64: logits identical to Python's replay (launch), identical (CUDA graph); ms per forward: launch 0.772, graph 0.737
T=256: logits identical to Python's replay (launch), identical (CUDA graph); ms per forward: launch 1.553, graph 1.513
T=1024: logits identical to Python's replay (launch), identical (CUDA graph); ms per forward: launch 5.893, graph 5.844
```

导出耗时 13 s，因为每个 bucket 上的融合区域都要在设备上与它们的算子对照检查；它的 plan 在三个 bucket 上共需要 26 MiB 的 arena。Python 回放这些文件的结果等于 `jit`，Rust 宿主程序的 logits 与 Python 的回放逐字节一致，无论是直接启动还是通过 CUDA graph。f32 下同样成立；一次前向耗时 2.9、7.7 和 31.0 ms（torch eager：3.1、7.8 和 28.5 ms）。

### 性能，到这时才考虑

上面的计时针对的是验证过的移植：B300 MIG 切片（sm_103），batch 1，输出每个位置的每个 logit（与 `GPT2LMHeadModel` 的返回一样），对比的是 torch eager，不是 `torch.compile`。看看 T = 1024 时时间花在哪里。profile 会回放 plan，advisor（建议器）读取它的计时结果；下面的输出是报告的开头，即按类别和按算子统计的耗时：

```sh
python -c "import tilefish; from gpt2.model import Config, build; tilefish.profile_plan(build(Config(), tilefish.bf16).gpt2, 'build/plan', pin=open('build/plan.pin').read().strip(), bucket={'T': 1024}, out='timing.json')"
tilefish-explain build/plan --graph gpt2 --advise --timing timing.json
```

```text
time by class (measured | roofline estimate):
  library        49 steps      4488.6 us  76.9%  |      555.2 us  66.1%  623.44 MiB
  fused          37 steps       520.1 us   8.9%  |      237.8 us  28.3%  364.70 MiB
  opaque         12 steps       831.5 us  14.2%  |       47.0 us   5.6%  72.00 MiB
  total          98 steps      5840.2 us

time by op (the ten longest):
      3769.9 us     1 steps  library      lm_head
       831.5 us    12 steps  opaque       attention
       261.5 us    23 steps  fused        fused_2e67dfcdad82
       235.2 us    12 steps  fused        fused_53cc0b95fa4f
       235.0 us    12 steps  library      c_fc
       207.3 us    12 steps  library      c_attn
       189.1 us    12 steps  library      mlp_proj
        87.3 us    12 steps  library      attn_proj
        13.1 us     1 steps  fused        fused_bf897d3263df
        10.3 us     1 steps  fused        fused_fda4509b2879
```

一个 GEMM，`lm_head`，就占了前向的 65%：`1024 x 50257 x 768` 只跑到约 21 TFLOP/s。`N = 50257` 是奇数，而同样的乘积在 `N = 50304`（64 的倍数）时，在 torch 中只需 0.24 ms，而不是 3.77 ms（`torch.mm`，在同一个切片上测得）。所以要填充词表：`Config(pad_vocab=64)` 给 `wte` 补零行到 50304，并返回真实的 50257 列，这多一个拷贝步骤。这改动了模型，所以保留之前要再验证一遍（第 4 步）：

```sh
python -m gpt2.verify --dtype bf16 --tokens 256 --pad-vocab 64
python -m gpt2.export build-pad/ --dtype bf16 --bench --pad-vocab 64
```

检查 1 和检查 3 中变化的行，以及导出结果：

```text
  lm_head       99.99% equal   max rel 6.2e-03
3. logits [256, 50257], max |logit| 324:
  tilefish     67.3% of the elements equal, max |diff| 16 (rel 4.9e-02); argmax agrees at 253 of 256 positions (where not, torch's two best logits are at most 1 apart)
```

```text
exported <Plan 'gpt2': 3 buckets, 99 steps, arena 116260864 bytes, digest 945f50a088ef> in 14 s: per bucket 99 steps, 49 cuBLASLt GEMMs and 50 kernels; arena 110.9 MiB; pin 945f50a088efa8b668335c75509ebdd4e5bbb0aface615de4164c31c15e55c10
T=64: replay equals jit: True; ms per forward: tilefish (CUDA graph) 0.851, torch eager 2.387
T=256: replay equals jit: True; ms per forward: tilefish (CUDA graph) 1.166, torch eager 2.213
T=1024: replay equals jit: True; ms per forward: tilefish (CUDA graph) 3.028, torch eager 6.644
```

两次导出、两种 dtype 下每次前向的毫秒数；四种情况下，Rust 宿主程序的 logits 都与 Python 的回放一致：

| | bf16，T = 64 | T = 256 | T = 1024 | f32，T = 64 | T = 256 | T = 1024 |
|---|---|---|---|---|---|---|
| 验证过的移植 | 0.735 | 1.511 | 5.837 | 2.894 | 7.732 | 31.021 |
| `pad_vocab=64` | 0.851 | 1.166 | 3.028 | 3.422 | 8.224 | 31.779 |
| torch eager | 2.317 | 2.309 | 6.661 | 3.052 | 7.804 | 28.525 |

所以这个改动是一个两边都有代价的取舍。bf16 下，`lm_head` 换了一个 cuBLASLt 算法，不再与 torch 逐字节一致（T = 256 时 99.99% 的元素相等，T = 1024 时 89%，差异都在一个 bf16 步长之内），而 logits 与 torch 的接近程度和以前一样（argmax 256 个中 253 个一致，T = 1024 时 1024 个中 1021 个）；它在 T = 256 时快 1.3 倍，T = 1024 时快 1.9 倍，T = 64 时更慢，而且填充后的 logits 需要 111 MiB 而不是 26 MiB 的 arena。f32 下 `lm_head` 仍与 torch 逐字节一致，这个改动让每个 bucket 都变慢。对 256 个 token 及以上的 bf16 prompt 保留它；f32 不要用它。

接下来是 attention kernel（14%），它的速度取决于 kernel 本身；然后是 `c_fc` 之后的 GELU。报告的其余部分（这里没有列出）把这个 GELU 列为可以放进 GEMM 里执行的 [epilogue](glossary.md#epilogue-and-hook)，前提是这个 GEMM 是你自己写的、带 `tilefish.hook` 的 extern；已 pin 的 cuBLASLt GEMM 目前不支持 GELU epilogue（[`fusion.md`](fusion.md)、[`../advise.md`](../advise.md)）。

### 这个示例没有做什么

它是一次 prefill：整个 prompt，batch 1，输出每个位置的 logits。生成文本还需要带 KV cache 的 decode 步骤（见常见陷阱），以及宿主程序里的采样循环。支持 batch 需要增加一个维度，并为长度不同的 prompt 加上填充掩码。

## 从手写的 CUDA、C++ 或 Rust 引擎出发

引擎已经选好了它的 kernel、库算法和缓冲区。这三样都保留下来，让移植算出与引擎相同的字节，再让 tilefish 接管类型、检查、启动计划和宿主程序。

1. **清点一次前向**：按顺序列出每次启动及其 grid、block、共享内存和参数，对一步做一次 profiler trace 就能列出来；每个缓冲区及其大小、哪些被复用、哪些被原地更新；以及每个库调用和它 pin 的算法（cuBLASLt `cublasLtMatmulAlgo_t` 的属性、cuDNN 的 engine 配置）。
2. **原样接入 kernel。** CUDA C++：取引擎的 cubin，或用引擎的编译参数构建它的 PTX，然后声明 `@tilefish.extern(cubin={"sm_103": "k.cubin"}, symbol=..., block=..., grid=...)`（或 `ptx=`），按顺序列出它的 C 参数：指针、`Dim` 标量、`const[i32]` 固定参数，它从设备内存读取的计数器用 `DevScalar`，它不用的指针用 `Null`（[`MayAlias` 与 `Null`](glossary.md#mayalias-and-null)）；详见 [`operators.md`](operators.md) 中预构建的二进制文件。Triton 或 CuTe DSL kernel：`triton=`、`cute=`。cubin 就是同一份机器码，所以字节相同。
3. **导入库的 pin**：cuBLASLt 算法作为 `AlgoTable`（九个配置属性，或者 pin 的 64 字节的十六进制），cuDNN 作为 `CudnnTable`。不是这张表所对应的设备会被拒绝，绝不会转交给启发式。
4. **把 graph 写成引擎的启动列表。** 引擎原地更新的缓冲区是 `InOut`，或者一个 `MayAlias` 其输入的 `Out`；阶段之间的状态是 [carried buffer](glossary.md#carried-buffer)；kernel 从设备内存读取的标量是设备标量。引擎在 kernel 之间算的东西，可以保留为 extern，也可以改成生成的代码：用 `order=`、`tilefish.fma` 和 `math="ieee"` 复现引擎的加法顺序，或者接受一个容差。
5. **对照引擎的 dump 验证**：在引擎里加一个调试开关，对一个固定的输入，每次启动后把每个缓冲区写出来；把它们加载成 torch 张量，与 plan 的 tap 比较（第 4 步）。二进制文件就是引擎原有那个的算子，结果应当完全一致；`run_step` 用生产环境的 pin，在引擎的缓冲区上回放导出 plan 的一个步骤。
6. **用宿主程序（Rust 或 C++）替换引擎的启动代码**，配合第 5 步的影子运行，并保留旧路径，直到计数器干净为止。

## 接下来读什么

- [`tutorial.md`](tutorial.md)：在一个小 block 上演示本页的每个部件，从安装一直到 Rust 和 C++，还有一个 attention 层。
- [`glossary.md`](glossary.md)：本页的所有术语。
- [`operators.md`](operators.md)、[`lowering.md`](lowering.md)、[`fusion.md`](fusion.md)、[`rewrites.md`](rewrites.md)：每个算子可以是什么，以及它的数值语义。
- [`plans.md`](plans.md)：tap、plan set、共享 arena、carried buffer、单独运行一个步骤。
- [`build.md`](build.md) 和 [`locked-export.md`](locked-export.md)：pin、可复现的导出、不用 GPU 的导出。
- [`../advise.md`](../advise.md) 和 [`../instrument.md`](../instrument.md)：时间花在哪里。
