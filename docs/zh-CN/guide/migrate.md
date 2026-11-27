# 迁移已有模型

[English](../../en/guide/migrate.md) | **简体中文**

你有一个能工作的模型：一个 PyTorch module，或一个用 CUDA、C++ 或 Rust 手写的引擎。本页给出把它迁移到 tilefish、同时不丢掉它所计算的东西的方法。先是一份六步的清单，然后是大多数移植都会踩到的陷阱，最后是两种常见的起点：一个 torch 模型，以 GPT-2 为完整示例，代码在 [`python/examples/gpt2/`](https://github.com/Kilerd/tilefish/tree/main/python/examples/gpt2) 中；以及一个手写的引擎。请先读 [`tutorial.md`](tutorial.md)：它在一个小 block 上展示了这里用到的每一个部件。

## 方法

### 1. 从原始模型出发

- **从源码移植真正在运行的东西。** 取今天在运行的代码，而不是一篇论文或一份重新实现。如果这个模型已经被移植过一次（比如从 Python 移植到 C++），就回到原始版本，以及完成那次移植的改动：它的算子顺序和那次移植所做的融合，正是你要复现的东西，或者要在清楚后果的前提下改变的东西。
- **写下一次前向步骤**：按顺序列出每个算子、它的输入和输出的形状与 dtype，以及哪些尺寸在运行时变化（token 数、batch、序列长度）、在什么范围内变化。
- **每个尺寸都成为一个 `Dim`。** 从不变化的尺寸是静态的（`Dim("D", 768)`），会被编译进去。会变化的尺寸要分桶（`Dim("T", buckets=[64, 256, 1024])`）：每个 bucket（分桶）一个 plan（计划），一次运行必须恰好是一个 bucket，库 GEMM（通用矩阵乘）为每个 bucket pin（固定）一个算法。根据产品实际遇到的尺寸来挑选 bucket。
- **记录一份参考**：一个固定的输入，以及每个 module 对它的输出（在 torch 中用 forward hook（前向钩子），在引擎中用调试 dump）。第 4 步会与它对照。

### 2. 为每个算子选择实现

| 原模型中 | tilefish 中 | 声明方式 | 与原模型相比的字节 |
|---|---|---|---|
| 线性层、`addmm`、带权重的 `mm` | 已 pin 的 cuBLASLt GEMM | `@tilefish.library(impl="cublaslt.gemm"` 或 `"cublaslt.gemm_bias", heuristic="torch")`，以及 torch 的 split-K（K 维切分）显式开启项（`allow_bf16_reduction=True` 等）；`layout=` 取决于权重的存储方式 | torch 的字节，bf16、f16 和 f32（关闭 TF32）都是 |
| 引擎 pin 了 cuBLASLt 算法的 GEMM | 那个算法 | `algos=[tilefish.AlgoTable(arch, sm_count, cublaslt_version, {(m, n, k, bias): config})]` | 引擎的字节 |
| 卷积 | 已 pin 的 cuDNN 卷积 | `@tilefish.library(impl="cudnn.conv_fwd")`，默认是 torch 的选择；引擎的选择用 `algos=tilefish.CudnnTable(...)` | torch 的或引擎的字节 |
| 你已有的 kernel（核函数）：Triton、Gluon、CuTe DSL，或编译成 PTX 或 cubin 的 CUDA C++ | 那个 kernel | `@tilefish.extern(triton=...)`、`gluon=`、`cute=`、`ptx=` 或 `cubin=`，带 `symbol=` 和 `block=` | kernel 自己的字节（cubin 原样运行；PTX 用 tilefish 固定的 `ptxas` 参数汇编） |
| 你没有源码的融合 kernel（torch 的 SDPA、厂商的 attention） | 你编写或改写的 Triton kernel | `@tilefish.extern(triton=...)` | 在容差之内 |
| 逐元素运算、类型转换、激活、残差加、bias | 生成，并融合成每个区域（region）一个 kernel | graph（计算图）函数体中的算术，逐个算子对应；`tilefish.fusion(math="ieee", intermediates="opmath")` 对应 torch eager 的算术 | 逐个算子对应地写时，是 torch 的字节 |
| norm、softmax、归约 | 生成 | 带 `order=` 的 graph 函数体（融合进一个行区域），或一个 `@tilefish.kernel` | 只有采用原模型的加法顺序（`order=`、`tilefish.tree(...)`）时才是原模型的字节；否则在容差之内 |
| embedding、gather、scatter | 生成 | `tilefish.gather_rows`、`tilefish.scatter_rows` | 原样拷贝的比特 |
| reshape、transpose、split、堆叠中某一层的权重 | 视图：不拷贝任何东西 | `.reshape`、`.permute`、`.split`、`.select`、`x[i]` | 无 |

优先选择能保住原模型字节的实现：这样在第 4 步中，凡是能做逐位比较的地方，做的都是逐位比较。每一行的细节见 [`operators.md`](operators.md)、[`lowering.md`](lowering.md) 和 [`fusion.md`](fusion.md)。

### 3. 按原始顺序写 graph，并绑定权重

- **每个前向步骤一个 graph**（或者每个阶段一个：prefill 和 decode 步骤是同一个 plan set（plan 集）中的两个 graph，[`plans.md`](plans.md)）。
- **原模型的算子，按原模型的顺序、用它的 dtype、在它的舍入点上。** torch 模型中作用于 16 位张量的每个算子都会舍入它的结果；写出那个算子，graph 也会在那里舍入。在 f32 中计算一串运算、只舍入一次会更精确，但那不是原模型的字节（见陷阱）。
- **布局操作用视图**：稠密值的 `reshape`、`permute`、`split`、`select` 都不拷贝任何东西。读取视图的 extern（外部 kernel）把参数声明为 `Strided[...]`，并把它的步长声明为 `StrideOf` 标量。
- **权重。** `@tilefish.graph(inputs=("idx",))` 说明哪些参数每次调用都会变；其余的是权重，每个 host（宿主）只绑定一次（`tilefish.runtime.bind_weights`；Rust 中是 `PlanRun::bind_weights`）。把每层的权重堆叠成一个张量（`attn_w: Tensor[L, D, 3 * D]`），再取 `attn_w[i]`，它是一个视图：这样签名就不会随深度增长。给输出命名（`outputs=("logits",)`）。
- **在你的笔记本电脑上生成 plan**：`tilefish.plan(graph).describe()` 不需要 GPU，会列出每个 bucket 的每一次启动、每个缓冲区和每个偏移。

### 4. 逐层对照原模型验证

在第 1 步的参考上做三种比较：

1. **每个算子单独运行，用原模型的输入。** 给移植中的每个算子喂入原模型中该算子的输入，并与原模型的输出比较。`tilefish.run(op, ...)` 运行一个算子；graph 函数体形式的函数（比如一个 layer norm）作为它自己的一个小 graph 运行。这能看出哪些算子给出原模型的字节、哪些在容差之内，而不受前面算子的任何漂移影响。
2. **plan 中的每一层。** `tilefish.run(graph, ..., taps={"t12": tensor})` 在写某个缓冲区的步骤之后，把 plan 的这些缓冲区拷贝进你的张量：这就是你将要交付的那个 plan 的中间值，plan 本身不变。`plan.steps(T=...)` 说明每个步骤读写哪些缓冲区。把每个中间值与原模型中该算子的输出比较：这就是一次完整前向的漂移。
3. **输出**，用产品关心的度量（这里是：logits，以及贪心选出的下一个 token 一致的频率）。

**逐字节一致，还是容差。** 在移植以同样顺序执行同样算术的地方，可以期待原模型的字节：`heuristic="torch"` 或导入的 pin 下的 GEMM，按 torch 的数学函数逐个算子写的逐元素代码，gather，以及原模型自己的 kernel 的 extern。在加法顺序不同（layer norm、softmax、你自己的 attention kernel）或使用了另一个 `exp` 的地方，预期是一个容差。**用原模型对比它自己来设定容差**：在它自己的两种配置下各运行一次（torch 的 eager attention 对比它的 SDPA，用两种编译器构建的引擎），取那个距离；在这个距离之内的移植，与原模型的接近程度就和原模型与它自己的接近程度一样。

**二分定位不一致。** tap（观测点）给出漂移突然变大的第一个算子。用原模型的输入单独运行那个算子：如果它单独运行时就不同，那么这个算子不是原模型的那个（一个舍入点、一种加法顺序、一个舍入到 bf16 的常量、只在一边被收缩的 `a * b + c`、`math="fast"`）；如果它单独运行时一致，那么是它的输入更早就漂移了，就往上移一个算子。在融合区域内部，`tilefish.fusion(grouping="none")` 让每个算子成为一个独立的 kernel，`tilefish.barrier(x)` 给一个值一个缓冲区（融合从不改变任何字节，所以两者显示的值都一样）。`tilefish.runtime.run_step(graph, i, buffers, mode="replay", plan=..., pin=...)` 在你的张量上、以生产环境的 pin replay（回放）导出 plan 的一个步骤。

### 5. 部署

- **导出**：每个目标 GPU 导出一次，`p = tilefish.runtime.export(graph, "build/")`（一组 graph 导出为一个 plan set），并在 host 中 pin 住 `p.digest`（写在它的代码或配置里）：如果目录中的文件不是这个 digest（摘要）所覆盖的那些，host 就会拒绝它。交付这个目录，或者提交一份 **lock（锁定表）**，在 CI 或镜像构建中不用 GPU 导出（[`locked-export.md`](locked-export.md)）。
- **集成 host**：Python 用 `bind_weights(...).run(x)`，CUDA graph（CUDA 图）用 `capture(...)`；Rust 用 `LaunchPlan::load`、`instantiate_all`、`bind_weights`、`launch`、`capture`（[`rust.md`](rust.md)）；C++ 是同样的调用（[`cpp.md`](cpp.md)）。
- **放在开关后面上线，并做影子运行**：
  1. 在旧路径旁边加上 tilefish 路径，放在一个默认关闭的开关后面；模型有多个阶段时（一个 encoder 和一个 decoder），每个阶段一个开关，以便每个阶段单独上线。
  2. 在 **双跑模式（dual mode）** 下，仍由旧路径作答。tilefish 路径在旁边运行同一个输入；两个输出被比较（字节，或第 4 步的容差）并计数，不一致时连同输入一起记录日志，以便离线复现。tilefish 路径的失败绝不会让请求失败。
  3. 在每个目标 GPU 上、用真实流量运行双跑模式，直到计数器都干净。然后把 tilefish 设为默认，旧路径作为回退，最后才删除旧路径。

### 6. 到这时才考虑性能

先测量，再做任何改动；然后一次只改一样东西，再重新验证（第 4 步）。

- **时间花在哪里**：`tilefish.profile_plan(graph, "build/", pin=..., bucket={...}, out="timing.json")` 为 plan 的每个步骤计时，`tilefish-explain build/ --graph G --advise --timing timing.json` 按时间给步骤排序，并列出哪些可以合成一个 kernel、为什么今天还不是一个，以及该怎么做（[`../advise.md`](../advise.md)）。
- **融合** 默认开启（`tilefish.fusion()`，版本 2）：调用之间的算术变成生成的 kernel，一个 layer norm 和它前面的加法合成一个 kernel，且是精确（exact）的。cuBLASLt GEMM 的 bias、ReLU 或残差可以在库中运行（`epilogues="library"`），extern 可以在它自己的 kernel 中接收它的 epilogue（尾部；`tilefish.hook`）：[`fusion.md`](fusion.md)。
- **手写 kernel**：给占主导的算子写手写 kernel，作为 extern 接入；probe（探针）为一个 kernel 内部的各个阶段计时（[`../instrument.md`](../instrument.md)）。
- **内存和启动**：`export(..., reuse=True)` 让中间值共享字节；`capture` 把 plan 放进 CUDA graph。

每一次数值语义的改变都是一项声明（`tilefish.fusion` 的一种模式、一张导入的表、一个 kernel），所以它在 digest 之中；没有声明，字节就不会改变。

## 常见陷阱

**bucket 要求精确匹配，而填充可能改变归约。** plan 恰好按一个 bucket 运行；其他尺寸会被拒绝，而不是被填充。一个 100 个 token 的请求，只有在你把它填充之后才能在 256 的 bucket 中运行，而且只有在没有任何算子把填充的行混进真实的行时，填充才是无害的。逐行的算子（GEMM、对特征做的 norm、逐元素代码）和因果 attention（query 从不读取更靠后的 key）对右侧填充是安全的：GPT-2 示例检查了真实位置的 logits 不依赖于用什么来填充。对 token 求均值、非因果 attention、在被填充的轴上做的 softmax 或 batch 统计量则不安全：用真实的数量对它们做掩码，这个数量是一个设备标量（`n: DevScalar[i32]`，`tilefish.iota(x, axis) < tilefish.load(n)`；[`operators.md`](operators.md)、[`lowering.md`](lowering.md)）。被填充的行的结果是垃圾值，不要读它们。bucket 还决定了 GEMM 的算法：一个 256 行的 GEMM 算出的那些行，并不总是 torch 对 100 行算出的字节。

**并非每个算子都接受视图。** reshape、permute、split 或 select 是一个视图。生成的代码就地读取视图；声明的算子只在它的参数注明时才接受视图（extern 上的 `Strided[...]`）；库 GEMM 接受连续张量（堆叠中某一层的权重就是连续张量）。在其他任何地方传入带步长的视图，都会在调用处被拒绝，并说明该怎么做：

```text
p: argument 'a' is a strided view (View[T, 64, bf16]); this parameter takes a contiguous tensor: pass the unsplit tensor, compute from the view
(x + 0 is a contiguous copy), or have an extern declare the parameter Strided[...] (a chunk that does not start on a 16-byte boundary is a view too)
```

`tilefish.contiguous(view)` 把它物化（一次拷贝，plan 中的一个步骤）；把参数声明为 `Strided` 的 extern 就地读取它，就像 GPT-2 的 attention 读取 q、k 和 v 那样。

**舍入点和类型转换。** torch 中作用于 bf16 或 f16 张量的每个算子都会舍入它的结果，所以五个算子舍入五次；tilefish 在 IR 指明的地方舍入，每个算子舍入到它自己的 dtype。按原模型的 dtype 一对一地写出它的算子，字节就会随之一致。有三个细节决定这些字节：

- Python 标量：对 bf16 的 `x`，torch 在 f32 中计算 `0.044715 * x` 并只舍入一次；tilefish 默认先把标量舍入到 bf16，`tilefish.fusion(intermediates="opmath")` 则按 torch 的方式做；
- f32 数学函数：torch 的 kernel 构建时不开启 fast math；`math="ieee"`（按 graph、kernel 或算子设置）给出 CUDA 的 `expf`、`tanhf`、`rsqrtf` 和 IEEE 除法；
- 收缩（contraction）：graph 函数体不收缩任何东西（`a * b + c` 舍入两次），除非 `tilefish.fma` 或 `fp_contract="mul-add"` 这样指定，而原模型的融合 kernel（比如一个 layer norm）可能会收缩。

整数次幂是一个经典问题：CUDA 上的 `torch.pow(x, 3.0)` 在张量的类型中计算 `x * x * x`，在 bf16 中会舍入两次。

**Autocast。** 在 `torch.autocast` 下，每个算子以 autocast 的列表分配给它的 dtype 运行（矩阵乘和卷积用 16 位；layer norm、softmax、求和以及许多逐点运算用 f32；输入类型混合的算子用最宽的类型），而模型的代码中没有任何地方说明是哪一种。要么记录 autocast 做了什么（在它之下运行一次模型，用 forward hook 打印每个 module 输出的 dtype），并把这些类型转换写进 graph；要么用一种 dtype 移植模型（`model.to(torch.bfloat16)`）并与之比较，就像 GPT-2 示例那样。

**依赖数据的控制流不能放进 plan。** plan 是每个 bucket 一份静态的启动列表。`if x.max() > t:`、一直循环到某个 token 是 EOS、`nonzero`、每个 expert 的 token 数可变的路由、提前退出：这些都不是步骤。把这些决策留在 host 中，放在 plan 的两次运行之间（decode 循环、采样）；把可变的数量变成一个分桶的尺寸，或者一个设备标量加一个掩码；或者每个分支一个 graph，放在同一个 plan set 中。

**Decode 和 KV cache。** decode 步骤原地更新状态，并读取一个每步都会移动的位置。由调用方持有的 cache 是一个 `InOut[...]` 参数，由一个把新行存进它的 extern 或 kernel 写入；只有 plan 使用的状态可以是一个 carried buffer（携带缓冲区；`@tilefish.graph(carried=("h",))`），由 arena（内存池）在一个 plan set 的各个 plan 之间保留；位置和有效长度是设备标量（`DevScalar[i32]`），所以一个 plan，以及一个 CUDA graph，就能服务每一步。prefill 和 decode 是同一个 plan set 中、位于同一个 shared arena（共享内存池）上的两个 graph（[`plans.md`](plans.md)：plan set、shared arena、carried buffer；[`operators.md`](operators.md)：设备标量）。GPT-2 示例只移植了 prefill（一整个 prompt）。

## 从 torch 模型出发：GPT-2 完整示例

参考是 Hugging Face transformers 的 `GPT2LMHeadModel`（`openai-community/gpt2`，124M 参数），处于 eval 模式，分别用 bf16（`model.to(torch.bfloat16)`）和 f32。移植是手写的，逐个 module 对应（nanoGPT 的模型是早先一次实验的灵感来源；这里没有从中拷贝任何东西）：

| 文件 | 它是什么 |
|---|---|
| [`model.py`](https://github.com/Kilerd/tilefish/blob/main/python/examples/gpt2/model.py) | 移植本身：`build(Config(), tilefish.bf16)` 返回 graph 及其算子；不用 torch，也不用 Triton |
| [`attention.py`](https://github.com/Kilerd/tilefish/blob/main/python/examples/gpt2/attention.py) | 用 Triton 写的因果 flash-attention kernel（唯一一个没有采用 torch 的 kernel 的算子） |
| [`verify.py`](https://github.com/Kilerd/tilefish/blob/main/python/examples/gpt2/verify.py) | 第 4 步：每个算子单独比较、通过 tap 比较每一层、logits、填充 |
| [`export.py`](https://github.com/Kilerd/tilefish/blob/main/python/examples/gpt2/export.py) | 第 5 步：导出、Python 的 replay、Rust host 读取的文件、一次计时 |
| [`runner/`](https://github.com/Kilerd/tilefish/tree/main/python/examples/gpt2/runner) | Rust host：plan、只绑定一次的权重、每个用例与 Python 的 replay 对照 |

`python/tests/test_example_gpt2.py` 不用 GPU 就为完整模型生成 plan，并在有 GPU 时，用一个小的随机 `GPT2LMHeadModel` 在 bf16 和 f32 下对照检查移植。

### 算子对应表

| transformers（module，torch 算子） | 移植 | 字节（bf16 和 f32） |
|---|---|---|
| `wte(input_ids) + wpe(arange(T))` | 两次 `tilefish.gather_rows` 和一次加法，在 graph 函数体中 | torch 的字节 |
| `ln_1`、`ln_2`、`ln_f`：`nn.LayerNorm` | `layer_norm`：两个有序均值（`tilefish.tree(256)`）、`rsqrt`、仿射收尾；与它之前的残差加融合 | 容差（另一种加法顺序） |
| `c_attn`、`c_proj`、`c_fc`、`mlp.c_proj`：`Conv1D`，即 `W` 以 `[in, out]` 存储的 `torch.addmm(b, x, W)` | `cublaslt.gemm_bias`、`layout="NN"`、`heuristic="torch"` | torch 的字节 |
| `.split(D, dim=2)`、`.view(...).transpose(1, 2)` | `qkv.reshape(T, 3, H, HD).select(1, j).permute(1, 0, 2)`：三个视图 | 不拷贝 |
| `scaled_dot_product_attention(is_causal=True)` | 读取这三个视图的 Triton flash-attention extern | 容差（另一个 kernel） |
| `NewGELUActivation`：八个 torch 算子 | `gelu_new`：同样的八个算子，在 `intermediates="opmath"` 和 `math="ieee"` 下 | torch 的字节 |
| 残差加 | graph 函数体中的 `x + a` | torch 的字节 |
| `lm_head`（与 `wte` 共享权重，没有 bias）：`x @ wte.T` | `cublaslt.gemm`、`heuristic="torch"` | torch 的字节 |

一层的 graph（每层的权重是堆叠张量的视图）：

```python
def block(x, i, w):
    """``GPT2Block`` ``i``: ``x + attn(ln_1(x))``, then ``x + mlp(ln_2(x))``."""
    q, k, v = heads(c_attn(layer_norm(x, w["ln_1_w"][i], w["ln_1_b"][i]), w["attn_w"][i], w["attn_b"][i]))
    x = x + attn_proj(attention(q, k, v), w["attn_proj_w"][i], w["attn_proj_b"][i])
    h = c_fc(layer_norm(x, w["ln_2_w"][i], w["ln_2_b"][i]), w["fc_w"][i], w["fc_b"][i])
    return x + mlp_proj(gelu_new(h), w["mlp_proj_w"][i], w["mlp_proj_b"][i])
```

以及 GELU，按 transformers 的写法写出：`0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))`。

```python
def gelu_new(x):
    x3 = x * x * x
    inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x3)
    th = tilefish.tanh(inner.to(f32)).to(dt)
    return 0.5 * x * (1.0 + th)
```

整个模型不用 GPU 就能生成 plan：每个 bucket 98 个步骤，其中 49 个已 pin 的 cuBLASLt GEMM（每层四个，加上 `lm_head`），12 次 attention 启动，以及 37 个融合区域（embedding 连同第一个 layer norm，然后是每层的 GELU 和两次残差加，每个都连同它之后的 layer norm）。

### 验证

在 `python/examples` 目录下运行（需要 `tilefish[gpu]` 和 `transformers`；权重从 Hugging Face 下载）：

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

如何阅读：

- **检查 1**：在 torch 的输入上，embedding、五个 GEMM、GELU 和残差加都是 torch 的字节。layer norm 不是 torch 的加法顺序，有少数元素不同（"100.00% equal" 是把一个略小于 1 的比例四舍五入后的结果）；attention kernel 不是 torch 的，有 5% 到 8% 的元素不同，最多相差它最大值的 3.5e-3，约为一个 bf16 步长。
- **检查 2**：在 bf16 中，这些差异随层数增大（一个 bf16 步长是数值的 2**-8），任意两种实现之间都会这样。
- **检查 3** 给出了参照：torch 自己的 eager attention 与 torch 的 SDPA 之间的距离，和移植与 SDPA 之间的距离一样（67% 对 67% 的 logits 相等），而且它在贪心 token 上与 SDPA 一致的次数更少（256 个位置中 244 对 253）；在移植与 torch 不一致的地方，最好的两个 token 彼此相差在一个 bf16 步长之内。
- **检查 4**：右侧填充到 bucket 不改变真实位置的 logits，所以一个 219 个 token 的 prompt 可以在 256 的 bucket 中运行。

在 f32 中（`--dtype f32`，两边都关闭 TF32），同样的那些算子是 torch 的字节，layer norm 和 attention 在最后几位上不同（相对误差 1e-7 到 1e-6），logits 在相对 1e-5 之内一致：

| prompt | dtype | logits：tilefish 对比 torch（SDPA） | torch eager 对比 torch（SDPA） |
|---|---|---|---|
| T = 64 | bf16 | rel 8.1e-3，argmax 64 个中 64 个 | rel 1.1e-2，argmax 64 个中 62 个 |
| T = 256 | bf16 | rel 4.9e-2，argmax 256 个中 253 个 | rel 3.0e-2，argmax 256 个中 244 个 |
| T = 1024 | bf16 | rel 2.2e-1，argmax 1024 个中 1016 个 | rel 2.4e-1，argmax 1024 个中 1010 个 |
| T = 64 | f32 | rel 1.1e-6，argmax 64 个中 64 个 | rel 9.5e-7，argmax 64 个中 64 个 |
| T = 256 | f32 | rel 1.2e-5，argmax 256 个中 256 个 | rel 6.9e-6，argmax 256 个中 256 个 |
| T = 1024 | f32 | rel 1.5e-5，argmax 1024 个中 1024 个 | rel 1.4e-5，argmax 1024 个中 1024 个 |

（"rel" 是最大差值除以最大的 logit。GPT-2 的激活中有少数几个非常大的通道，所以在 bf16 中，一次完整的 1024 token 前向的差值，在大小为几百的 logits 上能达到几十，torch 对比它自己时和移植对比 torch 时都是如此。）

### 导出、replay 与 Rust host

`gpt2.export` 把导出结果写到 `build/plan/`（以 `reuse=True` 导出，所以中间结果共享字节），把它的 digest 写到 `build/plan.pin`，把 Rust host 要读的东西写到 `build/weights/`、`build/cases/` 和 `build/cases.json`：

```sh
python -m gpt2.export build/ --dtype bf16 --bench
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

导出耗时 13 s（融合区域在每个 bucket 上都会在设备上与它们的算子对照检查），它的 plan 在三个 bucket 上共需要一个 26 MiB 的 arena。Python 对这些文件的 replay 等于 `jit`，Rust host 的 logits 与 Python 的 replay 逐字节一致，无论是直接启动还是从 CUDA graph 运行。在 f32 中同样成立；一次前向耗时 2.9、7.7 和 31.0 ms（torch eager：3.1、7.8 和 28.5 ms）。

### 性能，到这时才考虑

上面的计时针对的是验证过的那个移植：B300 MIG 切片（sm_103），batch 1，每个位置的每个 logit（与 `GPT2LMHeadModel` 返回的一样），对比 torch eager（不是 `torch.compile`）。问一问 T = 1024 时时间花在哪里：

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

一个 GEMM，`lm_head`，占了前向的 65%：`1024 x 50257 x 768` 的速度约为 21 TFLOP/s。`N = 50257` 是奇数，而同样的乘积在 `N = 50304`（64 的倍数）时，在 torch 中（`torch.mm`，在同一个切片上测量）只需 0.24 ms，而不是 3.77 ms。所以要填充词表：`Config(pad_vocab=64)` 给 `wte` 补零行到 50304，并返回真实的 50257 列（一个拷贝步骤）。这是对模型的改动，所以在保留它之前要再验证一遍（第 4 步）：

```sh
python -m gpt2.verify --dtype bf16 --tokens 256 --pad-vocab 64
python -m gpt2.export build-pad/ --dtype bf16 --bench --pad-vocab 64
```

检查 1 和 3 中变化了的行，以及导出：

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

两次导出、两种 dtype 的每次前向毫秒数（四种情况下，Rust host 的 logits 都与 Python 的 replay 一致）：

| | bf16，T = 64 | T = 256 | T = 1024 | f32，T = 64 | T = 256 | T = 1024 |
|---|---|---|---|---|---|---|
| 验证过的移植 | 0.735 | 1.511 | 5.837 | 2.894 | 7.732 | 31.021 |
| `pad_vocab=64` | 0.851 | 1.166 | 3.028 | 3.422 | 8.224 | 31.779 |
| torch eager | 2.317 | 2.309 | 6.661 | 3.052 | 7.804 | 28.525 |

所以这个改动是一个两边都有代价的决定。在 bf16 中，`lm_head` 得到另一个 cuBLASLt 算法，不再是 torch 的字节（T = 256 时 99.99% 的元素相等，T = 1024 时 89%，差异都在一个 bf16 步长之内），而 logits 与 torch 的接近程度和以前一样（argmax 256 个中 253 个，T = 1024 时 1024 个中 1021 个）；它在 T = 256 时快 1.3 倍，在 T = 1024 时快 1.9 倍，在 T = 64 时更慢，而且填充后的 logits 需要 111 MiB 而不是 26 MiB 的 arena。在 f32 中，`lm_head` 仍是 torch 的字节，而这个改动让每个 bucket 都变慢。对 256 个 token 及以上的 bf16 prompt 保留它；f32 不要用它。

接下来是 attention kernel（14%），它的速度取决于 kernel 本身；以及 `c_fc` 之后的 GELU，advisor（建议器）把它列为可以交给一个接受 epilogue 的 GEMM 的 epilogue（一个带 `tilefish.hook` 的 extern，[`fusion.md`](fusion.md)）。

### 这个示例没有做什么

它是一次 prefill：整个 prompt，batch 1，每个位置的 logits。生成文本需要一个带 KV cache 的 decode 步骤（见陷阱），以及 host 中的采样循环。batch 会增加一个维度，以及给其他长度的 prompt 用的填充掩码。

## 从手写的 CUDA、C++ 或 Rust 引擎出发

引擎已经选好了它的 kernel、它的库算法和它的缓冲区。三者都保留下来，让移植算出引擎的字节，再让 tilefish 接管类型、检查、launch plan（启动计划）和 host。

1. **清点一次前向步骤**：按顺序列出每一次启动及其 grid、block、共享内存和参数（一个步骤的 profiler trace 会列出它们），每个缓冲区及其大小、哪些被复用、哪些被原地更新，以及每个库调用及其 pin 的算法（cuBLASLt `cublasLtMatmulAlgo_t` 的属性、cuDNN 的 engine 配置）。
2. **原样接入 kernel。** CUDA C++：取引擎的 cubin，或用引擎的编译参数构建它的 PTX，然后声明 `@tilefish.extern(cubin={"sm_103": "k.cubin"}, symbol=..., block=..., grid=...)`（或 `ptx=`），按顺序列出它的 C 参数：指针、`Dim` 标量、`const[i32]` 固定参数、用于它从设备内存读取的计数器的 `DevScalar`、用于它不使用的指针的 `Null`（[`operators.md`](operators.md)，预构建的二进制文件）。Triton 或 CuTe DSL kernel：`triton=`、`cute=`。cubin 就是同一份机器码，所以字节相同。
3. **导入库的 pin**：cuBLASLt 算法作为一个 `AlgoTable`（九个配置属性，或 pin 的 64 字节的十六进制），cuDNN 作为一个 `CudnnTable`。不是这张表所针对的设备会被拒绝，绝不会交给启发式。
4. **把 graph 写成引擎的启动列表。** 引擎原地更新的缓冲区是一个 `InOut`（或一个与其输入 `MayAlias` 的 `Out`）；阶段之间的状态是一个 carried buffer；kernel 从设备内存读取的标量是设备标量。引擎在它的 kernel 之间计算的东西可以保留为 extern，也可以变成生成的代码（用 `order=`、`tilefish.fma` 和 `math="ieee"` 复现引擎的加法顺序，或者接受一个容差）。
5. **对照引擎的 dump 验证**：引擎中的一个调试开关，对一个固定的输入，在每次启动后写出每个缓冲区；把它们加载成 torch 张量，与 plan 的 tap 比较（第 4 步）。凡是二进制文件就是引擎的那个的算子，都应当完全一致；`run_step` 在引擎的缓冲区上、以生产环境的 pin replay 导出 plan 的一个步骤。
6. **用一个 host（Rust 或 C++）替换引擎的启动代码**，配合第 5 步的影子运行，并保留旧路径，直到计数器都干净。

## 接下来读什么

- [`tutorial.md`](tutorial.md)：在一个小 block 上展示本页的每一个部件，从安装一直到 Rust 和 C++。
- [`operators.md`](operators.md)、[`lowering.md`](lowering.md)、[`fusion.md`](fusion.md)、[`rewrites.md`](rewrites.md)：每个算子可以是什么，以及它的数值语义。
- [`plans.md`](plans.md)：tap、plan set、shared arena、carried buffer、单独运行一个步骤。
- [`build.md`](build.md) 和 [`locked-export.md`](locked-export.md)：pin、可复现的导出、不用 GPU 的导出。
- [`../advise.md`](../advise.md) 和 [`../instrument.md`](../instrument.md)：时间花在哪里。
