# 术语表

[English](../../en/guide/glossary.md) | **简体中文**

[`tutorial.md`](tutorial.md) 和 [`migrate.md`](migrate.md) 里用到的术语，每条几行，并注明去哪里看详细说明。按英文字母顺序排列。

## arena

arena：[plan](#plan)（计划）一次性分配、之后一直保留的一块设备内存。graph（计算图）的每个中间值都放在其中固定的字节偏移上，对每个 [bucket](#bucket)（分桶）都一样，cuBLASLt 的 [workspace](#workspace)（工作区）也放在这里。偏移固定，plan 才能被捕获进 CUDA graph。它不是分配器：一次运行中不分配也不释放任何内存。设置 `reuse=True` 时（`tilefish.plan(..., reuse=True)`、`tilefish.runtime.export(..., reuse=True)`），生命周期不重叠的中间值共享字节，arena 因此更小，算出的值不变。见 [`plans.md`](plans.md)。

## bucket

bucket（分桶）：运行时尺寸允许取的一个值。`Dim("T", buckets=[16, 64, 256])` 表示运行时 `T` 只能是 16、64 或 256。plan 为每个 bucket 各有一份启动列表，库 GEMM（通用矩阵乘）为每个 bucket pin（固定）一个算法。其他尺寸的运行会被拒绝，不会自动填充；在填充无害的地方，自己填充输入（见 [`migrate.md`](migrate.md) 的常见陷阱）。

## canary

canary（哨兵值）：一个小而固定的计算。导出时用一个已 pin 的库调用，比如 cuBLASLt 的 epilogue（尾部）或 cuDNN 卷积，在由固定随机种子生成的输入上运行它，并记录结果的 digest（摘要）。宿主程序（host）加载这个调用时会再运行一次，结果不同就拒绝：同一个库版本的两个构建可能算得不一样，而版本号看不出这一点。见 [`operators.md`](operators.md)。

## carried buffer

carried buffer（携带缓冲区）：由 [arena](#arena) 而不是调用方在两次运行之间保存的张量参数，写作 `@tilefish.graph(carried=("h",))`。一个 plan 写 `h`，同一个 arena 上之后运行的另一个 plan 读它，中间不经过调用方的任何张量，用于一个阶段把状态交给下一个阶段。见 [`plans.md`](plans.md)。

## device scalar

device scalar（设备标量）：`n: DevScalar[i32]`，放在设备内存里的一个数，而不是 kernel（核函数）的参数，所以它可以在两次运行之间改变，CUDA graph 的两次回放之间也可以，不需要新的二进制文件，也不需要重新捕获。例如一个位置、有效行数。函数体用 `tilefish.load(n)` 读它。见 [`operators.md`](operators.md)。

## digest

digest（摘要）：标识一个产物的 sha256。manifest（清单）的 digest 覆盖每个二进制文件和每个已 pin 的库调用；plan 的 digest 覆盖 plan 和它的 manifest，因此也覆盖每个二进制文件和每个 pin。`tilefish.plan(graph)` 不导出也有 digest，只覆盖 plan 本身；plan 导出后 digest 会变，因为那时 plan 写明了它的 manifest 和架构。见 [`build.md`](build.md)。

## epilogue and hook

epilogue（尾部）与 hook（钩子）：epilogue 是 GEMM 的结果写回内存之前、在同一个 kernel 里对它做的算术，例如加 bias、激活、残差加。已 pin 的 cuBLASLt GEMM 可以做 bias、ReLU 和残差加（`tilefish.fusion(epilogues="library")`）；extern（外部 kernel）可以提供一个 hook，即它的 kernel 中调用 graph 算术的位置（`tilefish.hook`）。见 [`fusion.md`](fusion.md)。

## external buffer

external buffer（外部缓冲区）：plan 中由调用方在每次运行时提供的缓冲区：输入、权重、返回值。`describe()` 对它们打印 `external`；其余的缓冲区都在 [arena](#arena) 里。

## fused region

fused region（融合区域）：graph 函数体里被 tilefish 合成一个生成 kernel 的那段算术，对应一个名为 `fused_<hash>` 的步骤，hash 由它的内容算出。融合从不改变任何字节：一个区域写出的字节，与它的算子逐个执行时写出的完全相同，导出时会在设备上检查这一点。区域从不跨过对算子的调用，最多包含 64 个算子。见 [`fusion.md`](fusion.md)。

## fusion report

fusion report（融合报告）：`<graph>.fusion.json`，由导出写在 plan 旁边；不用 GPU 时可以用 `tilefish.fusion_report(graph)` 得到。对每个 [fused region](#fused-region)，它列出区域吸收了哪些算子、读写什么、在哪里舍入，以及在设备上检查的结果。宿主程序不读它。见 [`fusion.md`](fusion.md)。

## heuristic posture

heuristic posture（启发式的询问方式）：向一个库询问算法的方式。`heuristic="torch"` 完全按 torch 的 `addmm` 的方式向 cuBLASLt 询问：只要一个结果，用 torch 的 workspace 上限。所以 pin 住的算法就是 torch 用的那个，字节也与 torch 相同。默认方式 `"tilefish"` 用 tilefish 自己更严格的规则询问。见 [`operators.md`](operators.md)。

## jit and replay

jit（即时构建）与 replay（回放）：`tilefish.run` 的执行方式。`jit` 从当前源码在内存中构建每个二进制文件并运行，用于反复修改调试。`replay` 加载一次导出的文件，对照 [pin](#pin) 检查后运行，这就是每个宿主程序运行的机器码。两者运行的是同一份机器码。第三种模式 `reference` 用 torch 逐个运行每个算子，作为对照基准。见 [`build.md`](build.md)。

## lock

lock（锁定表）：由 `write_lock` 写出的一个文件，记录导出时只有在 GPU 上才能得到的信息（已 pin 的算法、canary、融合区域的检查结果），以及这次导出写出的每个文件的 sha256。有了它，`export(..., lock=...)` 就能在没有 GPU 的机器上写出同样的文件，某个文件不同时则失败。见 [`locked-export.md`](locked-export.md)。

## manifest

manifest（清单）：`manifest.json`。对一次导出的每个二进制文件，它写明怎么启动它（符号、按顺序排列的参数、grid、block、共享内存）和它要求什么（dtype、形状、对齐），并列出每个已 pin 的库调用。cubin 就放在它旁边。见 [`../manifest-schema-3.md`](../manifest-schema-3.md)。

## MayAlias and Null

`MayAlias` 与 `Null`：extern 参数的两种标注。`Out[..., MayAlias("r")]`：kernel 可以把输出写在输入 `r` 之上，因为它对每个元素都是先读后写，所以 plan 可以复用那个缓冲区。`Null[dtype]`：在这个声明中 kernel 不用的指针，宿主程序传入空指针。见 [`plans.md`](plans.md)、[`operators.md`](operators.md)。

## opmath and contraction

opmath 与 contraction（合并成 FMA）：graph 函数体算术的两个设置（`tilefish.fusion(...)`）。`intermediates="opmath"` 像 torch 那样，在 f32 中把 Python 标量作用到 bf16 或 f16 张量上；默认则先把标量舍入到张量的类型。contraction 指把 `a * b + c` 合并成一条 FMA，只舍入一次；graph 函数体从不这样合并，除非 `fp_contract="mul-add"` 或 `tilefish.fma` 明确要求。见 [`fusion.md`](fusion.md)。

## operator

operator（算子）：graph 调用的东西。有四种：

- `@tilefish.kernel`：一段数组代码，tilefish 把它下沉（lowering）成一个独立的 Triton kernel。它是一次调用，融合不会跨过它；
- `@tilefish.extern`：你已有的 kernel（Triton、Gluon、CuTe DSL、PTX、cubin），用一个带类型的 [stub](#stub) 声明；
- `@tilefish.library`：已 pin 的 cuBLASLt GEMM 或 cuDNN 卷积；
- graph 函数体中的算子：直接写在 `@tilefish.graph` 函数体里的算术（`x + y`、`.to(f32)`、`tilefish.mean`），由融合变成生成的 kernel。

## ordered sum

ordered sum（有序求和）：加法顺序固定的求和或均值。`tilefish.mean(x, -1, order=tilefish.tree(256))` 按 256 个线程加一棵逐级减半的树的方式相加。顺序固定，字节就与 kernel 怎么切分无关，正因为如此，融合才能把这个归约和它周围的算子放进同一个 kernel；不带 `order=` 的求和单独成为一个 kernel。见 [`lowering.md`](lowering.md)。

## Out and InOut

`Out` 与 `InOut`：两种参数。`Out[Tensor[...]]`：kernel 写出的张量，调用会返回它，在 graph 中它成为一个缓冲区。`InOut[Tensor[...]]`：调用方传入、由 kernel 或 graph 原地更新的张量（`x[...] = ...`），比如 KV cache。见 [`operators.md`](operators.md)。

## pin

pin（固定）：你保存在可信的地方、交给宿主程序的一个 digest：`replay(..., pin=p.digest)`、`LaunchPlan::load(dir, Pin::Digest(...))`。目录中的文件如果不是这个 digest 覆盖的那些，宿主程序就拒绝它。pin 一个 cuBLASLt 或 cuDNN 的算法是同一个意思：只选一次并记录下来，之后照着回放，不再重新询问。见 [`build.md`](build.md)。

## plan

plan（计划）：`plan.json`，提前定好的、一次 graph 运行要做的全部事情：对每个 [bucket](#bucket)，按顺序列出各个 [step](#step)，以及它们用到的缓冲区和这些缓冲区在 [arena](#arena) 中的偏移。`tilefish.plan(graph)` 不用 GPU 就能生成它；导出时会写出它。见 [`plans.md`](plans.md)。

## plan set and shared arena

plan set（plan 集）与 shared arena（共享 arena）：plan set 是一起导出的多个 graph（`export([g1, g2], dir)`）：一个 manifest，每个 graph 一个 plan，所有 plan 共用一个 digest。shared arena（`tilefish.runtime.share_arena`）是由轮流运行的几个 plan 共用的一个 arena，例如 prefill 和 decode 步骤。见 [`plans.md`](plans.md)。

## precondition

precondition（前置条件）：宿主程序在一次启动之前做的检查，由类型推出：`static_size`（某个轴是声明的大小）、`pointer_alignment`（地址是 16 字节的倍数）、`divisible`（运行时尺寸是二进制文件编译时所依据的那个数的倍数）、`max_elements`（用 32 位偏移寻址的张量少于 2**31 个元素），等等。任何一项检查失败，什么都不会启动。见 [`../manifest-schema-3.md`](../manifest-schema-3.md)。

## rounding point

rounding point（舍入点）：把值舍入到更窄类型的地方，比如对 f32 值做 `.to(bf16)`。tilefish 从不增加或去掉舍入点：每个算子都舍入到 IR 给它的类型，所以字节取决于你把类型转换放在哪里。见 [`rewrites.md`](rewrites.md)。

## selections

selections（实现选择记录）：为每个算子选定实现的依据：声明本身（`by_arch=`、`algos=` 等）、tilefish 的一条规则（例如 `rule:row.warps`，即生成的行 kernel 分到多少个 warp），或者库在某种[询问方式](#heuristic-posture)下的启发式。导出把它们写进 `selection.json`，宿主程序不读这个文件；[lock](#lock) 也会保存它们。见 [`locked-export.md`](locked-export.md)。

## split-K

split-K（K 维切分）：cuBLASLt 计算 GEMM 的一种方式：把 `K` 维切成几段并行计算，最后把部分和加起来。用 bf16 相加会多次舍入；torch 默认允许这样做，`allow_bf16_reduction=True` 也允许，要得到 torch 的字节就需要它。见 [`operators.md`](operators.md)。

## step

step（步骤）：plan 中的一项：一次 kernel 或 extern 的启动、一次已 pin 的库调用、一次拷贝或一次 memset。`plan.steps(T=64)` 列出它们，以及每个参数绑定到哪个缓冲区。

## stub

stub（存根）：`@tilefish.extern` 或 `@tilefish.library` 下面的那个 Python 函数：函数体是 `...`，签名就是算子的类型化接口。对 extern，它按顺序列出 kernel 的参数：张量（指针）、尺寸（`n: T`）、步长（`StrideOf`）和编译期常量（`BLOCK: const = 1024`）。见 [`operators.md`](operators.md)。

## tap

tap（观测点）：运行过程中，在写某个缓冲区的步骤刚结束时，把 plan 的这个缓冲区拷贝进你的一个张量：`tilefish.run(graph, ..., taps={"t1": tensor})`。plan 不变，所以你看到的正是你要交付的那个 plan 的中间值。哪个缓冲区存的是哪个值，从 `plan.steps()` 读出（教程第 13 步）。见 [`plans.md`](plans.md)。

## view

view（视图）：另一个张量内存上的一个窗口，由 `reshape`、`permute`、`select`、`split` 或索引得到，不拷贝任何东西。graph 函数体中的代码就地读取视图。extern 只有在参数声明为 `Strided[Tensor[...]]` 时才接受视图，步长作为 `StrideOf` 标量传入；其他算子需要连续的张量，`tilefish.contiguous(view)` 可以生成一个。见 [`operators.md`](operators.md)。

## workspace

workspace（工作区）：cuBLASLt GEMM 可以使用的临时内存；plan 在 [arena](#arena) 中给它留了位置，所以一次运行不分配任何内存。
