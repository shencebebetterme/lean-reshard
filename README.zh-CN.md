# Lean Checkpoint Resharding · 分布式检查点重分片

核对分片间的张量复制，逐步比较 PyTorch 从检查点恢复训练和连续训练的结果。

[English](README.md) · [续训验证](docs/continuation.zh-CN.md) · [HF 分片恢复](docs/hugging-face.zh-CN.md) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory/blob/main/README.zh-CN.md)

> **AdamW 状态核对通过。恢复后只多调用一次 `torch.rand(1)`，首步更新的 17 个权重却全部偏离了连续训练。**

更换分片布局后恢复训练时，用[续训检查器](scripts/continuation.py)按名称核对优化器状态，
同时检查采样器、CPU 随机数生成器和 StepLR 调度器。报告会指出从哪一步开始，
记录中的权重与连续训练出现差异。

## 定位首次偏离的更新

在仓库根目录运行以下命令。用 Elan 安装 Lean 4.35.0，准备 Python 3.10 或更新版本。
离线复验已有 CPU 记录只需 Lean 和 Python 标准库。

```sh
lake build
python3 -S scripts/continuation.py examples/continuation/replay.json

# 反例，预期退出码 1
python3 -S scripts/continuation.py examples/continuation/rng-drift.json
```

| 恢复方式 | `optimizer_valid` | `first_weight_mismatch` | 退出码 |
|---|---|---|---:|
| [完整恢复](examples/continuation/replay.json) | `true` | `null` | 0 |
| [多取一个随机数](examples/continuation/rng-drift.json) | `true` | `1` | 1 |

第二份报告提示 `CPU RNG state mismatch`。先检查从 `torch.set_rng_state`
到首次调用 dropout 之间有没有额外取随机数。这次 [PyTorch 实测](scripts/continuation_capture.py)中，
两条分支首批都用样本 `[5,4,0]`，学习率也相同，15 个掩码位却有 10 个改变。
生成的 `ContinuationReplay.diverged` 定理证明第 1 步记录的两个权重向量不同，
具体有多少处差异取自实测。

<details>
<summary>AdamW 检查通过后，从哪里排查偏差？</summary>

下图只涵盖这组[实测故障](examples/continuation)。从续训结果首次偏离连续训练的那一步开始查。

```mermaid
flowchart TD
    S["首次权重差异"] -->|第 1 步| B{"样本序列相同吗？"}
    S -->|第 2 步| L["核对 StepLR 状态和两组学习率"]
    B -->|否| C["核对采样游标和顺序"]
    B -->|是| G["比较 dropout 前的 CPU 随机数状态"]
```

</details>

[Lean 执行模型](Reshard/Continuation.lean) · [复验命令与证明](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-resharding)

## Lean 证明了什么

[重分片规划器](Reshard/Distributed.lean)生成并检查矩形张量复制计划，例如这份来自
[PyTorch Distributed Checkpoint（DCP）](https://docs.pytorch.org/docs/2.10/distributed.checkpoint.html)
的[实测读取计划](examples/dcp.json)。对任意阶张量，只要完整布局检查通过，
Lean 就能证明每个全局坐标恰好有一次写入，并且每个进程得到的局部数据都与原张量一致。

| 问题 | 证明入口 |
|---|---|
| 复制范围是否恰好等于交集？ | [`intersection_writes_iff`、`intersection_coordinates`](Reshard/Geometry.lean) 证明读写局部坐标都在分片内，且映射回同一全局坐标。 |
| 每个位置是否恰好属于一个分片？ | [`layoutOK_iff`、`badCell_witness`](Reshard/Layout.lean) 证明端点网格检查等价于布局合法。分片必须非空且不越界。返回的错误坐标必定有缺口或重叠。 |
| 会不会多写、漏写或越界？ | [`Valid.exactly_once`、`Valid.no_writer_outside`、`Valid.read_safe`](Reshard/Plan.lean) 按出现次数计数，重复记录也会被检查。 |
| 每个进程能否独立重组数据？ | [`planRanks_checked`、`checkRanks_local_reassembles`](Reshard/Distributed.lean) 验证计划生成及各进程内任意允许顺序下的执行结果。 |
| 经由中间布局是否改变结果？ | [`via_intermediate`](Reshard/Execute.lean) 证明两次重分片和直接重分片在每个有效目标地址上的值相同。 |
| 稠密分片的线性下标是否可逆？ | [`number_spec`、`position_spec`](Reshard/RowMajor.lean) 证明行主序转换的两个方向。 |

布局检查在每个轴上取 0 以及范围内的分片起止端点。
将任意坐标沿每个轴向下取到最近的端点，包含它的分片列表保持不变。
因此，即使某个轴长达一万亿，只要分片很少，检查量仍然很小。
高维张量若各轴端点都很多，端点数量的乘积仍可能很大。

## 索引指错了分片，真实加载仍能成功吗？

可以。[CPU 实测](tests/hf_integration.py)把 Hub 索引里两个张量对应的文件名互换，
DCP 加载的所有位仍与原值相同。这个版本的
[PyTorch 读取器](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/checkpoint/hf_storage.py)
会扫描分片文件来定位张量。Lean 同时核对索引声明、磁盘文件头和各进程实际使用的文件。

```sh
lake build reshard
bin=.lake/build/bin/reshard
trace=examples/hf/restore.json
index=examples/hf/model.safetensors.index.json
"$bin" restore "$trace" "$index"
"$bin" emit-restore "$trace" "$index" norm.weight | lake env lean --stdin
"$bin" restore "$trace" examples/hf/swapped.index.json   # 预期返回 1
"$bin" requests examples/requests.json
```

[Hugging Face Hub 实际导出五个张量](scripts/hf_capture.py)，分别存入三个小型
safetensors 文件。三个 DCP 进程各自恢复一块按列切分的 BF16 张量、
一块按行切分的 F16 张量和一份完整的 F32 副本。75 个选中的元素含副本共对应
**85 个局部原始字**。[字节定理](Reshard/Dense.lean)将每个观测字节对应到源文件中的
合法位置。[离线测试](tests/test_restore.py)对 160 个不同的选中字节逐个做单独改动，
核对检查器指出的出错元素地址。

对于任意局部请求或副本，`requests` 检查每个被请求的缓冲区位置恰好写入一次。
[证明](Reshard/Requests.lean)还保证未请求的缓冲区保持原样。
要求目标分片完整覆盖全局张量且彼此不重叠时，请使用 `check`。

[加载指南、版本、适用范围和自定义采集方法](docs/hugging-face.zh-CN.md)。
**导出的恢复证书会包含整个选中分片**，包括同一文件内的其他权重。

## 恢复训练时，优化器状态跟对了参数吗？

同形权重都能正确载入，AdamW 的一阶、二阶矩仍可能被交换。
[按位置加载的实测记录](examples/optimizer/positional.json)中，`right` 接收了
`left` 的状态，下一步两个权重都偏离连续训练。
[按名称恢复的 DCP 记录](examples/optimizer/adam.json)在同样的逆序下保持一致。

```sh
lake build resume
bin=.lake/build/bin/resume
trace=examples/optimizer/adam.json
"$bin" check "$trace"
"$bin" check examples/optimizer/positional.json  # 预期退出码 1
"$bin" emit-lean "$trace" > .lake/adam.lean
python3 scripts/verify_optimizer.py "$trace" .lake/adam.lean
scripts/check_optimizer.sh
PYTHON=.venv/bin/python scripts/check_optimizer.sh --torch  # 见 requirements-torch.txt
```

**采集证据。** [CPU 测试](scripts/optimizer_capture.py)用 autograd 训练两组共四个参数，
其中一个参数晚一步开始。程序核对每个模型参数在优化器中恰好出现一次、参数组与状态字段齐全，
还逐项比较 DCP `get_optimizer_state_dict` 的导出记录与运行中的优化器。
锁定版本的两种加载路径均保留传入的 CPU 张量对象。采集器通过 Python 对象身份追踪
复制后的步数、一阶矩、二阶矩分别来自哪个参数，拒绝歧义、混合或无法追踪的来源。
[交换两份数值完全相同的状态](tests/optimizer_integration.py)时，即使下一步权重一致，
身份检查仍会拒绝它。

[三个同形参数的六种排列](examples/optimizer/differential.json)使用 DCP
`set_optimizer_state_dict` 时第四步均逐位一致。使用 `Optimizer.load_state_dict`
时只有原序一致，五个分歧案例都被拒绝。对 12 次恢复中的每一次，另两个 AdamW 实例
分别更新 CPU 上由 `tensor_split` 切出的分片，使用 autograd 全局梯度中对应的切片。
拼回的权重、双矩、配置和步数均与**恢复后的**完整优化器一致。故意偏移一个梯度切片后，
测试会发现差异。

**内核证明。** 对通过检查的类型化记录，[Lean 模型](Reshard/Optimizer.lean)中的
`by_name` 和 `local_cell` 分别按全限定名（FQN）及进程局部下标还原保存的状态。
`next_step` 从按名称查找的状态一致性推出下一步等价。`next_sharded` 证明按各分片
记录的偏移独立更新后再组装，结果与连续训练的完整参数表一致，包括双矩、步数和目标映射。
证明使用分片连续覆盖性质，更新含偏差校正和解耦权重衰减。假定输入、随机数状态、
模型缓冲区和训练模式一致，使用相同的标量算术和确定性全局梯度函数，每个参数都有稠密梯度。

**`adamw-f32-v1` 的验证范围（导出记录达到 L5）。** 两个逻辑进程在单进程内运行。
分布式优化器实际读写、PyTorch 内核舍入、存储别名、混合精度、AMSGrad、调度器状态及
随机数恢复不在证明范围内。采集程序、名称稳定性、导出完整性、来源归属及预期布局仍需信任。
如果两边同时漏掉同一个参数，剩余数据可能构成一个较小模型的有效记录。请保存可信的原始导出文件。

**同时复验原始输入和证书。** [验证器](scripts/verify_optimizer.py)独立解析 JSON，
将完整数值结构与重新生成的 Lean 字面量逐项比较，并核对注释中十六进制表示的原始输入字节。
即使只在 JSON 末尾增加一个换行，旧证书也会被拒绝。验证器只执行本地重新生成的源码，
对传入的证书文件仅做字节比较。省略证书路径时，会在内存中生成并复验。
内核验证类型化记录，字节比较、JSON 适配器和生成器在内核之外运行。
**证书包含全部原始输入**，包括权重与双矩。
[离线测试](tests/test_optimizer.py)覆盖 38 个变异、字段缺失、证书上限和同步篡改证明两侧的情形。

[命令行](Resume.lean)接受文件或 `-` 的严格 `adamw-f32-v1` JSON。
`saved` 存放完整行主序单元及预期目标映射。`loaded` 标明当前全限定名、优化器来源
`origin` 及按全局偏移排列的非空分片，每个进程至多一片。名称禁止使用 U+FFFD，
以免无效的代理字符转义产生歧义。每个单元依次保存权重、exp_avg、exp_avg_sq 的
binary32 无符号位模式。组号从零连续编号，五项配置均为非负有限值的 binary64 位模式，
两个 beta 均小于 1，步数为小于 2²⁴ 的自然数。退出码 0 表示通过，1 表示状态或证书不匹配，
2 表示输入、用法、预算或工具错误。证书支持最多 64 KiB 的 JSON、8 个参数、共 64 个单元，
每个名称最多 64 个字符、张量最多 8 维。

## AdamW 状态正确，续训仍会偏离吗？

[六份实测记录](examples/continuation)都通过了按名称核对 AdamW 的检查。
[漏恢复 StepLR](examples/continuation/scheduler.json)时，首步更新后的权重和一、二阶矩
仍逐位相同。连续训练的调度器提前一步将两组学习率减半，第 2 步就有 17 个权重出现差异。

| PyTorch 2.10 CPU 实测 | 首次出现权重差异的续训步 |
|---|---|
| [完整恢复](examples/continuation/replay.json) | 三批分别为 3、3、2 个样本，均一致 |
| [更换种子和数据集大小](examples/continuation/reseeded.json) | 两批各 4 个样本，均一致 |
| [多取一个随机数](examples/continuation/rng-drift.json) | 第 1 步 |
| [重置采样游标](examples/continuation/cursor.json)或[交换两个样本编号](examples/continuation/order.json) | 第 1 步 |
| [漏恢复 StepLR](examples/continuation/scheduler.json) | 第 2 步。首次更新使用的学习率仍相同。 |

```sh
lake build
out=$(mktemp -d)
trace=examples/continuation/replay.json
python3 -S scripts/continuation.py "$trace" --write "$out/Replay.lean"
python3 -S scripts/continuation.py "$trace" --verify "$out/Replay.lean"
fault=examples/continuation/rng-drift.json
python3 -S scripts/continuation.py "$fault" --write "$out/Drift.lean"  # 预期退出码 1
python3 -S scripts/continuation.py "$fault" --verify "$out/Drift.lean"  # 预期退出码 1
```

对这两份记录，`--verify` 会复验重新生成的证明，退出码与 `--write` 一致。
复验 `Drift.lean` 返回 1，说明证书确认这次恢复未通过。输入格式、工具或证书比对出错返回 2。
如果按名称核对优化器时就失败，命令返回 1，不生成证书。

对通过检查的记录，[Lean 证明](Reshard/Continuation.lean)仅使用检查点输入，推出本轮剩余批次的任意前缀中，
样本编号、掩码、损失、梯度和按名称查找的 AdamW 状态均相等。证明跟踪多步局部更新，
验证分片偏移持续有效。另一条定理仅用连续训练侧的随机抽样表，就能还原每个批次、
随机状态转移和 StepLR 学习率。[类型化测试](tests/Continuation.lean.in)
移除恢复侧的实测输出后，两条证明依然成立。四份故障证书还分别证明，首步样本编号、
掩码或下一学习率已经存在差异。

[标量检查](Reshard/UpdateConsistency.lean)跨参数、步骤和两条分支核对重复输入。
在主样例中，即使两侧同改一阶矩后记录仍逐位相等，拒绝证书也能证明，
没有共用的标量运算可以产生这组互相冲突的更新。
这项检查给出确定性 AdamW 的必要条件，无法验证每一个浮点运算结果。

**有界 CPU 记录达到 L5。** 两个逻辑 rank 共用一个 CPU 进程。假定导出可信、数据、
缓冲区和训练模式相同，双方共用确定性的随机状态转移、损失、梯度和标量运算。
CPU 随机算法与浮点内核仍在证明范围之外。
[复采、文件格式与边界](docs/continuation.zh-CN.md)说明了形式化结论和实测位比较各自能保证什么。

## 重放一次真实的进程数变化

用 [Elan](https://github.com/leanprover/elan) 安装仓库锁定的 Lean 4.35.0。
Lake 项目没有第三方依赖，工具链就绪后本节命令均可离线执行。

```sh
lake build
bin=.lake/build/bin/reshard
"$bin" plan examples/layout.json | "$bin" check -
"$bin" check examples/dcp.json
"$bin" locate examples/dcp.json 4 4
"$bin" replay examples/dcp.json examples/values.json
"$bin" emit-lean examples/dcp.json | lake env lean --stdin
```

[采集脚本](scripts/capture.py)在同一台机器上启动两个 CPU/Gloo 进程，
按行保存一张 5 × 7 的合成整数 DTensor，再用三个进程按列加载。
DCP 默认规划器生成六条读取记录。脚本提取各进程实际使用的最终读取计划、
检查点元数据和全部 35 个位置的[输入与输出值](examples/values.json)。

| 保存时的行号 | 加载进程 0，列 0–2 | 加载进程 1，列 3–5 | 加载进程 2，列 6 |
|---|---:|---:|---:|
| 0–2 | 3 × 3 | 3 × 3 | 3 × 1 |
| 3–4 | 2 × 3 | 2 × 3 | 2 × 1 |

全局坐标 `[4,4]` 的值是 **344**。`locate` 会显示来源是保存分片 1 的局部坐标
`[1,4]`，目标是加载进程 1 的局部分片 0、局部坐标 `[4,1]`。
`replay` 用 Lean 分别执行每个进程自己的读取计划，逐个核对输出值。
`emit-lean` 输出一份包含解码后常量、内核判定和重组定理的 Lean 文件。
可自行比对常量与原始记录，检查解码环节。

## 目标覆盖完整仍可能读错

**每个位置都恰好写入一次，恢复出的权重还会出错吗？**
把 `[0, 1, 2, 3]` 的前半段复制两次，会得到 `[0, 1, 0, 1]`。
两次读取都没有越界，目标也完全覆盖。[这个反例](examples/shifted.json)
会在检查来源坐标时被拒绝。[Lean 示例](tests/Examples.lean)验证了第 3 个下标的错误值。

## 四种失败样例

以下命令预期均返回状态码 1。

```sh
"$bin" plan examples/gap.json       # 保存布局漏掉坐标 2
"$bin" plan examples/overlap.json   # 目标布局对坐标 2 有两个所有者
"$bin" check examples/missing.json  # 进程 1 缺少一次读取
"$bin" check examples/shifted.json  # 进程 1 从局部偏移 0 读取，正确偏移为 2
```

如果把两个进程的整份计划互换，所有读取项合起来仍可能只是顺序不同。
[分布式检查器](Reshard/Distributed.lean)逐进程比对计划。
[Lean 示例](tests/Examples.lean)同时演示了直接合并会漏掉的错误。


## 完整布局的 JSON 格式与假设

* [布局文件](examples/layout.json)包含 `version: 1`、非空张量名 `fqn`、全局形状
  `size`、有序保存分片 `saved` 和按进程顺序排列的 `ranks`。
  各进程提供 `chunks`。[计划文件](examples/dcp.json)还需在各进程内提供 `items`。
  单个进程可以没有分片。标量的形状是 `[]`。
* 分片以元素为单位，使用全局起点 `offsets` 和正长度 `sizes` 定义半开区间
  `[offset, offset + size)`。`storage_index` 和 `dest_index` 都包含 `fqn`、
  全局 `offset`、保存分片列表或进程局部分片列表中从 0 开始的 `index`。
  `TENSOR` 读取项的 `storage_offsets` 和 `dest_offsets` 是分片内偏移，
  `lengths` 是复制范围的各轴长度。
* DCP 将 [`index` 用作查找提示](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/checkpoint/metadata.py)。
  这里要求提示值与 [PyTorch 2.10 规划函数](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/checkpoint/planner_helpers.py)
  完全一致。允许在单个进程内重排读取项，每对重叠分片应产生一条
  [规范交集记录](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/checkpoint/resharding.py)。
  自定义拆分读取、局部加载、副本、空轴与字节对象不在模型范围内。
* 数值重放按保存分片顺序读取 `saved_values`，按进程顺序及其局部分片顺序读取
  `target_values`。每个内部数组是一段稠密行主序有符号整数。
  重组定理允许任意元素类型，前提是源数据稳定、逻辑缓冲区相互独立、复制不改变元素值。
* 证明从解码后的有类型结构开始。JSON 适配、采集脚本、DCP 实现、存储完整性、
  机器字长下的地址计算、并发写入和设备传输均在证明范围之外。
  版本 1 只读取 JSON。独立的版本 2 恢复命令直接读取稠密 safetensors 分片。
  两种模式都不加载 Python pickle。

文件名 `-` 表示从标准输入读取。`batch plan` 和 `batch check` 逐行处理 JSON，
返回所有状态码中的最大值。成功返回 0，布局、计划或重放检查失败返回 1，
格式、用法或计算预算错误返回 2。[解码器](Reshard/Json.lean)拒绝重复和多余字段、
非整数字面量以及秩不一致的坐标。每份文档上限 8 MiB、64 个轴、每侧 512 个分片、
512 个进程、4,096 对候选分片及 4,096 条读取记录。端点网格、
[数值重放](Reshard/Replay.lean)（最多 65,536 个元素）和
[内核证书](Reshard/Certificate.lean)各有计算预算。这些上限不约束通用定理。

## 本地复现

```sh
scripts/check.sh                    # Lean 和 Python 3.10+，无需网络
python3.13 -m venv .venv            # 可选的 Linux CPU/Gloo 实测环境
.venv/bin/python -m pip install --only-binary=:all: -r requirements-torch.txt
PYTHON=.venv/bin/python scripts/check.sh --torch
.venv/bin/python -m pip install --only-binary=:all: -r requirements-hf.txt
PYTHON=.venv/bin/python scripts/check.sh --hf  # 含 --torch 和真实 Hub 读取测试
```

默认测试包括 `leanchecker`、[公理依赖审计](tests/Audit.lean)、内核证书及篡改反例，
以及 [97 份损坏的计划](tests/test_cli.py)。
[独立逐元素对照](tests/test_oracle.py)检查 14,630 个小布局和每个失败坐标，
覆盖 2 × 3 网格全部 34 种矩形划分之间的所有有序组合，
再补充 360 个覆盖 0 到 5 阶张量的布局。可选测试在本机重新采集
[分布式记录](examples/capture.json)，并逐字段对比
[1,516 个计划中的 7,687 条读取项](tests/torch_diff.py)与 PyTorch 2.10.0 的结果。

[Apache-2.0](LICENSE)
