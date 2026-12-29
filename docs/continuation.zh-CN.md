# AdamW 恢复后的随机续训

[English](continuation.md) · [项目首页](../README.zh-CN.md) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory/blob/main/README.zh-CN.md)

[主样例](../examples/continuation/replay.json)处理完 `[3,6,1]` 后保存检查点，
剩下三批依次为 `[5,4,0]`、`[2,10,9]` 和 `[8,7]`。
[漏恢复调度器的记录](../examples/continuation/scheduler.json)中，首次更新的权重和双矩逐位相同。
随后，连续训练的调度器把两组学习率减半，新建的调度器还要再等一次更新。
因此，直到第二步，17 个权重才全部出现差异。

## 离线复验与重新采集

离线命令只需要 Lean 4.35.0 和 Python 3.10 以上版本。

```sh
lake build
out=$(mktemp -d)
trace=examples/continuation/replay.json
python3 -S scripts/continuation.py "$trace" --write "$out/Replay.lean"
python3 -S scripts/continuation.py "$trace" --verify "$out/Replay.lean"
python3 -W error tests/test_continuation.py
```

在 Linux CPU 环境中安装[锁定依赖](../requirements-torch.txt)即可重新采集。
模型和数据均在本地生成，无需读取外部检查点或 pickle 文件。

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements-torch.txt
out=$(mktemp -d)
.venv/bin/python scripts/continuation_capture.py --out "$out/cases"
diff -r examples/continuation "$out/cases"
python3 -S scripts/continuation.py "$out/cases/reseeded.json" --write "$out/Second.lean"
.venv/bin/python tests/continuation_integration.py
```

省略 `--out` 时，程序与仓库内的六份记录逐字节比较。
[采集器](../scripts/continuation_capture.py)固定 PyTorch `RandomSampler`
产生的整轮顺序，对每行五个严格为正的特征执行概率为 1/2 的 CPU dropout，
用实际掩码作用后的输入做反向传播，依次推进 AdamW 与 StepLR。
两条分支开始前，采集器复制模型权重、按名称导出的 DCP 优化器状态、采样器、
调度器及 CPU 随机数生成器的全部 5,056 个字节。恢复时改变参数枚举顺序。
程序按对象身份核对状态所属参数，并在每一步将两份局部 AdamW 更新与恢复后的
完整优化器逐项比较。两个逻辑 rank 在同一 CPU 进程内运行。

六份记录共有 18 次恢复后更新和 36 次分片更新。
[额外实测](../tests/continuation_integration.py)改变批大小、保存时点、种子与调度周期，
另验证 12 个检查点的 39 次恢复后更新。包含仓库内的六份样例在内，
程序从各步输入端的随机状态重新执行 113 次 dropout，核对掩码与输出端的全部随机状态字节，
还用 binary64 乘法独立检查每一步学习率。

## 证书能证明什么

[Lean 库](../Reshard/Continuation.lean)将结论分为五部分。

1. `continuation` 仅依赖 `checkpointOK`。按名称核对优化器后，初始查找结果一致，
   各分片按全局偏移连续排列，采样器、随机状态与 StepLR 记录相同。
   每一步的梯度可以依赖全部参数、样本编号和 dropout 掩码。
   `step_assemble` 证明按各自偏移更新分片后重组与完整更新一致。
   `preserve` 证明多步迭代时偏移始终有效，可以对任意步数归纳，到本轮结束即停。
   结论包括损失、梯度、权重、双矩、步数、调度器与下一随机状态。
2. `replay_events` 只用连续训练侧的记录，就能推出恢复侧每一步的样本、掩码、
   随机状态转移、游标与学习率。有限抽样表以输入随机状态和元素个数为键，同键冲突会被拒绝。
   [类型化测试](../tests/Continuation.lean.in)对第一条证明移除两侧实测输出，
   对第二条证明移除恢复侧实测输出。测试还证明，仅重置游标就能使多步等价结论失效，
   即使按名称检查优化器仍能通过。
3. `recorded` 逐位比较实测的两条历史，`coverage` 推出本轮剩余样本按原顺序恰好各出现一次。
   [离线套件](../tests/test_continuation.py)用 Lean 核验 32 个状态和观测变异及 8 个标量更新冲突。
4. [`Update.necessary`](../Reshard/UpdateConsistency.lean)证明，任意固定的标量运算实现
   在模型中遇到相同输入时，必须给出相同结果。`consistent_updates` 联合检查两条历史，
   `update_coverage` 证明投影覆盖每一步的每个标量。
5. `distinguish` 覆盖四份实测故障。两条历史须能用合并抽样表中的同一个确定性生成器重放。
   首步样本编号、掩码或下一学习率若有差异，对任意共用的标量算术，模型中的两次执行都不相等。
   漏恢复调度器会在第一步结束时改变下一学习率，第二步才改变权重。

[命令行](../scripts/continuation.py)输出 JSON。退出码 0 表示通过，1 表示业务差异，
2 表示输入格式、资源上限、工具或证书错误。`--write` 仅新建文件。
对于四份故障记录，程序可生成拒绝证明，`--verify` 复验成功也返回 1。
如果按名称检查 AdamW 本身就失败，程序先给出诊断，不生成证书。
核验器从 JSON 重新生成源码，与传入文件逐字节比较，用 `--trust=0` 检查本地生成的源码。
在 JSON 末尾增加一个换行就会改变 SHA-256 绑定。程序不执行传入的证明文件。
**证书会公开权重、优化器与随机状态。**

## 两侧同时出现相同错误时

[主样例](../examples/continuation/replay.json)第一步的 `left[0]` 和 `skip[0]`
（扁平下标 0 和 10）权重不同，梯度却都为 0，更新前的双矩和两个 beta 值也相同。
将两条历史第 0 个单元更新后的一阶矩同时翻转最低位，两个分支依然逐位相等。
检查器会返回 1 并指出两个发生冲突的下标。运行以下回归测试即可复验。

```sh
python3 -S tests/test_continuation.py TestContinuation.test_deterministic_updates
```

对于这次改动，`ContinuationReplay.aligned` 证明检查点、采样、随机状态和调度检查
依然通过，两条历史相同。`ContinuationReplay.impossible` 则证明没有一套共用的
标量运算能产生所记录的 AdamW 更新。检查器使用三张独立的表，跨参数、跨步骤和
跨分支比较原始位模式。

| 结果 | 比较前必须相同的输入 |
|---|---|
| 一阶矩 | 原一阶矩、梯度、β₁ |
| 二阶矩 | 原二阶矩、梯度、β₂ |
| 权重 | 原权重和双矩、梯度、参数更新前步数、本步学习率、两个 beta、epsilon 和权重衰减 |

两条分支分别从按名称保存的检查点开始，此后每一步使用前一步更新后的单元。
例如漏恢复调度器后，第二步的实际学习率不同，允许权重结果不同。
双矩比较依然有效，每张表都涵盖两个分支。

## 输入格式与上限

顶层对象仅含下表字段。数字均为无符号整数。解码器拒绝重复键和多余字段。

| 字段 | 含义 |
|---|---|
| `profile` | `cpu-dropout-steplr-v1` |
| `optimizer` | 原有的[按名称核对 AdamW 的记录](../README.zh-CN.md)，包含保存的参数和加载后的分片 |
| `rng_base` | 保存的 CPU 随机状态，5,056 字节，以小写十六进制编码 |
| `saved`、`restored` | 由 0 至 N−1 构成的排列 `order`、已消耗样本数 `cursor`、批宽 `batch`、`rng` 与 `schedule` |
| `reference`、`resumed` | 连续训练和恢复训练各自直到本轮结束的逐步记录 |

`schedule` 记录 StepLR 的 `period`、1/2 的 binary64 编码 `gamma`、
`epoch`（PyTorch `last_epoch`）、`calls`（`_step_count`）、各组初始学习率 `initial`
和当前学习率 `rates`。学习率必须始终是正的 binary64 规格化数。
将其减半，相当于从编码中减去 2⁵²。起始游标须处于批边界且至少还剩一个样本。

每步包含编号 `ids`、扁平二值 `mask`、binary32 位模式 `loss` 与 `gradients`、
更新后的 `cells`（权重、一阶矩、二阶矩）及 `steps`。按参数排列的数组沿用保存时的全限定名顺序。
`rates` 是本步实际采用的学习率。`next_rates`、`epoch`、`calls` 与 `cursor` 描述下一状态。
`rng_in` 与 `rng` 分别记录输入和输出随机状态的差异。所有差异均相对于 `rng_base`，
按字节偏移严格递增排列为 `[偏移,新值]`，不得包含未改变的字节。保存时的差异为空。
解码器将每个状态还原为 79 个 64 字节的小端整数块后写入 Lean。

CLI 最多接受 128 KiB JSON、64 个样本编号、批宽 64，每侧最多八步。
沿用 AdamW 的证书上限，即八个参数、共 64 个单元、最多八维、名称最多 64 个字符。
生成的证书不超过 512 KiB。

## 信任边界

假定导出完整可信、名称稳定，数据、训练模式、dropout 缩放、模型缓冲区相同，
两侧共用确定性的稠密梯度函数、随机状态转移和标量运算。Lean 不验证 CPU 随机算法与
IEEE 浮点内核。重复输入一致是确定性 AdamW 的必要条件，通过检查仍不能证明存在
一套运算重现全部观测值。Lean 不重算损失、梯度和任意浮点更新。两侧同时改写损失，
或同时修改没有其他可比输入的末步权重，仍可能作为新记录通过。请保留可信的原始字节，
升级检查器后重新生成证书。采集、JSON 解码和摘要比较在内核之外。
本模型只覆盖一轮事先固定的顺序，未覆盖下一轮重新洗牌、数据加载进程或 CUDA 的
随机状态、预取、混合精度和分布式优化器实际读写。
