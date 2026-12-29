# 从 Hugging Face 分片到 PyTorch DTensor 缓冲区

[English](hugging-face.md) · [项目首页](../README.zh-CN.md) · [加载记录](../examples/hf/restore.json) · [索引](../examples/hf/model.safetensors.index.json)

Hub 索引声明每个张量位于哪个文件。PyTorch 2.10 的
[HuggingFaceStorageReader](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/checkpoint/hf_storage.py)
从实际分片文件头发现张量。将索引中 `embed.weight` 和 `head.weight`
的文件名互换之后，DCP 加载的所有位仍然相同。本地加载能成功，
发布的索引却可能指错文件。[真实集成测试](../tests/hf_integration.py)只改变索引，
再运行一次分布式加载，就能复现这一现象。

## 离线试用

安装 Lean 4.35.0 后，仓库附带的二进制样例无需 Python 或网络即可运行。

```sh
lake build reshard
bin=.lake/build/bin/reshard
trace=examples/hf/restore.json
index=examples/hf/model.safetensors.index.json
"$bin" restore "$trace" "$index"
"$bin" restore "$trace" examples/hf/swapped.index.json  # 返回 1，index_mismatch
"$bin" emit-restore "$trace" "$index" embed.weight | lake env lean --stdin
```

[Hub 导出器](https://github.com/huggingface/huggingface_hub/blob/v1.6.0/src/huggingface_hub/serialization/_torch.py)
按每个分片 96 字节的预算保存小型 CPU 模块。其中一个嵌入矩阵是转置后不连续的视图，
导出时按逻辑值写成稠密行主序。Hub 的 `load_torch_model` 将五个张量全部恢复到另一个模块。
随后 PyTorch DCP 在一维 CPU 设备网格上恢复三个指定张量。每个进程按照
[`dcp.load` 的要求](https://docs.pytorch.org/docs/2.10/distributed.checkpoint.html)
请求相同的键集合。采集脚本以全零缓冲区作为加载目标，数据类型与文件保持一致。

| 张量 | 文件序号与字节区间 | 布局 | 进程 0、1、2 的局部形状 |
|---|---|---|---|
| `embed.weight` BF16 | 1 / [112, 182) | Shard(1) | 7 × 2、7 × 2、7 × 1 |
| `head.weight` F16 | 2 / [196, 266) | Shard(0) | 2 × 7、2 × 7、1 × 7 |
| `norm.weight` F32 | 3 / [192, 212) | Replicate | 5、5、5 |
| `head.bias` F32 | 2 / [176, 196) | 略过 | 无读取 |
| `extra.step` I64 | 3 / [168, 192) | 略过 | 无读取 |

表中偏移均相对于文件起点。三个文件合计包含 204 个载荷字节，其中 160 个属于本次请求。
算上副本，共核对 200 个字节，对应 85 个原始元素字。所有张量的描述符都会被检查，
包括未加载的两个张量。检查器不评判这两个张量的载荷值。

把一个副本的首个零值改为正零，数值相等，位模式不同。检查器会指出进程 2、
`norm.weight[0]`、文件偏移 192，以及原始字 2147483648 和 0。

```sh
python3 -c 'import json,sys
t = json.load(sys.stdin)
t["ranks"][2]["norm.weight"]["bits"][0] = 0
print(json.dumps(t))' < "$trace" | "$bin" restore - "$index"
```

## 采集本地检查点

可选集成使用 Linux、小端 CPU、本机回环接口上的 Gloo、
[PyTorch 2.10.0+cpu](../requirements-torch.txt)、NumPy 2.3.5、
[Hugging Face Hub 1.6.0 和 safetensors 0.7.0](../requirements-hf.txt)。
依赖就绪后，所有测试只需本地数据。

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements-torch.txt
.venv/bin/python -m pip install --only-binary=:all: -r requirements-hf.txt
PYTHON=.venv/bin/python scripts/check.sh --hf

tmp=$(mktemp -d)
.venv/bin/python scripts/hf_capture.py demo "$tmp/export"
.venv/bin/python scripts/hf_capture.py capture "$tmp/export" "$tmp/trace.json" \
  --world 2 --placements '{"embed.weight":"shard:0","norm.weight":"replicate"}'
.lake/build/bin/reshard restore "$tmp/trace.json" "$tmp/export/model.safetensors.index.json"
```

`demo` 需要一个尚不存在的目录。采集自己的数据时，向 `capture` 提供现有 Hub 分片目录、
新输出文件名和 JSON 布局映射。使用 `save_torch_state_dict` 导出时，
选择 `safe_serialization=True` 和足够小的 `max_shard_size` 以产生真实分片索引。
采集与核对期间请保持目录稳定。[Python 接口](../scripts/hf_capture.py)
为 `capture(Path(directory), placements, world=2)`。请在
`if __name__ == "__main__"` 保护下调用，让 Python 正确创建子进程。

[分片规则](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/placement_types.py)
使用宽度 `ceil(size[axis] / world)`，最后一个分片可以更短。
选择每个进程都有非空分片的轴。布局映射明确指定要恢复的键子集。
请求了缺失的键会失败。采集沿用标准加载规划器，记录最终的 `ReadItem` 列表
和读取器选用的文件路径。

## 检查约定与证明边界

* [版本 2 加载记录](../examples/hf/restore.json)声明 `world_size` 和 `placements`，
  `ranks` 按进程顺序排列。各进程必须报告完全相同的请求键集合。每个键对应
  文件名 `file`、类型 `dtype`、`chunks` 中唯一的本地 DTensor 分片、
  DCP 读取项 `items` 和按行主序记录的无符号原始位模式 `bits`。
  布局映射本身是输入，请核对它是否覆盖了所有预期权重。
* [适配器](../Reshard/Shards.lean)读取索引所在目录中名为
  `model-XXXXX-of-XXXXX.safetensors` 的本地普通文件。
  索引含 `metadata.total_size` 与 `weight_map`。
  稠密 [safetensors](https://github.com/huggingface/safetensors/blob/v0.7.0/README.md#format)
  文件头允许省略 `__metadata__`，提供时只接受 `{"format":"pt"}`。
  每个张量完整位于一个文件中。支持 BF16、F16、F32、F64、I8、I16、I32、I64 和 U8，
  各轴长度为正，最多 64 轴。
* [`packed_cover` 和 `verified_file`](../Reshard/Routing.lean)证明载荷完整覆盖与唯一文件路由。
  [`verify_shards`、`verify_replicas` 和 `verify_byte`](../Reshard/Dense.lean)
  证明分片覆盖、各副本位模式一致，以及每个原始字对应的真实文件字节和边界。
  [`emit-restore`](../Reshard/RestoreCertificate.lean)生成单个张量的内核重放证书，
  包含**整个选中分片**、解码后的名称和路由表。若其中有私有权重，请妥善保护证书。
* 证明从有类型的描述符、字节数组和观测记录开始。文件发现、JSON 解析、记录是否忠实、
  并发行为与类型转换不在证明范围内。重放成功表示记录与给定字节一致，
  无法证明数据来源真实。[独立测试](../tests/test_restore.py)覆盖二进制重放、
  伪造记录、无效文件头、路由对调、内核证书篡改，以及对每个选中字节分别做一位改动。
* 命令行限制为总计 16 MiB 分片、128 个文件、512 个键、32 个进程、单文件头 1 MiB、
  单 JSON 文档 8 MiB、每个张量每进程 65,536 个局部字、总计 262,144 个观测字。
  小型内核证书限 4 轴、8 进程、16 个索引键、名称长度 128 个字符、
  单个选中文件 4,096 字节、所选观测数据 128 个字。比较失败返回状态码 1，
  输入格式无效、不受支持或超预算返回 2。

## 部分加载与重叠局部请求

`reshard requests examples/requests.json` 使用原有版本 1 计划格式。
六个源元素分在两个块中。两个进程都请求中间四个元素，其中一个进程还用不同的局部键
额外请求中间两个元素，另一个进程不请求任何内容。[通用证明](../Reshard/Requests.lean)
按进程内的目标缓冲区键检查写入次数，证明副本重叠处的值一致，并保留未请求缓冲区的内容。
严格的 `check` 模式仍要求目标分片完整划分全局张量。
