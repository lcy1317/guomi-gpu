# v15 历史 12 卡原始计时

[下载 432 条设备侧记录](v15_fleet.csv) · [查看已发布的 408 行矩阵](../../../results/guomi_v12_gpu_matrix.csv) · [查看本机原始 JSONL](../../../results/v15_0_bench_all_5060ti.jsonl)

本表从 11 份历史 `bench_all` 日志和 RTX 5060 Ti 的已发布 JSONL 恢复 OpenSMX v15.0 的性能数据。每卡 19 个 Tier 1 原语和 17 个 Tier 2 设备驻留流程，每项 10 次，共 4,320 个原始耗时。保留各设备实际批量、输入字节数、内核路径和校验方式。数据不含主机接口往返时间、第三方实现配对计时或新租赁结果。

| 历史来源 | GPU 与原记录功率限制 | 卡数 | 条目 |
|---|---|---:|---:|
| 自有裸机 | RTX 4060 Ti、4070 SUPER、4090、5060、5060 Ti、5070 Ti、5080。未记录功率限制 | 7 | 252 |
| Vast.ai | RTX 3080 320 W、4080 SUPER 320 W、5070 180 W、5090 575 W、B200 1000 W | 5 | 180 |

来源、功率限制、CUDA 运行时及驱动支持的 CUDA 版本沿用原矩阵。功率限制仅为当时记录的上限，未测量实际用电。原矩阵未提供 Vast.ai 机器的独占方式。日志仅导出公开设备规格与基准字段。

## 与已发布矩阵核对

- `matrix_match=true` 的 408 条按 GPU 全名和算子名与原矩阵一一对应。吞吐、平均耗时、变异系数均与历史记录吻合，允许原矩阵显示精度下的末位舍入。文件名和列名中的 `v12` 沿用早期命名，版本字段均为 `v15.0`。
- `matrix_match=false` 的 24 条是每张卡的 `SM4-CTR (T4-ILP2)` 与 `SM4-ECB (T4-ILP2)`，原矩阵未列出。完整数据包含 228 条 Tier 1 和 204 条 Tier 2。
- `verified=true` 代表该条目的基准校验通过。所有记录为 `runs=10`、`checked_runs=1`。抽样和整批核验以 `verify_method`、`n_checked`、`n_attempted` 等字段为准。
- 历史 SM3 Multi-Block 每卡输入总量为 360 至 850 MiB，SM3 完整摘要为 262,144 条独立的 1 KiB 消息，SM4-CTR 0-BC 为 108 至 388.5 MiB。复用结果前需检查批量和计时边界。页面中另列的同卡开源对照使用自己的配对试验。

## 离线复核

在仓库根目录使用 Python 3 标准库即可检查 CSV。第二条命令供持有 11 份原始日志的维护者复核。去掉第二条命令中的 `--check` 可重新导出 CSV。

```bash
python3 benchmarks/comparisons/fleet/reference/extract.py --check
python3 benchmarks/comparisons/fleet/reference/extract.py --logs "$LOG_DIR" --check
```

`raw_ms` 是按轮次保存的 JSON 毫秒数组。脚本检查每卡算子覆盖、设备信息、校验计数和有效耗时。按 10 轮算术均值复算 `throughput`，字节吞吐用 `payload_bytes × 8 / mean_ms / 10⁶` 得到 Gbps，操作吞吐用 `batch_size × 1000 / mean_ms` 得到 op/s。P95 采用最近秩，10 轮时等于最大值。CV 采用样本标准差。以已保留六位小数的逐轮毫秒值重算，平均耗时最大绝对偏差约 0.0000006 ms，CV 最大绝对偏差小于 0.00005 个百分点，两种吞吐的最大相对偏差均小于 0.00001%。
