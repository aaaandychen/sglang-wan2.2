**Wan2.2 I2V A14B 四步稠密基线**

[阶段一结论](reports/stage1/closeout.md) 汇总四卡双轮回归、画质取舍、PV 二次剪枝和 3D Tile 的联合实测。

[PV 二次剪枝评测](reports/stage1/pv.md) 对照相同选块预算下的主核、四卡耗时与视频误差。进入阶段二的 Linear 激活量化融合前，先对 Wan 的真实 GEMM 尺寸实测 FP8 和 NVFP4，确认精度及 scale 布局再定融合接口。

[四步稀疏 Attention 评测](reports/stage1/stage1.md) 包含 10 条 I2V 样本的双轮计时、视频对照、单层误差、四卡通信分析和复现命令。

[四卡性能报告与复测数据](reports/stage0/stage0.md) · 推荐使用 `t5-layer`，保留 `layer` 作为原始对照。10 个固定样本平均耗时从 26.42 秒降至 25.57 秒，输出 MP4 逐字节一致。报告包含逐样本计时、显存口径、精度对照和复跑命令。

在 kevin2 的 `/workspace/sglang-wan2.2` 下执行。首次运行用 `setup.sh` 创建容器，之后复用 `wan22-i2v`。容器只使用物理 GPU 0–3。旧容器 `wan22-stage02` 的挂载已不适用于本脚本。

```bash
cd /workspace/sglang-wan2.2
bash benchmark/wan22_i2v/setup.sh --check
bash benchmark/wan22_i2v/setup.sh
b=/sgl-workspace/sglang/benchmark/wan22_i2v
docker exec wan22-i2v bash "$b/run.sh" layer --ids i2v-07 --repeat 2
```

**文件位置**

在其他机器上，设置环境变量 `WAN_DATA_ROOT` 指向权重和 `experiments/` 的父目录。kevin2 已在本机的 `.local/data-root` 保存该路径。

- 容器内 `/sgl-workspace/sglang` 对应宿主机代码库，按只读挂载。基准参数在 `benchmark/wan22_i2v/run.sh`。`configs/lightx2v/` 存放上游参考配置，运行时不自动加载。
- 权重下载工具在 `tools/download/`，VBench 选样脚本在 `tools/vbench/`。数据盘仅存模型及数据集，包括模型加载所需的配置和索引。容器内 `/cases` 是 10 条 I2V 用例，`/exp/weights` 是转换后的权重。已有权重无需重打包，只有 `bash benchmark/wan22_i2v/setup.sh --repack` 会以可写方式挂载转换目录。
- `/exp/audit` 和 `/exp/runs` 对应 `benchmark/wan22_i2v/.local/results/` 下的同名目录。运行配置快照、计时、视频、latent 都在这里。`.local/legacy/` 仅保留历史文件，不参与执行。`.local/` 不进 Git。
- `--check` 使用临时 CPU 容器检查挂载和采样器，不启动生成任务。

每次启动都单独加载模型。在同一进程中先预热一次并取出 latent，再做计时请求。用 `--ids all --reference-pass --repeat 2` 在正式测速前保存 10 个样本的参考视频和 latent，然后跑两轮。默认计时请求不导出 latent，加 `--save-latents` 会产生轨迹回传开销。每次运行保存单独的 `/exp/audit/<模式>-<时间>` 目录。读取 `times.jsonl` 中 `warmup=false` 的 `wall`，单位为秒，测量从调用 generate 到生成 MP4 并返回。日志里的 DenoisingStage 包含权重切换与等待。预热和计时都关掉跨请求条件缓存，以免第二次跳过 T5 和条件图编码。请求内 K/V 复用仍按模型代码判定。


**四步推理**

`run.sh` 给原版 Diffusers 模型指定高、低噪两个完整权重目录。由 `repack.py` 把 260412 版 FP32 权重逐个改成 Diffusers 键名并转 BF16，启动时再对两个 DiT 主投影在线量化到 FP8。模型原件和转换后权重均留在数据盘。Self-Attention 使用 `fp8_fa_sm120`，Cross-Attention 使用 `torch_sdpa`。CFG 两段均为 1，TeaCache 关闭。

采样器通过 `--scheduler-class-override WanStepDistillScheduler` 显式选择，默认 I2V 继续走 UniPC。四步设置为 shift 5、分界 900，取点 1000、937.5、833.3333、625。前两步高噪，后两步低噪。初始 latent 与采样更新用 FP32。无需加载旧实验的 probe 或设置 PYTHONPATH。


**实验对照**

- `layer` 使用 Ulysses4，逐层流式加载 DiT。
- `whole` 使用 Ulysses4，整专家换入换出。日志中出现 `reused request-local text K/V` 才能确认至少一次命中。
- `graph` 在 layer 上启用 Breakable CUDA Graph，用 1280×720、81 帧、4 步预热两个专家。要检查 capture 和 signature miss 日志，并对照输出。
- `graph-t5` 在 graph 上额外为 T5 启用逐层卸载，减轻捕获后下一次文本编码的显存压力。
- `compile` 在 layer 上单独启用区域编译，使用 default 模式。启用 Graph 时框架会跳过 DiT 编译。
- `tp2` 使用 TP2 × Ulysses2，双专家分片常驻，T5 逐层加载。切换并行方式可能改变归约精度和可用融合路径。

生成后可以在容器内核对与历史四步参考的偏差。以下命令读取已保存的参考样本 i2v-07，对比预热 latent 和所有同编号视频的 81 帧。

```bash
docker exec -e CUDA_VISIBLE_DEVICES= wan22-i2v bash -c 'python /sgl-workspace/sglang/benchmark/wan22_i2v/compare.py /exp/runs/distill-i2v-07-20261213T065828 "$(cat /exp/audit/layer.latest)"'
```

历史 nsys 的 `trace.sqlite` 可用 `fusion.py` 按 GPU 统计核调用次数。该统计含首次融合校验，不能把它直接当作业务层数或多卡耗时。

**2026-12-13 验证记录**

本次采用 `layer` 作为后续四步稠密对照。kevin2 的 0–3 卡，SGLang 源码基于 `168f85b3a1d85935da845cef2dd7fdd777329db1` 加上本工作区四步适配。用下面的命令复跑。

```bash
docker exec wan22-i2v bash /sgl-workspace/sglang/benchmark/wan22_i2v/run.sh layer --ids all --reference-pass --repeat 2
docker exec -e CUDA_VISIBLE_DEVICES= wan22-i2v bash -c 'python /sgl-workspace/sglang/benchmark/wan22_i2v/verify_suite.py "$(cat /exp/audit/layer.latest)"'
```

- VBench-I2V 固定子集 10 条，1280×720、81 帧、16 fps、seed 42。先逐条导出视频和 FP32 latent，随后两轮计时。20 次平均 26.42 秒，最慢单次 27.01 秒，平均去噪 17.59 秒，峰值 26,620 MB。计时成片逐个与本配置的参考 MP4 比较，20 个 SHA-256 全部相同。这只验证重复性，未评定蒸馏相对原版的画质。
- i2v-07 的逐层卸载热跑均值 26.16 秒，整专家卸载 28.52 秒。后者命中了请求内文本 K/V，整条请求仍较慢。两者与历史四步参考 latent MSE 均为 0。历史 trace 显示每卡各有 160 次 FP8 自注意力、322 次 QK RMSNorm + RoPE 融合和 484 次残差归一化调制融合调用。量化 Linear 未通过 Linear + GELU 融合的适用性检查。
- 区域编译在第二次文本编码时显存不足。TP2 × Ulysses2 双专家常驻在第二次条件图编码时显存不足。Graph 预热需显式设置 `enable_sequence_shard=true`，否则曾出现 302,400 token。正确长度下两个专家都捕获成功，但随后换入 T5 显存不足。早期将 T5 改为逐层加载后曾在去噪时触发 CUDA 非法访存，修复结果见下文。以上配置不进入基准。
- 原始数据位于 `/workspace/sglang-wan2.2/benchmark/wan22_i2v/.local/results/audit/layer-20261213T082154`。读取 `suite.json` 获取逐条用时，`report.json` 查看配置对照。当前结论仅覆盖已测组合。

**四卡全流程 GPU 时间线**

在 kevin2 的仓库根目录执行，先按前文启动一次 `wan22-i2v` 容器。采集模式沿用四步稠密 `layer` 的推理参数，额外打开 Nsight Systems 和 SGLang 逐层 NVTX。以下命令先预热一个请求，再测一个同样本请求。

```bash
set -e
cd /workspace/sglang-wan2.2/benchmark/wan22_i2v
docker exec wan22-i2v bash /sgl-workspace/sglang/benchmark/wan22_i2v/run.sh profile --ids i2v-07 --repeat 1
run=$(cat .local/results/audit/profile.latest)
docker exec wan22-i2v nsys export --type sqlite -o "$run/trace.sqlite" "$run/trace.nsys-rep"
python3 profile_report.py ".local/results/audit/$(basename "$run")"
```

- 在 Nsight Systems 打开 `trace.nsys-rep`，搜索 `wan_request/01-i2v-07` 并放大该时间段。主进程标出了 generate 的起止，四个工作进程标出了 stage、denoising_step、predict_noise 和 scheduler_step。首个 `wan_warmup/` 请求不进入报告。
- 浏览器打开 `01-i2v-07.html` 可直接看四卡时间线。逐卡明细保存在 `.stages.csv`，按窗口和核函数汇总的调用次数、执行时长保存在 `.kernels.csv`。多个正式请求可用 `--index 1` 查看第二条。
- 每个窗口由本卡工作进程的 CPU NVTX 起止时间定义。GPU 核、拷贝和填充按与窗口相交的区间统计，同类活动取时间并集。拷贝字节按开始时刻归属。异步提交可能让 GPU 工作跨过阶段边界。NCCL 可能包含等待，不能把 NCCL 时长直接当成通信优化收益。开启逐层标记会增加开销，性能对比仍以不开 profiler 的多样本数据为准。
- `.launches.csv` 用进程和 correlation ID 关联 CUDA API 与 kernel，再按提交线程和调用时间归属 NVTX 标记。查看每个去噪步的 GPU 时间请看该表的 `kernel_span_ms`，或 HTML 的去噪步表。图中步骤横条从四卡最早的首核开始，到最晚的末核结束。主机可提前提交下一步，不能用进度条或 CPU 标记的宽度代替 GPU 执行时间。

**I2V 去噪拆分和四卡捕图验证**

`stage0_analysis.py` 读取上述 profile 模式导出的 SQLite。针对仅一条正式请求、四步、两个专家各执行两步、每步 40 层的 Wan2.2 I2V 配置执行检查。复算当前 trace 时直接传入其目录。

```bash
cd /workspace/sglang-wan2.2/benchmark/wan22_i2v
python3 -B stage0_analysis.py .local/results/audit/profile-20261213T111203
```

- `stage0.json` 记录六段墙上时间及其他差额。高低噪按 CUDA API 的 correlation ID 关联四卡实际执行的首核和末核。交界处的 H2D 和 cudaFree 分别计算时间交集。API 与空档重叠不能单独证明因果。
- `kernel_groups.csv` 按 NVTX 子模块和核名分别统计自注意力、跨注意力、投影、FFN、通信等。`a2a.csv` 对齐四卡每层两次交换。提前到达时间表示该卡的通信核比最后一张卡早启动多久，不等于纯等待。
- `amdahl.csv` 给出分卡敏感度估算。固定其他开销并假设相应耗时完全从关键路径扣除。四卡开销不能相加。

下列独立测试要在 GPU 0–3 空闲时执行。按真实尺寸验证 SGLang 的 Ulysses 交换和 FP8 Attention 单层 CUDA Graph 回放，需要四卡可用。它不加载完整权重。修复 RoPE 缓存生命周期后，整网分段图已通过两个样本的回放检查。去噪仍慢于 Eager，退出时也观察到 worker 超时，暂不默认启用。

```bash
docker exec -e OMP_NUM_THREADS=2 wan22-i2v torchrun --nnodes=1 --master-addr=127.0.0.1 --master-port=29568 --nproc-per-node=4 /sgl-workspace/sglang/benchmark/wan22_i2v/graph_probe.py
```
