**Wan2.2 I2V A14B 四步稠密基线**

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
- 区域编译在第二次文本编码时显存不足。TP2 × Ulysses2 双专家常驻在第二次条件图编码时显存不足。Graph 预热需显式设置 `enable_sequence_shard=true`，否则曾出现 302,400 token。正确长度下两个专家都捕获成功，但随后换入 T5 显存不足。将 T5 改为逐层加载后去噪报 CUDA 非法访存，原因尚未定位。以上配置不进入基准。
- 原始数据位于 `/workspace/sglang-wan2.2/benchmark/wan22_i2v/.local/results/audit/layer-20261213T082154`。读取 `suite.json` 获取逐条用时，`report.json` 查看配置对照。当前结论仅覆盖已测组合。
