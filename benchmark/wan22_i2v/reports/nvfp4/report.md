**Wan2.2 I2V 四步蒸馏，NVFP4 双专家常驻实测**

**结论**　四卡 Ulysses 下每张卡可以同时常驻两套 NVFP4 DiT。相比 FP8 逐层卸载，四步去噪从 13.27 秒降至 10.55 秒，端到端从 21.81 秒降至 19.03 秒。10 条视频相对稠密参考的 LPIPS 全部升高，保留为实验配置，默认方案不变。

**对照条件**

- kevin2，4 × RTX 5090，GPU 0–3，Ulysses 4，TP 1，Eager。VBench-I2V 固定 10 条，1280×720，81 帧，seed 42。每条先生成一次对照视频和最终 latent，再按相同顺序计时两轮。全程保留长尾。
- 两组使用同一份 LightX2V 260412 完整蒸馏权重的 BF16 转换版作为来源。旧配置 `headfixed01` 用 FP8 Linear 和 DiT 逐层卸载，新配置 `nvformal01` 用 NVFP4 Linear、关闭两种 DiT 卸载，并启用可扩展显存段。T5 仍按层卸载，VAE 仍分块解码。
- 两组共用 `stage1/head603020.json`。第一步为稠密 FP8 自注意力，后三步使用 3D Tile 和 SM120 稀疏自注意力，Q/K 为 INT8，V 为 FP8，按头分配块预算。交叉注意力使用 SDPA。采样时间步为 1000、937.5、833.33、625，前两步高噪，后两步低噪。
- 端到端从调用 `generate` 到返回，含 MP4 写出，不含加载和预热。去噪取 `DenoisingStage` 墙上时间。步耗时取 rank 0 的 CUDA Event，四卡不相加。两次实验独立运行，按样本和轮次配对，未交替运行。

**速度和显存**

| 指标 | FP8 逐层卸载 | NVFP4 双专家常驻 |
| --- | ---: | ---: |
| 端到端均值 / 中位数 / 最慢，秒 | 21.809 / 21.324 / 30.549 | 19.029 / 19.024 / 20.028 |
| 四步去噪平均，秒 | 13.268 | 10.550 |
| 高噪第 1 / 2 步平均，毫秒 | 4441 / 3451 | 3706 / 2768 |
| 低噪第 3 / 4 步平均，毫秒 | 2798 / 2553 | 2141 / 1930 |
| 单卡峰值 allocated / reserved，MiB | 8951 / 13568 | 25709 / 28986 |

20 对请求中，去噪和端到端均有 20 对更快。每次去噪平均节省 2.717 秒，端到端节省 2.780 秒。FP8 的一次 30.55 秒长尾拉高了均值，按中位数比较端到端节省 2.30 秒。按样本成组、有放回重采样 10,000 次，两轮一起抽取，端到端均值节省的 95% 区间为 2.18–3.78 秒，未包含两次独立运行之间的系统偏差。见 [每次请求](requests.csv) 和 [配对差值](paired.csv)。

显存取 PyTorch 分配器快照，设备总占用还包含 CUDA 上下文等开销。初次检查时有可恢复的分配失败重试。启用 `expandable_segments:True` 后，10 次参考生成和 20 次计时均成功，日志中分配失败重试为 0。该结论限于本次单请求规格。

**怎样确认双专家常驻**

1. `nvfp4/check.py` 在一次预热与两次请求中核对四卡的参数设备和地址。两个专家各 400 个 Linear 命中 ModelOpt NVFP4。自各自首次前向开始，参数地址保持不变。每卡每个专家的参数为 9,258,615,168 字节，合计 17.25 GiB。每套 checkpoint 的张量为 8,379,610,368 字节，加载后还需处理 scale 布局。见 [逐卡记录](resident.csv)。
2. `nsys` 独立抓取 `i2v-07`。第一次 QKV 交换至最后一次输出交换之间，每张卡均命中 1,352 次 SM120 E2M1 GEMM，H2D 拷贝 0 次。FP8 卸载参考 trace 在对应窗口内每卡 1,989 次、53,341 MiB。窗口未包含首层预取和 T5。旧 trace 来自 `headtrace01` 的 `headshift`，包含冷启动开销，只比较搬运量。见 [逐卡统计](transfer.csv)。
3. 常驻后同一专家第二步复用文本 K/V，Linear 调用从 400 降到 320。新旧耗时差包含量化、常驻、缓存和分配器的共同影响，无法单独归因给 FP4 或省掉的 H2D。PCIe 上的 Ulysses 交换仍保留。

**画质和适用范围**

同一组 10 个输入，逐条与四步稠密 FP8 的视频和最终 latent 比较。SSIM 取亮度，LPIPS 使用 SqueezeNet，首帧 LPIPS 单独与输入图比较。两组各 20 个计时视频均与本配置对应参考轮 MP4 的 SHA-256 一致，画质每条只计一次。

| 配置 | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ | 首帧 LPIPS ↓ | latent MSE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP8 稀疏 | 27.20 | 0.8874 | 0.0576 | 0.1036 | 0.01635 |
| NVFP4 稀疏 | 21.19 | 0.7877 | 0.1099 | 0.1156 | 0.07074 |
| FP8 稀疏，仅 7 条未校准样本 | 25.50 | 0.8617 | 0.0644 | 0.1082 | 0.01818 |
| NVFP4 稀疏，仅 7 条未校准样本 | 19.63 | 0.7443 | 0.1237 | 0.1221 | 0.07977 |

直接比较两个稀疏版本，平均 LPIPS 为 0.1084，latent MSE 为 0.07115。相同稀疏策略下，量化改变 Q/K 后，选中的块也可能改变。这里测得的是整套替换后的偏差。只抽看了 05、07、10 的第 73 帧，差异包括企鹅脚的位置、车头与沙尘形态和鱼群分布。指标衡量同种子下与参考的接近程度，无法单独说明视频的主观质量。

本机对照目录中的 `dense01`、`headfixed01`、`nvformal01` 依次对应稠密 FP8、稀疏 FP8、稀疏 NVFP4。

**复现**

`nvfp4/calibrate.py` 在原 FP8 稀疏运行中采集 01、03、07 的激活范围，每个专家和投影独立取四卡最大绝对值。`nvfp4/quantize.py` 从 BF16 原件直接量化，按 16 个元素一组打包 E2M1 权重和 E4M3 块 scale，权重和激活各有全局 scale。每个专家 40 层，每层自注意力、交叉注意力各 4 个投影和 2 个 FFN 投影，其他参数保留原精度。逐矩阵抽样解码检查，两个专家最差抽样相对 L2 分别为 10.34% 和 10.35%。

kevin2 仓库为 `/workspace/sglang-wan2.2`，基于 `b3964b8f3f` 和当前阶段一未提交的按头稀疏配置及代码。权重位于 `benchmark/wan22_i2v/.local/results/nvfp4/260412/{transformer,transformer_2}`，容器内为 `/exp/nvfp4/260412`。保留原权重与默认启动方式。已有权重可直接用下方命令，运行编号须未使用。

```bash
docker exec -w /sgl-workspace/sglang/benchmark/wan22_i2v \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  -e PYTORCH_ALLOC_CONF=expandable_segments:True \
  wan22-i2v bash nvfp4/run.sh formal nv_recheck01
```

重新量化时，在同一容器的上述工作目录执行。为新权重另选空目录，防止覆盖。质量评测依赖已保存的两套 FP8 参考。

```bash
export WAN_NVFP4_ROOT=/exp/nvfp4/260412_recheck
bash nvfp4/run.sh calibrate nv_recal
bash nvfp4/run.sh convert nv_repack nv_recal
bash nvfp4/run.sh check nv_reaudit
bash nvfp4/run.sh profile nv_retrace
export PYTORCH_ALLOC_CONF=expandable_segments:True
bash nvfp4/run.sh formal nv_retest
bash stage1/run.sh quality nv_retestq dense01 nv_retest
bash stage1/run.sh quality nv_retestvs8 headfixed01 nv_retest
```

本次分析可在 kevin2 仓库内的 `benchmark/wan22_i2v` 复算。原始数据在 `.local/results/stage1`，校准、转换和检查编号依次为 `nvcal01`、`nvpack01`、`nvcheck01`。

```bash
python3 -B nvfp4/transfers.py .local/results/stage1/nvtrace01
PYTHONPATH=stage1 python3 -B nvfp4/summarize_nvfp4.py nvcheck01 nvformal01
```
