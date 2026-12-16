**Wan2.2 I2V 四步推理，VAE 与 Ulysses 四卡实测**

[后续五组通信与四块 FP16 解码实测](../ulysses/notes.md)

在 [NVFP4 双专家常驻版本](../nvfp4/report.md) 上，端到端均值从 **19.029 秒降到 13.986 秒**（1.36×）。距离 13.21 秒目标还差 0.776 秒。编码复用和通信分组各自通过逐元素等价检查。**局部 FP16 解码会改变像素，默认关闭。** 两套 NVFP4 DiT 自身相对稠密 FP8 的既有画质差异仍然存在。

**同一套 10 条 VBench-I2V 样本，两轮计时**

kevin2 GPU 0–3，RTX 5090，Ulysses 4，Eager，720p、81 帧、16 fps、seed 42。首步稠密 FP8，后三步用 3D Tile 和稀疏 Sage 主核，按头预算保持 `head603020.json`。各版本先生成 10 条参考视频并保存最终 latent，再计 20 次。端到端从 generate 调用到返回，含 MP4 写出。分段为 SGLang stage 耗时，未列出的文本编码和调度等仍计入端到端。

| 依次增加的改动 | 条件图编码 | 四步去噪 | 解码与写出 | 端到端均值 / 最慢（秒） | 峰值 allocated / reserved（MiB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| NVFP4 常驻 | 2.406 | 10.550 | 5.303 | 19.029 / 20.028 | 25,709 / 28,986 |
| [编码复用](paired.csv) | 0.947 | 10.481 | 5.254 | 17.425 / 18.319 | 25,709 / 28,786 |
| [局部 FP16 解码](late01.csv) | 0.879 | 10.475 | 3.324 | 15.186 / 16.064 | 25,709 / 28,926 |
| [两组头流水执行](group01.csv) | 0.875 | 9.262 | 3.325 | 13.986 / 14.710 | 25,709 / 28,708 |

相对相同输入的四步稠密 FP8 对照 `dense01`（25.646 秒），当前为 **1.83×**。早期原始四步稠密版本是 26.42 秒，用它计算为 1.89×。

三个开关依次为 `--wan-i2v-reuse-prefix`、`--wan-i2v-fp16-late-convs --quality high` 和环境变量 `SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=2`，均需显式开启。

各组独立运行，按样本和轮次配对。可以直接归因的分段收益为编码 1.458 秒、解码及写出 1.930 秒、去噪 1.214 秒。其余差值保留为组间波动。显存取框架报告的峰值，不含 CUDA 上下文。

**为什么能跳过零帧计算**

参考图之后有 20 组零帧，每组 4 帧。因果卷积最初仍能看到参考图。每层令感受野增加 `(核宽 − 1) × 此前累计步幅`，据此确定何时可以复用。首帧记为第 0 组。第 4 组依旧完整计算，从第 5 组才跳过输入卷积和 down_blocks[0–2]，后续层继续更新自己的历史帧。

| 缓存位置 | 时间感受野 | 首次保存组 | 组内最早输出依赖的原帧 | 旧 trace 可跳过的 GPU 活跃时间 |
| --- | ---: | ---: | ---: | ---: |
| down_blocks[2] 后 | 11 | 4 | 3–13 | 输入卷积至第 2 层约 848 ms |
| down_blocks[5] 后 | 21 | 6 | 2–22 | 第 3–5 层约 499 ms |
| down_blocks[8] 后 | 41 | 11 | 4–44 | 第 6–8 层约 118 ms |

[旧 trace](prefix.csv)估算每卡可少算 1.464–1.466 秒。[独立编码交替对照](encode.csv)实测 2.318 → 0.855 秒，少用 1.464 秒，峰值 allocated 从 6,344 降至 4,658 MiB。整网峰值未随之降低。

第一版直接使用 RGB 预处理后的首帧，通道布局与原版拼接零帧后的张量不同，首帧后验最大绝对差约 0.030。显式转为连续 NCTHW 后，四卡汇总的 390 组中间特征、21 个时间面的 32 通道后验、10 份最终 latent 最大绝对差均为 0，30 个 MP4 的 SHA-256 全部与原版相同。

**解码精度与视频差异**

[旧 trace](decoder_kernels.csv)显示 GPU 0 解码核活跃约 4.72 秒，最后两个上采样块的卷积占 2.68 秒，解码 NCCL 仅约 0.10 秒。只让这两个块的 12 个残差卷积做低精度计算，历史帧、归一化和残差相加保留 FP32。仅在显式开启并且请求为 `quality=high` 时生效。

[固定三条 latent 各轮换三次](decode.csv)，FP32（允许 TF32）、FP16、BF16 分别用 4.717、2.802、2.801 秒。FP16 与 BF16 的平均 RGB MSE 为 2.54×10⁻⁹ 和 1.39×10⁻⁷，故选择 FP16。整网 10 份 latent 与编码复用版完全一致。

把这次改动单独拿出来看，10 条视频共 810 帧。相同 latent 输入下，[送入编码器的 RGB24](rgb24.csv) 有 0.559% 的字节变化，PSNR 70.93 dB、亮度 SSIM 0.999984、LPIPS 0.000017。解码器浮点输出的均方误差为 1.64×10⁻⁹。

[两路视频分别压成 H.264 再解码](quality.csv)后，PSNR 37.35 dB、亮度 SSIM 0.9739、LPIPS 0.0232。变化最大的样本是 i2v-06，平均 LPIPS 0.0351。视频压缩放大了两路差异，因此需要同时保留原始帧和交付视频的指标。

[统一以四步稠密 FP8 为参照](dense_quality.csv)，10 条样本的均值如下。

| 版本 | latent MSE | PSNR（dB） | 亮度 SSIM | LPIPS |
| --- | ---: | ---: | ---: | ---: |
| 改动前 NVFP4 常驻 | 0.070742 | 21.1873 | 0.78768 | 0.10990 |
| 三项优化全部开启 | 0.070742 | 21.1876 | 0.78767 | 0.10996 |

两版对稠密参考的偏差接近，但单条偏差可以很大。i2v-05 的 LPIPS 为 0.2094，i2v-10 的 latent MSE 为 0.1556。10 条样本逐一核对，两版相对稠密参考的 latent MSE 完全相同。后续排查这两条样本，应先分别对照稀疏策略和 DiT 权重量化。

**通信重叠为什么优先于低比特交换**

[第 20 层四卡回放](../ulysses/layer20.csv)固定 i2v-07 的真实输入，每种方案轮换 12 次，表内为每次最慢 rank 的耗时中位数（毫秒），含双向交换、打包和注意力。四种实现均逐元素核对输出。低比特仅用于后三步，另核对池化、Q/K INT8、V FP8、scale 及有效块表。

| 去噪步 | 原始交换 | 拆分串行 | 双流重叠 | 低比特交换 |
| --- | ---: | ---: | ---: | ---: |
| 高噪 1 | 71.19 | 72.07 | 64.26 | — |
| 高噪 2 | 50.21 | 50.72 | 42.32 | 45.71 |
| 低噪 3 | 34.99 | 35.48 | 27.24 | 30.85 |
| 低噪 4 | 29.97 | 29.86 | 22.27 | 25.89 |

[低比特原型](../../ulysses/lowbit.py)在 FFN 均分基础上仅搬动边界 44、88、132 个 token，保留原有 256 行分段统计和末块 16 个位置。含统计、块均值、scale 和 BF16 回传，稀疏步每层每卡逻辑发送量由 553.71 降至 361.60 MiB。重排和额外通信仍有成本，保留为单层实验。两个方案都作用于相同的交换时间，不能把收益相加。

整网复用 SGLang 的 `ulysses_head_group_pipelined_attention`，每卡 10 个头拆成两组，在计算第一组时交换第二组输入，计算第二组时回传第一组输出。传递头偏移量 0 或 5，确保各头使用正确的块预算。稠密 FP8 核要求头维连续，分组后单独处理。限四卡、每卡 18,900 个 token、40 头、头维 128 的 Eager 路径，默认不启用。

在预热后的 i2v-07 上，按去噪 NVTX 范围内的 CUDA 调用关联 GPU kernel，同卡区间先取并集，再求通信与注意力的交集。[原版](../ulysses/serial.csv)每卡 324 个 NCCL 核、160 个注意力主核，交集为 0。[分两组后](../ulysses/grouped.csv)分别增至 644 和 320，交集为每卡 **1.193–1.340 秒**。分组没有减少传输字节。以 GPU 0 为例，NCCL 核累计从 2.659 增至 2.888 秒，但其中 1.193 秒与注意力主核同时运行。交集包含等待和资源竞争，实际收益取不带 profiler 的计时。

与未分组的局部 FP16 解码版比较，20 组配对去噪均提速。rank 0 CUDA Event 均值如下（毫秒）。

| 去噪步 | 未分组 | 两组重叠 | 节省 |
| --- | ---: | ---: | ---: |
| 高噪 1 | 3687.8 | 3428.7 | 259.0 |
| 高噪 2 | 2739.1 | 2416.6 | 322.5 |
| 低噪 3 | 2124.2 | 1806.5 | 317.7 |
| 低噪 4 | 1916.6 | 1602.3 | 314.3 |

10 份最终 latent 逐元素相同，30 个 MP4 的 SHA-256 全部相同。因而分组本身可以独立启用。当前 13.986 秒的实测含局部 FP16 解码，尚未测仅启用编码复用与分组的组合。

**复现**

基于 `b9f70b5f5b` 的工作树，在 `wan22-i2v` 容器中使用 GPU 0–3。以下结果名需换成未使用的名称，基准引用沿用原实验名。

```bash
cd /sgl-workspace/sglang/benchmark/wan22_i2v
export PYTORCH_ALLOC_CONF=expandable_segments:True
bash vae/run.sh inspect-all stable01
bash vae/run.sh compare-all compare02
bash nvfp4/run.sh prefix prefix01
bash vae/run.sh decode decode01
bash nvfp4/run.sh late late01
bash stage1/run.sh quality late01q prefix01 late01
bash vae/run.sh rgb24 raw01
SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=2 bash nvfp4/run.sh late group01
bash nvfp4/run.sh capture-usp uspdata01
bash ulysses/run.sh uspdata01 uspreplay02 --lowbit --steps 0 1 2 3
SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=2 bash nvfp4/run.sh late-profile grouptrace01
bash stage1/run.sh quality group01q dense01 group01
PYTHONPATH=.:stage1 python3 ulysses/timeline.py /exp/stage1/grouptrace01 /exp/stage1/grouptrace01/grouped.csv --whole
```

同目录用 `python vae/verify.py /exp/stage1/<对照> /exp/stage1/<候选> <输出.csv>` 核对相邻两组，局部 FP16 加 `--late`，通信重叠加 `--overlap`。原始采集任务在写完 16 份张量并关闭 worker 后，因运行中改写启动脚本而返回 127。保留原始退出码，核对两条视频与对照哈希相同后独立回放。首次回放暴露稠密核布局限制，修复后的 `uspreplay02` 完成 180 次计时并正常退出。
