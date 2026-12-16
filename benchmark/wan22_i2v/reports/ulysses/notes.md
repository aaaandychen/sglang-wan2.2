**四卡通信与解码复测**

后续[低比特通信与解码融合实验](exchange.md)沿用下文的五组、四块配置作为对照。

**五组通信与四块 FP16 解码的整网结果**

保留原有 720p、81 帧、seed 42、四步蒸馏、双 NVFP4 专家常驻与分头预算。比较两组通信加最后两个解码块 FP16（group01），以及五组通信加全部四个上采样块的残差卷积 FP16（depthgroup01）。每个配置先保存 10 个参考输出，再对 10 条样本各计时两轮，无 profiler。两个配置独立运行，未交替。GPU 仅用 kevin2 的 0–3 卡。

[逐条计时](../vae/depthgroup01.csv)在四卡逐请求校验了时间步、专家选择和输出哈希。下表为均值，单位秒。

| 版本 | 条件图编码 | 去噪 | 解码与写出 | 端到端均值 | 端到端中位数 | 最慢 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 两组 + 两块 | 0.875 | 9.262 | 3.325 | 13.986 | 13.925 | 14.710 |
| 五组 + 四块 | 1.045 | 9.029 | 3.001 | 13.673 | 13.097 | 17.903 |

- **去噪收益稳定**。20 对全部更快，平均省 233 ms，按样本配对重采样的 95% 区间为 214–247 ms。rank 0 CUDA Event 记录的高噪两步由 3429、2417 降至 3373、2365 ms，低噪两步由 1807、1602 降至 1755、1527 ms。10 个最终 latent 逐元素完全相同。不能将第 20 层收益直接乘以 40。
- **端到端受长尾影响**。16 对更快，首轮均值 14.210 秒，第二轮 13.136 秒。首轮 03–06 连续四条偏慢，最慢的 05 中条件图编码和解码写出分别为 1.999 秒、5.437 秒，第二轮 05 为 0.841 秒、2.760 秒。没有同期系统跟踪，无法把这一波长尾归因于编码器或外部负载。所有 20 次计时均保留。按样本配对、同一输入两轮一起重采样 10,000 次，端到端平均节省 0.314 秒，95% 区间约 −0.23 至 0.77 秒，含零。相同方法估算解码与写出节省 46–555 ms。两次启动之间的系统偏差不包含在内。
- 正式请求峰值 allocated 从 25,709 到 25,698 MiB，reserved 从 28,708 到 28,886 MiB。按同一批次的四步稠密 FP8 均值 25.646 秒计算，端到端加速 **1.876×**。2× 要求均值降到 12.823 秒，仍差 0.850 秒。

**精度变化**

[视频逐条对比](../vae/depthgroup01_quality.csv)中，两组版和五组版各自相对稠密 FP8 的 LPIPS 均值为 0.10996 和 0.10995，latent MSE 均为 0.070742。两版 MP4 互相比较，PSNR 为 37.31 dB、亮度 SSIM 为 0.97380、LPIPS 为 0.02332。对稠密参考的距离接近并不意味着两版像素相同。

[同一 latent 送入两种解码器](../vae/rgb24_depth4.csv)，四块残差卷积用 FP16 对比全 FP32 解码，压缩前平均 1.022% 的 RGB24 字节变化，平均 PSNR 68.50 dB、亮度 SSIM 0.999976、LPIPS 0.0000247。只把最后两块改成 FP16 时为 0.559%、70.93 dB、0.999984、0.0000167。扩大范围会增加误差，保留为显式选项。

**为什么优先测五组**

每卡十个头，分两组时要等五个头的 Q/K/V 到齐才开始第一组 Attention。分五组只等两个头。分到十组后，每组只有一个头，矩阵乘法的并行度和调度成本开始影响结果。实测第一步稠密核从五组改成十组反而慢了 4 毫秒。各组保留原头号和对应的选块预算。

[第 20 层四卡实测](groups.csv)使用 i2v-07 四步真实 Q/K/V，含打包、两次方向的交换、注意力和输出还原。逐次取四卡最大耗时，再取中位数，单位毫秒。每次回放都按四卡最大绝对误差为零核对输出。

| 交换格式及分组 | 高噪 1 | 高噪 2 | 低噪 3 | 低噪 4 |
| --- | ---: | ---: | ---: | ---: |
| BF16 两组 | 63.976 | 42.009 | 27.011 | 22.153 |
| BF16 五组 | 60.388 | 40.164 | 24.955 | 20.059 |
| BF16 十组 | 64.384 | 39.754 | 24.954 | 19.206 |
| 低比特两组 | — | 42.262 | 26.881 | 21.821 |
| 低比特五组 | — | 40.953 | 26.804 | 21.830 |

BF16 三种分组在同一进程内轮换 15 轮，调用 SGLang 的分组实现。五组对两组在 60 对计时中全部更快。低比特单独轮换 12 轮，原型先完成边界交换、全局统计、全头量化和打包，再分组发送 INT8 Q/K、FP8 V、scale 与块均值。第一步走稠密 FP8，未用此原型。低比特与 BF16 五组是独立进程的结果，尚未证明低比特能在当前实现上额外提速。

**解码误差**

两组通信版的 i2v-07 trace 显示，GPU 0 上解码器的 up_blocks[1] 核累计约 822 ms，超过已经使用局部 FP16 的 up_blocks[2] 和 [3]。固定 05、07、10 三条 latent，分别将最后 2、3、4 个上采样块的残差卷积改用 FP16。归一化、历史帧、残差相加保留 FP32。[原始浮点 RGB 对照](../vae/depth_shared.csv)中，与 FP32 的平均 MSE 依次为 2.54×10⁻⁹、1.03×10⁻⁸、1.29×10⁻⁸。期间有其他 GPU 工作负载加入，耗时不用于判断收益。编码前 RGB24、最终 MP4 和整网峰值以本文开头的全量测试为准。

**分开看视频后段的偏差**

已有[逐帧结果](../nvfp4/temporal.csv)中，排除 NVFP4 激活校准使用的 01、03、07，剩余 7 条按帧段计算相对四步稠密 FP8 视频的平均 LPIPS。第 0 帧单列，后续每 20 帧一段。

| 配置 | 第 0 帧 | 第 1–20 帧 | 第 61–80 帧 | 全部帧 |
| --- | ---: | ---: | ---: | ---: |
| FP8 稀疏 | 0.0413 | 0.0560 | 0.0720 | 0.0644 |
| 双 NVFP4 常驻 | 0.0513 | 0.0805 | 0.1559 | 0.1237 |
| 双 NVFP4 加两组通信和局部 FP16 解码 | 0.0511 | 0.0806 | 0.1558 | 0.1238 |

最后 20 帧，两套稀疏配置之间相对参考的差距达到 0.084。它在引入分组与 FP16 解码前已经出现。该差值衡量与同种子参考视频的偏离，不能直接判定闪烁程度，也不能据此判断高噪或低噪专家谁更敏感。

**修复预取之前，高噪和低噪分别恢复 FP8 的效果**

05 和 10 是偏差较大的样本，07 参加过校准。这里只用三条排查原因，不外推到十条。各版保留相同的稀疏预算和 FP32 解码，按样本 ID 与稠密 FP8 比较。混合配置切换的是 DiT Linear 权重精度。Q/K 会随之变化，实际选中的块也可能变化。

| 高噪 / 低噪 | 三条平均 LPIPS ↓ | 末 20 帧 LPIPS ↓ | 首帧对输入图 LPIPS ↓ | 首轮 latent MSE ↓ | 重复生成 MP4 完全一致 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP8 / FP8 | 0.08041 | 0.09278 | 0.08705 | 0.02865 | 3/3 |
| NVFP4 / NVFP4 | 0.16651 | 0.22259 | 0.09826 | 0.12119 | 3/3 |
| FP8 / NVFP4 第一轮 | 0.12429 | 0.16277 | 0.09586 | 0.07224 | 1/3 |
| FP8 / NVFP4 第二轮 | 0.14058 | 0.18743 | 0.09601 | 未采集 | 同上 |
| NVFP4 / FP8 | 0.16575 | 0.22287 | 0.08949 | 0.12375 | 3/3 |

- **只恢复低噪 FP8**，首帧更接近输入图，视频后段的偏差基本不变。无法靠它解决后半段偏差。
- **只恢复高噪 FP8**，两轮整体偏差均有收窄，但没有通过复现检查。相同 seed 42 下，05 和 10 两轮视频彼此的 PSNR 分别只有 17.45 和 17.13 dB，07 逐字节一致。不能挑首轮作为最终成绩。两轮的区别包括是否请求去噪轨迹，只有第一轮保存了最终 latent。下文在两轮都保存轨迹的条件下定位了最早的差异。
- [逐视频指标](../nvfp4/mixed_quality.csv)保留全部重复结果。对照组来自 headfixed01 和 nvformal01，含参考轮和两次计时。混合组各跑两轮。[逐卡记录](../nvfp4/mixed_dispatch.csv)覆盖两组共 192 次分卡前向，均核对了时间步、专家、量化方法、权重 dtype 和有效调用。每个专家首步有 400 个 Linear 参与，复用文本 K/V 后为 320 个。

**为什么混合精度只报告画质**

高噪 FP8 的首次尝试 mixh01 在初始化失败。原先按模型配置目录的权重大小排序，先载入了低噪 NVFP4，再为在线量化加载高噪 BF16 原件。现在有显式权重路径时先按实际文件大小排序，找不到时仍按原目录估算，未改组件配置路径。加载顺序单测 6 项通过。

低噪 FP8 的 mixl02 能同时常驻两个专家并执行完四步，但 VAE 解码的空间并行卷积申请 330 MiB 时显存不足。两次失败处在不同位置。mixh03 和 mixl03 改为让 FP8 专家按组件换入换出，NVFP4 专家保持常驻，未降低 VAE 精度。两组四卡日志中分别有 713 和 24 条分配器映射失败警告，均完成推理。当时缺少单独改变预取时机的对照，后续结果见下文。加载排序和卸载策略一起变化，也不能据此断定只改排序就能让高噪 FP8 双专家常驻通过。两组均有诊断插桩，不参与 13.673 秒的性能比较。

在容器的 benchmark/wan22_i2v 下复测。默认校验在视频不能复现时返回失败。只为留存失败记录时附加 `--report-only`。

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
WAN_MIXED_OFFLOAD_FP8=1 bash nvfp4/run.sh mixed high8_new high-fp8
WAN_MIXED_OFFLOAD_FP8=1 bash nvfp4/run.sh mixed low8_new low-fp8
bash stage1/run.sh quality-all mixed_q_new dense01 high8_new low8_new
PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES="" python nvfp4/mixed_results.py mixed_q_new high8_new low8_new --root /exp/stage1 --out /exp/stage1/mixed_q_new
```

**高噪 FP8 重复生成偏差的定位与修正**

相同权重、输入、seed 42 和 Ulysses 4，按 05、10、05、10 连续生成，四次都保存轨迹。[逐卡比对](../nvfp4/condition_before.csv)显示，两条样本最早在 DiT 的图像条件输入发生变化。首步输入的前 16 通道是噪声，后 20 通道是图像条件。两轮文本和噪声完全相同，四张卡的图像条件都变了，第一步速度预测随之变化。旧版四个 MP4 的 SHA-256 与 mixh03 的对应文件逐个一致。无需改变轨迹返回方式就能复现。

**为何高噪 FP8 会影响条件图编码**　此前 T5 释放后，组件管理器向后查找下一个显存占用大的组件。它会跳过图像 VAE，提前把 13.54 GiB 的高噪 FP8 专家搬到 GPU。此时低噪 NVFP4 专家已常驻，又要为 VAE 卷积申请空间。我们只改变预取时机，比较相同四个请求。

| 运行 | 预取时机 | 四卡分配警告合计 | 同样本复现 |
| --- | --- | ---: | ---: |
| signal01 旧版 | 图像编码前 | 505 | 0/2 |
| signal02 对照 | 关闭高噪预取，使用时才加载 | 16 | 2/2 |
| signal03 框架修复 | 图像编码用完 VAE 后 | 20 | 2/2 |

[两次独立启动的逐卡记录](../nvfp4/condition_fixed.csv)中，后两组的图像条件、四步 DiT 输入和速度输出、最终 FP32 latent 及 MP4 全部一致。CSV 的空白代表相同，数字代表出现差异的 GPU 编号。[请求记录](../nvfp4/condition_runs.csv)统计分配器映射失败的日志条数，包含重试。框架版的预取可以计入编码阶段结束时间。信号采集会同步 GPU，因此这些请求不用于推算生产加速比。

[Wan I2V 流水线](../../../../python/sglang/multimodal_gen/runtime/pipelines/wan_i2v_pipeline.py)只在 A14B、高噪整组件卸载且低噪常驻时，把[条件图 VAE](../../../../python/sglang/multimodal_gen/runtime/pipelines_core/stages/image_encoding.py)声明为显存密集组件。这样[驻留管理器](../../../../python/sglang/multimodal_gen/runtime/managers/memory_managers/component_manager.py)会先处理图像编码，再预取高噪权重。双 NVFP4 常驻路径不触发。实验支持预取时机影响条件编码的复现性，未逐核证明 cuDNN 切换了哪种算法。

**去掉诊断插桩后能否复现**

mixh04 沿用 mixh03 的启动参数和 05、10、07 顺序，改回普通推理入口，关闭逐步计时和张量采集。首轮保存轨迹，第二轮只写视频。[逐条画质](../nvfp4/condition_quality.csv)以四步稠密 FP8 为参考，LPIPS 越小表示越接近该参考。

| 样本 | 旧版首轮 / 次轮 LPIPS | 修复后两轮 LPIPS | 两轮 MP4 |
| --- | ---: | ---: | --- |
| 05 | 0.1304 / 0.1739 | 0.1304 | 相同 |
| 10 | 0.1331 / 0.1384 | 0.0694 | 相同 |
| 07 | 0.1094 / 0.1094 | 0.0687 | 相同 |

05、10 的四份视频也与 signal02 和 signal03 一致。07 在修复前后均可复现，但像素发生变化。三条平均 LPIPS 为 0.08949，最后 20 帧为 0.10386，首轮 latent MSE 为 0.03244。上表中的旧版混合精度误差混入了条件编码差异，不能据此估算高噪专家量化单独造成的损失。只覆盖两个曾失败的输入和一个校准输入，不代表十条总体结果。

去掉参考轮后，三条请求均值 22.026 秒，条件图编码 2.970 秒、去噪 12.085 秒、解码与写出 6.282 秒，含高噪权重换入换出，未启用前缀复用、五组通信或低精度解码。六次请求仍有 31 条映射失败警告。该配置保留为精度对照。十条双 NVFP4 性能基准仍为 13.673 秒。

以下命令在同一容器的 benchmark/wan22_i2v 下运行。前两组的诊断工具会在任一步结果变化时返回非零状态，第三组用于去掉插桩后复测。signal01 记录自调度修复前。

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True WAN_MIXED_OFFLOAD_FP8=1
WAN_MIXED_SIGNALS=1 WAN_MIXED_DELAY_HIGH=1 bash nvfp4/run.sh mixed defer_new high-fp8 i2v-05,i2v-10
WAN_MIXED_SIGNALS=1 bash nvfp4/run.sh mixed fixed_new high-fp8 i2v-05,i2v-10
CUDA_VISIBLE_DEVICES="" python nvfp4/signals.py /exp/stage1/{defer_new,fixed_new} --require-same --out /exp/stage1/fixed_new/paired.csv
WAN_MIXED_PLAIN=1 bash nvfp4/run.sh mixed plain_new high-fp8
bash stage1/run.sh quality-all plain_q_new dense01 plain_new
```

**复现与验收**

在 wan22-i2v 容器的 `/sgl-workspace/sglang/benchmark/wan22_i2v` 中执行。下列名称用于新一轮，采集与回放分别加锁。历史 uspdata01 的采集在 16 个张量文件写完后返回了 127，原因见[采集说明](../vae/notes.md)。此次回放已比对选块配置和原版视频，并对每次计算的输出进行校验。

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
bash nvfp4/run.sh capture-usp capture_new
bash ulysses/run.sh capture_new lowbit_new --lowbit --steps 1 2 3 --repeat 12
bash ulysses/run.sh capture_new heads_new --sweep --steps 0 1 2 3 --repeat 15
python ulysses/summarize.py /exp/stage1/heads_new/replay_new.csv /exp/stage1/{lowbit_new,heads_new}
bash vae/run.sh depth depth_new
WAN_DECODE_DEPTH=4 bash vae/run.sh rgb24 rgb_new
SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=5 WAN_DECODE_DEPTH=4 bash nvfp4/run.sh late tuned_new
python vae/verify.py /exp/stage1/{group01,tuned_new} /exp/stage1/tuned_new/paired.csv --retune
bash stage1/run.sh quality tuned_new_q dense01 tuned_new
```

对照组与候选组应使用相同的 10 条输入、种子、时间步和模型权重。分组变化不能改变任何最终 latent。单独测试分组时不设置 WAN_DECODE_DEPTH，此时 MP4 也必须逐字节一致。保留全部 20 次计时，按条件编码、各专家两步、解码与写出、端到端拆分比较。
