# SGLang Wan2.2 代码走读｜从两个权重目录到一段视频

读一次 Wan2.2 T2V A14B 的生成，先分清三件事。**DiT 不生成像素，它预测怎样更新带噪的视频 latent。每个去噪步只用一个专家，同一个专家分别读正、负文本做 CFG。接过上一阶段 latent 的是下一个去噪步，最后才由 VAE 把 latent 变回 RGB。**

本文对照 `sglang-wan2.2` 当前 checkout（`168f85b3a1`）。链接从 VS Code 打开的 `/workspace/sglang-wan2.2` 出发。用 `B=1`、`9 帧`、`832×480` 的 T2V 请求贯穿全文，形状都写**切分前的逻辑形状**。I2V 只看参考图从哪里进入。

## 1. 加载模型｜谁决定要读两套 DiT 权重？

**第一跳｜权重根目录 → SGLang 原生 pipeline。** [pipelines_core/__init__.py:69](python/sglang/multimodal_gen/runtime/pipelines_core/__init__.py#L69) 先根据模型信息确定 pipeline 类，[:80](python/sglang/multimodal_gen/runtime/pipelines_core/__init__.py#L80) 实例化。T2V 权重根目录下的 `model_index.json` 声明 `WanPipeline`，列出 `tokenizer`、`text_encoder`、`transformer`、`transformer_2`、`vae`、`scheduler`。看到组件名字里有 `diffusers` 不代表整个请求交给 Diffusers 执行，沿 [:80](python/sglang/multimodal_gen/runtime/pipelines_core/__init__.py#L80) 进入的是 SGLang 的 [wan_pipeline.py:27](python/sglang/multimodal_gen/runtime/pipelines/wan_pipeline.py#L27)。

**第二跳｜model_index.json → 组件目录。** [composed_pipeline_base.py:480](python/sglang/multimodal_gen/runtime/pipelines_core/composed_pipeline_base.py#L480) 读取根配置。你会看到 [wan_pipeline.py:34](python/sglang/multimodal_gen/runtime/pipelines/wan_pipeline.py#L34) 的基础模块清单只有 `transformer`，第二套权重是在 [composed_pipeline_base.py:506](python/sglang/multimodal_gen/runtime/pipelines_core/composed_pipeline_base.py#L506) 读取 `boundary_ratio` 后，于 [:533](python/sglang/multimodal_gen/runtime/pipelines_core/composed_pipeline_base.py#L533) 把 `transformer_2` 追加到加载清单。`boundary_ratio` 的意思是**用哪个噪声等级分开两个专家**，不是给两套权重加权。[:647](python/sglang/multimodal_gen/runtime/pipelines_core/composed_pipeline_base.py#L647) 把组件名解析成子目录，[:694](python/sglang/multimodal_gen/runtime/pipelines_core/composed_pipeline_base.py#L694) 调相应 loader。

| 本地 T2V 权重目录下的组件 | 在这次生成中负责什么 |
| --- | --- |
| `tokenizer/`、`text_encoder/` | tokenizer 把提示词变成 ID，UMT5 把 ID 变成文本向量，供每步 DiT 使用 |
| `transformer/`、`transformer_2/` | 同一种 40 层 DiT 架构，两套参数。前者处理高噪声，后者处理低噪声 |
| `vae/` | T2V 不编码输入视频，只在最后解码。见 [wan.py:133](python/sglang/multimodal_gen/configs/pipeline_configs/wan.py#L133) |
| `scheduler/` | 声明调度器组件。`WanPipeline` 初始化时会设置实际使用的 `FlowUniPCMultistepScheduler` |

**第三跳｜两个子目录 → 两个模型实例。** [transformer_loader.py:281](python/sglang/multimodal_gen/runtime/loader/component_loaders/transformer_loader.py#L281) 找权重文件，[:302](python/sglang/multimodal_gen/runtime/loader/component_loaders/transformer_loader.py#L302) 用组件配置更新网络结构，[:313](python/sglang/multimodal_gen/runtime/loader/component_loaders/transformer_loader.py#L313) 把 `WanTransformer3DModel` 解析成注册的模型类。[:586](python/sglang/multimodal_gen/runtime/loader/component_loaders/transformer_loader.py#L586) 把模型类、初始化参数和这一组件的 safetensors 一起交给加载器。两个组件分别走这条路径，最后进入同一个去噪 stage。看 [composed_pipeline_base.py:921](python/sglang/multimodal_gen/runtime/pipelines_core/composed_pipeline_base.py#L921) 的 `transformer` 和 `transformer_2` 参数即可确认。

**最后组装。** [wan_pipeline.py:44](python/sglang/multimodal_gen/runtime/pipelines/wan_pipeline.py#L44) 用 SGLang pipeline 配置的 `flow_shift` 新建调度器，本地 T2V A14B 对应的是 [wan.py:308](python/sglang/multimodal_gen/configs/pipeline_configs/wan.py#L308) 的 `12.0`。[:48](python/sglang/multimodal_gen/runtime/pipelines/wan_pipeline.py#L48) 把实际生成顺序连起来。重点只跟文本编码、噪声初始化、时间表、去噪和解码。

## 2. 第一个去噪步之前｜三个输入怎么来的？

### 2.1 文本是每一步读的条件，不是视频序列的一部分

从 [text_encoding.py:338](python/sglang/multimodal_gen/runtime/pipelines_core/stages/text_encoding.py#L338) 看 `prompt` 和 CFG 开启时的 `negative_prompt`。它们分别过 tokenizer 和 UMT5，结果进入 `batch.prompt_embeds` 与 `batch.negative_prompt_embeds`。[wan.py:55](python/sglang/multimodal_gen/configs/pipeline_configs/wan.py#L55) 取最后一层 hidden state，按 tokenizer 的 attention mask 取有效位置，再补齐到文本长度。默认每个分支是 `[1, 512, 4096]`，三轴分别是样本、文本位置、UMT5 特征。两份结果各编码一次，后面每步重复使用，不在每一步重新跑 T5。

### 2.2 T2V 不从空白 RGB 帧开始，而从一块随机 latent 开始

[latent_preparation.py:361](python/sglang/multimodal_gen/runtime/pipelines_core/stages/latent_preparation.py#L361) 把目标帧数换成 VAE 时间轴长度 `(9-1)//4+1 = 3`。空间按 8 倍压缩，`480//8=60`、`832//8=104`。[base.py:440](python/sglang/multimodal_gen/configs/pipeline_configs/base.py#L440) 组装 `[B,C,T,H,W]`，T2V 的 `C=16`。因此 [latent_preparation.py:172](python/sglang/multimodal_gen/runtime/pipelines_core/stages/latent_preparation.py#L172) 采的是一块 `[1,16,3,60,104]` 的高斯噪声。`latent[0,:,1,2,3]` 是某个压缩后时空位置上的 16 个特征，不是某一帧的 RGB。`--seed` 控制初始随机数，[第 205 行](python/sglang/multimodal_gen/runtime/pipelines_core/stages/latent_preparation.py#L205) 把结果存进 `batch.latents`。

### 2.3 时间表是 scheduler 造出来的，不是循环编号

[timestep_preparation.py:158](python/sglang/multimodal_gen/runtime/pipelines_core/stages/timestep_preparation.py#L158) 用请求的推理步数调用 `set_timesteps`。在 [scheduling_flow_unipc_multistep.py:175](python/sglang/multimodal_gen/runtime/models/schedulers/scheduling_flow_unipc_multistep.py#L175) 看两步转换。先构造本次用到的 `sigma` 序列，`sigma` 表示连续噪声等级。再按配置 shift 非线性调整，把每步的 `sigma×1000` 转为模型收到的 `timestep`。因此 `i=0,1,2,3` 是循环下标，`t` 才是 DiT 收到的噪声等级标记，也是切换专家的依据。

## 3. 一次去噪迭代｜选专家 → 预测两次 → 更新一次

从 [denoising.py:2064](python/sglang/multimodal_gen/runtime/pipelines_core/stages/denoising.py#L2064) 进入循环。如果你从 Wan 的 progressive stage 跟进来，普通 `fullres` 请求在 [progressive_resolution/wan.py:91](python/sglang/multimodal_gen/runtime/pipelines_core/stages/progressive_resolution/wan.py#L91) 走父类路径。

1. **读当前 `t`，选模型。** [denoising.py:1210](python/sglang/multimodal_gen/runtime/pipelines_core/stages/denoising.py#L1210) 算出边界 `0.875×1000=875`，[:1555](python/sglang/multimodal_gen/runtime/pipelines_core/stages/denoising.py#L1555) 取本步标量 `t`。在 [:1936](python/sglang/multimodal_gen/runtime/pipelines_core/stages/denoising.py#L1936)，`t >= 875` 选 `transformer` 和 `guidance_scale`，`t < 875` 选 `transformer_2` 和 `guidance_scale_2`。例如 `t=900` 用高噪声专家，`t=800` 用低噪声专家。这里既不按视频 token 路由，也不代表前 87.5% 的推理步跑高噪声模型。
2. **用同一个专家预测正、负两份结果。** [:1630](python/sglang/multimodal_gen/runtime/pipelines_core/stages/denoising.py#L1630) 准备当前 latent，[:1657](python/sglang/multimodal_gen/runtime/pipelines_core/stages/denoising.py#L1657) 进入 CFG，[:2507](python/sglang/multimodal_gen/runtime/pipelines_core/stages/denoising.py#L2507) 是常规路径真正调用 `current_model` 的位置。对同一份 `x_t` 和同一个 `t`，正分支读正提示词向量，负分支读负提示词向量，两份预测都是 `[1,16,3,60,104]`。这两次前向不是两专家各跑一次。
3. **合并预测，推进一次 latent。** 开 CFG 并行时，[denoising.py:2287](python/sglang/multimodal_gen/runtime/pipelines_core/stages/denoising.py#L2287) 跳到 [cfg_parallel_utils.py:153](python/sglang/multimodal_gen/runtime/distributed/cfg_parallel_utils.py#L153)。两支分别算 `s×pos` 和 `(1-s)×neg`，[:162](python/sglang/multimodal_gen/runtime/distributed/cfg_parallel_utils.py#L162) 做 all-reduce 求和，等价于 `neg+s×(pos-neg)`。这里 `s` 是本步专家对应的 guidance scale。随后 [denoising.py:1678](python/sglang/multimodal_gen/runtime/pipelines_core/stages/denoising.py#L1678) 把合并结果、`t` 和原 `x_t` 交给 `scheduler.step()`，[:1687](python/sglang/multimodal_gen/runtime/pipelines_core/stages/denoising.py#L1687) 写回下一步的 latent。

**模型预测和更新后的 latent 形状相同，但不是同一个量。** 代码里叫 `noise_pred`，Wan 的 FlowUniPC 按 `flow_prediction` 解释它。见 [scheduling_flow_unipc_multistep.py:263](python/sglang/multimodal_gen/runtime/models/schedulers/scheduling_flow_unipc_multistep.py#L263)，`sample - sigma_t * model_output` 得到的是对干净 latent 的估计，[:618](python/sglang/multimodal_gen/runtime/models/schedulers/scheduling_flow_unipc_multistep.py#L618) 起的 corrector/predictor 再结合调度和历史推进实际样本。换到低噪声专家时，延续的仍是同一条 latent 轨迹。

## 4. 进一次 DiT forward｜视频网格如何变成 token，再拼回去？

### 4.1 Patchify 不是把每个位置直接送进 Attention

[wanvideo.py:1625](python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py#L1625) 读入 `[B,C,T,H,W]`。[:1658](python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py#L1658) 调用 patch embedding，跳 [visual_embedding.py:87](python/sglang/multimodal_gen/runtime/layers/visual_embedding.py#L87) 看本例实际走的整除分支。

- [:92](python/sglang/multimodal_gen/runtime/layers/visual_embedding.py#L92) 按 `(1,2,2)` 切 patch。一个 patch 取同一 latent 时间层的 `2×2` 相邻位置，每位置有 16 个通道，因此有 `64` 个输入值。
- [:93](python/sglang/multimodal_gen/runtime/layers/visual_embedding.py#L93) 把网格坐标移到左侧，把 patch 内的 C/T/H/W 挪到右侧。[:94](python/sglang/multimodal_gen/runtime/layers/visual_embedding.py#L94) 将网格 `[3,30,52]` 展平为 4680 个 token，得到 `[1,4680,64]`。
- [:96](python/sglang/multimodal_gen/runtime/layers/visual_embedding.py#L96) 将 Conv3d 的核展平后做线性投影。每个 patch 的 64 个值变成一个 `5120=40×128` 维向量，得到 `[1,4680,5120]`。注意力序列长度 `S` 是 **4680 个视频 patch**，不是 9 帧，也不是 9 帧的像素数。

序列切分路径在 [wanvideo.py:1680](python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py#L1680) 传入本 rank 的范围，跳到 [mrope.py:354](python/sglang/multimodal_gen/runtime/layers/rotary_embedding/mrope.py#L354) 从扁平 token 下标反推三轴位置。宽度下标走得最快，`i=(t×30+h)×52+w`，所以 patch `(1,2,3)` 对应 `i=1667`。`T/H/W` 是 patch 网格的坐标，不是扩散 timestep，也不是文本位置。

### 4.2 一个 block 里，视频向谁取信息？

[wanvideo.py:1700](python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py#L1700) 准备两类条件。时间条件告诉网络当前噪声等级，用于 block 的调制。文本投影把 UMT5 向量映射到 DiT 的隐藏维度，仍是独立的一条文本序列。随后的 [40 层循环](python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py#L1812) 每层分别做下面两类注意力。

| 代码入口 | Q 从哪里来 | K/V 从哪里来 | 作用 |
| --- | --- | --- | --- |
| [wanvideo.py:1058](python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py#L1058) → [:1117](python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py#L1117) | 视频 token | 视频 token | 在给 Q/K 加 3D RoPE 后做 self-attention，让不同时间和空间位置交换信息 |
| [wanvideo.py:928](python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py#L928) → [:952](python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py#L952) | 视频 token | 文本条件 | cross-attention，让每个视频位置读取提示词，再过 FFN |

本例的 self-attention 逻辑上每个 head 是 `4680×4680` 的位置关系，cross-attention 是视频位置对 `512` 个文本位置的关系。**文本没有拼到那 4680 个视频 token 里面。** 读性能 trace 时，不要把两类 attention 的序列长度混为一谈。

### 4.3 输出的每个 token 是一个 patch 的预测，不是一个像素

[wanvideo.py:1829](python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py#L1829) 在对应序列切分路径上先汇集 token。进入 [:1841](python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py#L1841) 的 unpatchify 后，[:1862](python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py#L1862) 把每个 token 的 5120 维投影成 `16×1×2×2=64` 个值。接下来的 reshape 和 permute 先把 4680 个 token 放回 `3×30×52` 网格，再把每块的 `1×2×2` 展到 T/H/W，回到 `[1,16,3,60,104]`。这正是 `scheduler.step()` 能对整块 latent 做更新所需的形状。

## 5. 去噪结束｜最终 latent 怎样成为 MP4？

[denoising.py:1791](python/sglang/multimodal_gen/runtime/pipelines_core/stages/denoising.py#L1791) 把最终 latent 交还给 `batch`。[decoding.py:431](python/sglang/multimodal_gen/runtime/pipelines_core/stages/decoding.py#L431) 取它进入解码，[:282](python/sglang/multimodal_gen/runtime/pipelines_core/stages/decoding.py#L282) 用 VAE 的 scale/shift 把 DiT 的 latent 变回 VAE 解码输入的数值尺度，[:319](python/sglang/multimodal_gen/runtime/pipelines_core/stages/decoding.py#L319) 调解码函数。Wan VAE 的实现入口在 [wanvae.py:1830](python/sglang/multimodal_gen/runtime/models/vaes/wanvae.py#L1830)。在本例里，3 个 latent 时间位置还原成 `1+(3-1)×4=9` 帧，`60×104` 的 latent 网格还原到 `480×832` 像素。最终 RGB 的逻辑形状是 `[1,3,9,480,832]`，[:105](python/sglang/multimodal_gen/runtime/pipelines_core/stages/decoding.py#L105) 将像素映射并裁剪到 `[0,1]`。

到这里还是帧张量。传入 `--save-output` 后，写盘使用 `save_outputs()`。若 worker 已经保存，生成器直接收取文件路径。若收到帧张量，[diffusion_generator.py:406](python/sglang/multimodal_gen/runtime/entrypoints/diffusion_generator.py#L406) 也会调用 `save_outputs`，[utils.py:1392](python/sglang/multimodal_gen/runtime/entrypoints/utils.py#L1392) 是视频分支，尝试直接写视频或走 [:1420](python/sglang/multimodal_gen/runtime/entrypoints/utils.py#L1420) 的后处理写盘。帧率用于播放和封装，不是去噪步数。

## 6. I2V 的差别｜参考图不是附加的文本 token

[wan_i2v_pipeline.py:39](python/sglang/multimodal_gen/runtime/pipelines/wan_i2v_pipeline.py#L39) 换成 TI2V stages。当前 A14B I2V 权重的 `image_encoder` 和 `image_processor` 都是 `null`，所以 [composed_pipeline_base.py:1082](python/sglang/multimodal_gen/runtime/pipelines_core/composed_pipeline_base.py#L1082) 不加独立图像特征编码阶段。参考图走 [:1094](python/sglang/multimodal_gen/runtime/pipelines_core/composed_pipeline_base.py#L1094) 注册的 **VAE 图像条件分支**。

1. [image_encoding.py:952](python/sglang/multimodal_gen/runtime/pipelines_core/stages/image_encoding.py#L952) 给图片加时间轴，[:958](python/sglang/multimodal_gen/runtime/pipelines_core/stages/image_encoding.py#L958) 在后面补零帧。本例得到 `[1,3,9,480,832]`，只第 0 帧是参考图。[:990](python/sglang/multimodal_gen/runtime/pipelines_core/stages/image_encoding.py#L990) 经 VAE 编码得到 16 通道的时空 latent，再按 pipeline 规则归一化。
2. [base.py:400](python/sglang/multimodal_gen/configs/pipeline_configs/base.py#L400) 造一条首帧为 1、其余帧为 0 的时间 mask。[:403](python/sglang/multimodal_gen/configs/pipeline_configs/base.py#L403) 把首帧的 1 重复 4 次，再接后面 8 个 0，得到 12 个时间位置。[:411](python/sglang/multimodal_gen/configs/pipeline_configs/base.py#L411) 以 4 个位置为一组并移到通道轴，成为 `[1,4,3,60,104]`，第一个 latent 时间位置的 4 个 mask 通道为 1，后两个为 0。[:420](python/sglang/multimodal_gen/configs/pipeline_configs/base.py#L420) 与 16 通道 VAE latent 在通道轴拼接，得到 `[1,20,3,60,104]` 的 `batch.image_latent`。
3. [denoising.py:1631](python/sglang/multimodal_gen/runtime/pipelines_core/stages/denoising.py#L1631) 在 **通道轴** 拼接 `16` 通道待生成 latent 和 `20` 通道图像条件，DiT 输入变成 `[1,36,3,60,104]`。参考条件每步都读，但模型只输出 `16` 通道预测供 scheduler 更新，不会把图像条件也当成生成结果。I2V 的专家边界由 [wan.py:328](python/sglang/multimodal_gen/configs/pipeline_configs/wan.py#L328) 配成 `0.900`。

## 7. 在 kevin2 跑一次最小样例

四卡空闲时，在 kevin2 运行下面的命令。沿用现有 `sglang-wan22-debug` 容器和挂载，不用重新下载权重。`--ulysses-degree 2` 把同一 CFG 分支的 DiT attention 放进两卡序列并行，`--enable-cfg-parallel` 把正、负两支并行起来。`4 步 / 9 帧` 是读代码、看断点的短路径，不是画质或性能基线。

```bash
docker exec \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  sglang-wan22-debug uv run --no-project --active sglang generate \
  --model-path /models/Wan2.2-T2V-A14B-Diffusers \
  --num-gpus 4 --ulysses-degree 2 --enable-cfg-parallel \
  --text-encoder-cpu-offload --pin-cpu-memory \
  --width 832 --height 480 --num-frames 9 --num-inference-steps 4 --seed 42 \
  --prompt 'A red kite sways in the wind above a grassy hill.' \
  --save-output --output-path /tmp/wan22-walkthrough --output-file-name t2v.mp4
```

这个命令的产物在容器的 `/tmp/wan22-walkthrough/t2v.mp4`。第一趟建议只观察四处，沿数据变形跟到底。

| 断点 | 观察什么 |
| --- | --- |
| [transformer_loader.py:586](python/sglang/multimodal_gen/runtime/loader/component_loaders/transformer_loader.py#L586) | `component_name` 和 `safetensors_list` 分别指到哪一个专家 |
| [denoising.py:1936](python/sglang/multimodal_gen/runtime/pipelines_core/stages/denoising.py#L1936) | 本步 `t_int`、`boundary_timestep` 和所选模型 |
| [wanvideo.py:1658](python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py#L1658) | `hidden_states` 从噪声网格变成 patch token，从这行前后看形状变化 |
| [denoising.py:1687](python/sglang/multimodal_gen/runtime/pipelines_core/stages/denoising.py#L1687) | CFG 后只写回一次 latent，下一步会读这一份 |

断点停住单个 rank 时，其他 rank 可能在 collective 等它。想看真实耗时则关断点，直接用 [denoising.py:2079](python/sglang/multimodal_gen/runtime/pipelines_core/stages/denoising.py#L2095) 的 `denoising_loop` 和 [:2100](python/sglang/multimodal_gen/runtime/pipelines_core/stages/denoising.py#L2100) 的单步 NVTX 范围对照 trace。
