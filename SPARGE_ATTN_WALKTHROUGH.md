# SpargeAttn 代码走读

**跟着一个 Q 块，看 SpargeAttn 怎么选 K 块、怎么计算、最后怎么写出结果。** 第一轮筛选发生在逐 token 的 QK 之前，第二轮判断发生在逐 token 的 QK 之后。两次跳过的是不同工作。

在 kevin2 的 VS Code Remote SSH 中，从 `/workspace/sglang-wan2.2` 打开本文。按住 `⌘` 点击源码链接。上游实现位于同级目录 `../SpargeAttn-main`。CUDA 走读以本地源码里的 **SM89、FP32 PV 指令累加入口**为例。有多个模板分支的地方，会标出这个入口实际选了哪一个。

## 1 一次 attention 在算什么

先只看一个样本、一个 head。Q 中的每一行是一个 query token 的向量，K 中的每一行是一个 key token 的向量。`Q @ K.T` 的一行回答「这个 query 和每一个 key 的匹配分数是多少」。这行分数经过 Softmax 得到权重 P，再用 `P @ V` 求 V 的加权和。**K 和 V 共用 token 编号。** 第 5 个 key 决定第 5 个 value 的权重。

全文用一个小例子。Q 有 256 个 token，K/V 也各有 256 个 token，每个向量有 128 个元素。SM89 每块放 128 个 Q token、64 个 K/V token，因此 Q 有两块，K/V 有四块。

| 块 | 原始 token 索引 | 形状 |
| --- | --- | --- |
| Q0、Q1 | `0:128`、`128:256` | 每块 `[128,128]` |
| K0 到 K3 | `0:64`、`64:128`、`128:192`、`192:256` | 每块 `[64,128]` |
| V0 到 V3 | 与 K 块相同 | 每块 `[64,128]` |

例如只看 Q0 对 K3，`[128,128] @ [128,64]` 得到 **128 × 64 的分数块**。第一轮筛选就是提前问，这整块 8192 个分数值不值得算。用一张布尔表 `M` 记录答案，行是 Q 块、列是 K 块。`M[0,3]=1` 表示实际算 Q0 与 K3 的分数。`M[0,2]=0` 表示对 Q0 跳过 K2 和 V2。**M 的每个格子对应的是一对块，不是一个 token。**

## 2 SGLang 如何把输入交给 SpargeAttn

从 [sparge_attn.py 第 147 行](python/sglang/multimodal_gen/runtime/layers/attention/backends/sparge_attn.py#L147) 开始。输入 `query/key/value` 已经是 Q/K/V，各自为 `[B,S,H,D]`。从 `query[b,:,h,:]` 取出一个样本和一个 head，就得到上一节的 `[256,128]` 矩阵。

在 `forward()` 里先区分两类分支：

- **输入不符合接口就报错。** 105–129 行检查 CUDA、统一的 FP16/BF16 类型和设备、四维张量、相同 batch/head/head_dim，以及 K、V 的 token 数一致。
- **输入合法但不适合稀疏 kernel 就回退。** [第 134 行](python/sglang/multimodal_gen/runtime/layers/attention/backends/sparge_attn.py#L134) 检查 Q/K/V 是否同形状，且 Q 至少有 128 个 token。不满足就用 SDPA。比如 Q 是 64 个 token、K/V 都是 128 个，合法，但走这里的回退。

稀疏路径上的 `self._attention_op` 在 [第 96 行](python/sglang/multimodal_gen/runtime/layers/attention/backends/sparge_attn.py#L96) 绑定到了上游函数。第 147 行传 Q/K/V、因果标志、attention scale、布局名 `NHD` 和粗筛比例 `topk`。SGLang 默认传 `topk=0.5`，`simthreshd1`、`cdfthreshd` 和 `pvthreshd` 由上游入口使用默认值。

**跳到 [core.py 第 106 行](../SpargeAttn-main/spas_sage_attn/core.py#L106)。** 106–117 行把 `[B,S,H,D]` 换成 `[B,H,S,D]`，并使张量连续。这样 `q[b,h,64:128,:]` 直接表示这个 head 连续 64 个 token。Q/K 保持或转为 FP16/BF16，V 转为 FP16。这是量化**之前**的输入格式。119 行得到 `km = k.mean(dim=-2, keepdim=True)`，形状 `[B,H,1,D]`，即每个样本、每个 head 的每个通道都有一个跨 token 的均值。后面 Triton 会给同一 head 的每个 K token 减去这同一个向量。对固定的 query，这给所有 key 分数减去同一个常量，理论上不改变完整 Softmax，但会改变低精度量化的数值范围。

第 126/128 行传入块大小。SM90 用 Q64 × K128，本文的 SM89 例子用 Q128 × K64。继续跟第 128 行。

## 3 第一道筛选先决定哪些块对值得精算

**core.py 第 128 行 → [utils.py 第 371 行](../SpargeAttn-main/spas_sage_attn/utils.py#L371)。** `get_block_map_meansim_fuse_quant()` 先用块摘要给 Q 块和 K 块配对打分，填出 `M`。与此同时，它保留每个 token 的向量，并量化为 INT8，供选中后精算。**一个块平均向量只用于筛选，正式 QK 仍使用块里所有 token。**

### 3.1 一个 Triton program 读进什么，写出什么

[第 383 行](../SpargeAttn-main/spas_sage_attn/utils.py#L383) 对整份 Q 调一次函数，第 384 行对整份 K 再调一次。两次分别进入 [第 270 行](../SpargeAttn-main/spas_sage_attn/utils.py#L270)，分配输出缓冲，再以 `(B,H,块数)` 为网格启动 [第 162 行的 Triton kernel](../SpargeAttn-main/spas_sage_attn/utils.py#L162)。

一个 Triton program 是网格里的一个工作单元。**以 K 那次调用的 `(b,h,nb)=(0,0,1)` 为例，它读 `K[0,0,64:128,:]`，也就是 K1 的 64 个 128 维向量。** 它不看 Q，也不与 K0、K2 比分数。它为 K1 生成三样东西：

1. **175–193 行给 K1 做摘要。** 第 178 行算出块起始地址，第 181 行加载本块。K 有 `km`，所以 184–188 行先减均值，Q 那次传 `None` 不减。第 193 行沿 64 个 token 求平均，得到一个 `[128]` 的向量，写到 `pool[0,0,1,:]`。后面比较 Q0 和 K1 时，先拿这个向量代表整块 K1。
2. **194–204 行判断这个摘要是否可信。** 先将 K1 的每个向量归一化，再用 `tl.dot(x, tl.trans(x))` 得到块内的 `[64,64]` 余弦相似度矩阵。取矩阵元素均值，和本 head 的 `simthreshd1` 比较，最后写一个布尔值到 `sim_blocks[0,0,1]`。如果方向分散，即使均值与 Q0 不相似，块内仍可能有个别 token 与 Q0 匹配。后面就让这种块直接保留。
3. **206–214 行给精算准备 INT8 数据。** 用未归一化的 `x_fp32` 计算全块的 `max(abs(x))/127 + eps`，得到一个 scale。再把 K1 的每个元素除以它，按符号加减 0.5 后转 INT8。输出仍是 **64 个 128 维向量**，存回 `k_int8[0,0,64:128,:]`；整个 K1 共用 `k_scale[0,0,1]`。例如 scale 约为 0.02 时，元素 1.10 会近似编码成 55。

用同一次读取生成摘要和量化数据，也意味着**先量化、后决定保留什么**。后面被丢掉的块仍已经做过这次 Q/K 量化。

### 3.2 用摘要填出 M 的一行

从 [utils.py 第 388 行](../SpargeAttn-main/spas_sage_attn/utils.py#L388) 读。把每块变成一个向量后，一个 head 的池化 Q 是 `[2,128]`，池化 K 是 `[4,128]`。相乘得到一个 `[2,4]` 粗分数矩阵。它和 `M` 的行列一一对应，但一个数近似代表整块 token 对。

拿 **Q0 这一行**走一遍：

| 代码位置 | Q0 的四列发生了什么 |
| --- | --- |
| 388–395 行 | 假设粗分数是 `[3,1,0,2]`。K1 的摘要不可信，第 389 行把它的粗分数设为 `-inf`，得到 `[3,-inf,0,2]`。这一步只将 K1 从有效分数竞争中拿出来。若有因果条件，还会屏蔽未来列。 |
| 396–405 行 | Softmax 后降序排序，前三名依次是 K0、K3、K2。当前 `topk=0.5`，四列给出两项排名预算，所以选 K0、K3。代码在分支前已做了全排序和 `cumsum`。CDF 模式使用累计概率的 `searchsorted(..., right=True)` 结果作为数量，当前 SGLang 调用只使用 Top-K 数量。 |
| 407–415 行 | 先将低相似度 K1 那一列置 1。如果 Q1 的摘要也不可信，就将 Q1 的整行置 1。再把 Q0 排名前两列 K0、K3 并入。因果遮罩和可选的首个 K 块 sink 处理在后面。 |

第 410 行跳到 [第 295 行的 wrapper](../SpargeAttn-main/spas_sage_attn/utils.py#L295)，再到 [第 283 行](../SpargeAttn-main/spas_sage_attn/utils.py#L283)。这次一个 program 处理一个 Q 块对应的**整行 M**。它读本行 `num_to_select`，去 `sorted_indices` 读这么多个 K 块列号，再把对应格写成 1。预算为 0 时也取一项。它写的是布尔位置，前面强制保留过的位置仍是 1。

于是布尔表为：

| `M` | K0 | K1 | K2 | K3 |
| --- | --- | --- | --- | --- |
| Q0 | 1 | 1 | 0 | 1 |
| Q1 | 1 | 1 | 1 | 1 |

Q0 的**排名预算是 2，实际留了 3**。这就是 `topk` 与真正执行比例的区别。

### 3.3 返回的块表、计数、INT8 与 scale 如何对上

**utils.py 第 420 行 → [第 76 行](../SpargeAttn-main/spas_sage_attn/utils.py#L76) → [第 55 行](../SpargeAttn-main/spas_sage_attn/utils.py#L55)。** 主核不需要每次扫 M 的所有列。这里为每行先扫一次。当第 `j` 列为 1 时写 `j - prev_block`，并更新 `prev_block` 和计数。Q0 的 `M=[1,1,0,1]` 保留块号 `[0,1,3]`，有效 LUT 前缀就是 `[0,1,2]`。前缀和将它还原回块号。这次调用传 `return_lut=True`，返回的是 LUT、计数、量化 Q/K 与两套 scale。`final_map` 是内部用来生成 LUT 的掩码，在下表留作对照。

| 数据 | 类型与形状 | 固定样本 `b`、head `h` 后的意义 |
| --- | --- | --- |
| `final_map` | bool `[B,H,NqBlocks,NkBlocks]` | M 本身。`[b,h,i,j]` 是 Q 块 `i` 对 K 块 `j` 的保留标志。 |
| `lut` | INT32 `[B,H,NqBlocks,NkBlocks]` | `[b,h,i,:]` 的有效前缀是 K 块号增量。第一个增量从块 0 开始，后续相对上一个已选块。尾部空间预留但不读取。 |
| `valid_block_num` | INT32 `[B,H,NqBlocks]` | `[b,h,i]` 是一个计数，告诉主核读 LUT 前几项。它不携带块编号。 |
| `q_int8`、`k_int8` | INT8 `[B,H,Sq,D]`、`[B,H,Sk,D]` | 保持 token 顺序。块 `i` 的 Q 对应 `q_int8[b,h,i*bq:(i+1)*bq,:]`。K 块 `j` 对应 `k_int8[b,h,j*bk:(j+1)*bk,:]`。`bq/bk` 是 Q/K 每块 token 数。 |
| `q_scale`、`k_scale` | FP32 `[B,H,NqBlocks]`、`[B,H,NkBlocks]` | 第 `i` 个 Q 块乘 `q_scale[b,h,i]`，第 `j` 个 K 块乘 `k_scale[b,h,j]`。它们是量化恢复系数。 |

沿着例子走到 Q0 的第三项增量 `2`，上一块是 K1，于是当前块是 **K3**。取 `q_int8[0,0,0:128,:]` 和 `k_int8[0,0,192:256,:]` 做点积，得到 `[128,64]` 个 INT32 分数。再乘 `q_scale[0,0,0] * k_scale[0,0,3]` 恢复浮点分数的尺度，接上 attention scale。注意查 `k_scale` 用的是**累加后的块号 3**。

这也解释了「稀疏遍历」和「元数据占用」为什么要分别看。按本例的 Q128 × K64 几何，64K 序列会有 512 个 Q 块和 1024 个 K 块。即使最终只留每行的一小部分，`B=1、H=40` 时，按全行宽分配的 INT32 LUT 仍占 `1 × 40 × 512 × 1024 × 4` 字节，也就是 80 MiB。计数缩短的是内核遍历，而这份缓冲的容量由形状决定。

## 4 主核入口如何准备 V 和划分 GPU 工作

### 4.1 V 为什么从 `[B,H,S,D]` 变成 `[B,H,D,S_pad]`

回到 [core.py 第 135 行](../SpargeAttn-main/spas_sage_attn/core.py#L135)。选块完成后的 Q/K 已能算分数，PV 需要以 FP8 格式读 V。143–151 行采用两步：

1. **第 147 行 → [fused.cu 第 193 行](../SpargeAttn-main/csrc/fused/fused.cu#L193)。** 将 token 轴补到 128 的倍数，调换 token 与通道两个轴，写为 `[B,H,D,S_pad]`。在[第 51 行](../SpargeAttn-main/csrc/fused/fused.cu#L51)看块内序号的重排公式。它在每 16 个 token 内调换存储位置，配合 FP8 MMA 读取。这个重排只改变物理地址，K3 和 V3 依然对应原序列的 `192:256`。
2. **第 151 行 → [fused.cu 第 269 行](../SpargeAttn-main/csrc/fused/fused.cu#L269)。** launcher 用 `(head,batch,通道)` 启动 [MeanScaleKernel 第 81 行](../SpargeAttn-main/csrc/fused/fused.cu#L81)。一个线程块负责一个 V 通道，沿 token 轴找绝对值最大值 `amax`。第 157 行存 `amax / scale_max`，这里传入的 `scale_max=2.25`。再把这个通道的值乘倒数并转换为 E4M3。结果 `v_fp8` 是 `[B,H,D,S_pad]`，`v_scale` 是 FP32 `[B,H,D]`。也就是说，**V 的 scale 按通道共享，和 Q/K 每个序列块一个 scale 不同。**

两步都处理整份 V。后面的块表控制的是 attention 主核的稀疏读取。

### 4.2 从 Python 调到当前实例的 CUDA kernel

[core.py 第 158 行](../SpargeAttn-main/spas_sage_attn/core.py#L158) → [pybind.cpp 第 26 行](../SpargeAttn-main/csrc/qattn/pybind.cpp#L26) → [SM89 launcher 第 197 行](../SpargeAttn-main/csrc/qattn/qk_int_sv_f8_cuda_sm89.cu#L197)。launcher 先检查 Q/K 为 INT8、V 为 E4M3 和地址连续性，再解析布局与 stride。[第 320 行](../SpargeAttn-main/csrc/qattn/qk_int_sv_f8_cuda_sm89.cu#L320)开始将运行时的 head dim、因果模式、量化粒度和类型映射到模板。第 365 行传 `use_inst_buffer=true`、`use_pv_fp16_accu=false`、`pv_threashold_mode=1`。在 [枚举第 59 行](../SpargeAttn-main/csrc/qattn/attn_utils.cuh#L59)能确认 **1 是 `kPerBlock`**。[CUDA 分派第 773 行](../SpargeAttn-main/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh#L773) 又固定了 **`ComputeUnit::kCudaCore` 分母**。这几个值决定后文哪些 `if constexpr` 真会执行。

[CUDA kernel 第 44 行](../SpargeAttn-main/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh#L44) 中，一个 CUDA 线程块负责一个 `(b,h,Q块号)`，共有 4 个 warp。每个 warp 负责这个块里的 32 行 Q，处理同一个 64-token K 块。每个 warp 有 32 个 lane，也就是硬件一起执行的 32 个线程。

[第 230 行](../SpargeAttn-main/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh#L230)按 `(b,h,bx)` 读有效块数，`bx` 就是当前 Q 块号。第 239 行将 `Lut` 指针移到这个 Q 块专属的一行。第 251 行读第一个增量，K 指针加 `增量 × 64 × stride_seq_k`。V 也加 `增量 × 64`，因为其 token 轴在准备步骤已经变成最后一维。以后读到的都是**相对当前块**的增量。第 259–265 行取 Q 块和当前 K 块的 scale，之后每换一次 K 块，第 461–463 行就跟着改变 `k_scale_idx`。因此 Q0 从 K1 跳到 K3 时，K/V 的地址与 K 的 scale 一起跳过 K2。

## 5 为什么第二次筛选必须先算 QK

对一行 query，所有保留的 K 要共用一个 Softmax 分母。若把每个块各自除一次再相加，就会让本该只有极小权重的块获得过大的影响。这个实现让每个 query 行跨 K 块保留三个量。`m` 是已见分数的最大值，`d` 是各权重的和，`RO` 是每个通道的加权 V 累计和。最终一行输出是 `RO/d`，所以 `d` 是每行一个数，`RO` 对每行有 `D` 个通道。

寄存器数组的形状和整张矩阵不同。它们是**每个 lane** 私有、共同拼成一个 warp 的计算结果。以 `D=128` 为例，warp 宽 32 行 Q、64 列 K，每个分数小块是 16 × 16。[第 98 行](../SpargeAttn-main/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh#L98)这些声明可以这样读：

| 声明在这个实例的形状 | 一个 lane 持有什么 |
| --- | --- |
| `RS[2][4][8]` | 2 个 Q 小块 × 4 个 K 小块，每对小块分到 8 个 INT32 分数。32 个 lane 合起来正好是 `32×64` 个分数。 |
| `m[2][2]`、`d[2][2]` | 两个 Q 小块中的各两行。同行的最大值会在 4 个 lane 间合并，分母先留作各自的局部和。 |
| `RO[2][8][8]` | 两个 Q 小块 × 8 个输出通道小块，每对小块分到 8 个累加值。32 个 lane 合起来是 `32×128` 的输出片段。 |

[第 140 行的初始化](../SpargeAttn-main/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh#L140) 将 `RO` 清零，`m` 设为很小的 `-5000000`，`d` 置 1。第一块出现一个正常分数时，历史项乘 `exp2(m_prev - m_new)` 后趋近 0，所以这个初始 1 不会算成额外一个 token 的权重。

有了这三项历史状态，第二次判断问的是：**当前块里最大的实际分数，离之前见过的最大分数有多远？** 假设例子中的 Q1 保留 K0 到 K3。K0 做完后，到了 K1，若某行 `m_prev=10` 而 K1 最大分数只有 2，差为 −8。这行在 K1 的最大相对权重只有 `2^-8`。这个判断用的是实际 QK，跟前面「K1 的摘要是否可信」是两个问题。

### 5.1 283 行如何把两个 INT8 块乘出分数

[主循环第 277 行](../SpargeAttn-main/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh#L277) 中，`iter` 同时用于预取下一项，所以第 307 行的 `Lut[iter]` 对应**下一块**，而第 283 行算的是共享内存里已预取的**当前块**。以 Q1 为例，主循环先处理 K0、预取 K1，再处理 K1、预取 K2。K2 和 K3 留给两个收尾段。

**第 283 行 → [compute_int_qk 第 248 行](../SpargeAttn-main/csrc/qattn/attn_utils.cuh#L248)。** 263 和 273 行用 `ldmatrix` 将共享内存中的 Q/K 片段搬到寄存器 `RQ/RK`。点积长度为 128，一次消耗 32 个特征，合计四段。第 282 行通过 `kInit` 写入第一段的点积，后面的特征段使用原 `RS` 继续累加。对应的 [INT8 MMA 封装第 372 行](../SpargeAttn-main/csrc/mma.cuh#L372)里，一次 `16×16` 的输出小块由两条 `m16n8k32` 指令覆盖，每条写其中 8 列。

回到第 297 行，先把 INT32 的 `RS` 转为浮点 `RS_f32`。这时还没乘量化 scale。后面的 `sm_scale` 同时包含两个块的量化 scale、attention scale 和 `log2(e)`。乘它得到的是给 `exp2` 使用的分数尺度。

### 5.2 302 行到 353 行怎样做出一个线程块的决定

[第 302 行](../SpargeAttn-main/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh#L302)用 `if constexpr` 选择是否编译阈值逻辑。307–313 行先按 LUT 发下一块 K 的异步加载，再处理手头的 QK。**第 315 行 → [update_mo 第 419 行](../SpargeAttn-main/csrc/qattn/attn_utils.cuh#L419)**，函数里按行做三件事：

1. **430–443 行读旧最大值并算当前最大值。** 每个 lane 先取自己负责片段的最大分数，乘 `sm_scale`。同一行分在 4 个 lane，XOR 1、2 的 shuffle 交换后取得该行的 `m_temp`。
2. **445 行算差 `m_temp - m_prev`。** 这个差描述当前块里的最高分与历史最高分的距离。返回值是本 lane 所负责各行里最大的差。
3. **447–460 行调整旧状态。** 更新 `m = max(m_prev,m_temp)`。比如旧最大值 10、新最大值 12，之前每个权重按 `exp2(s-10)` 累加过，换成以 12 为基准就需要乘 `exp2(10-12)=1/4`。因此同时将旧 `d` 和旧 `RO` 乘 1/4。这里还没有加当前块。

回到 [第 317 行](../SpargeAttn-main/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh#L317)。XOR 4、8、16 将不同的行组归约为 warp 的最大差。本入口是 `kPerBlock`，一定会继续进 322 行。四个 warp 把结果写到共享内存，再经 331–333 行的读回与 shuffle 合成整个 CUDA 线程块的最大差。**这时比较的是 128 个 Q 行的最大差。** 只要其中一行还看重这个 K 块，整组都会做 PV。

[第 353 行](../SpargeAttn-main/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh#L353) 才做运行时判断 `local_max_diff + pv_threshold > 0`。为了看清条件，设阈值为 5。若四个 warp 的最大差是 `[-8,-9,-7,-6]`，线程块的最大值是 −6，条件为假。若有一个 warp 报 −2，条件为真，进入下面的计算。上游默认阈值 50，示例只用于手算分支。

## 6 第 353 行通过后，每个调用改变什么

条件通过后，目标是把当前 K 块计入分母和分子。先给一个两元素的手算。忽略 FP8 舍入与统一放大因子。某行的旧状态是 `m=10, d=2, RO=8`，只看 V 的一个输出通道。当前块中取两个分数 `[12,11]`，对应 V 值 `[4,2]`。上一节的 `update_mo` 已把旧 `d/RO` 缩到 `0.5/2`。接下来要做的是：

| 后续处理 | 数值上发生什么 |
| --- | --- |
| 将当前分数换成权重 | 新基准 `m=12`，两个权重为 `[exp2(0),exp2(-1)]=[1,0.5]`。 |
| 加到分母 | `d=0.5+1+0.5=2`。 |
| 乘 V 并加到分子 | `RO=2+1×4+0.5×2=7`。若没有其他块，输出就是 `7/2=3.5`。 |

现在再读这三个操作在源码中的位置。

### 6.1 360 行为什么把 `RS_f32` 写回原处

**第 360 行 → [exponentiate_r 第 392 行](../SpargeAttn-main/csrc/qattn/attn_utils.cuh#L392)。** 400–403 行取每行的 `-m`，本调用的 `exp_offset=true` 又加入统一的 `S_FP8_OFFSET`。408–411 行把每个 `RS` 值乘 `sm_scale`，加上偏移，再做 `exp2`，结果覆盖同一份寄存器。原来的 QK 分数已经完成作用，现在 `RS_f32` 装的是供分母和 PV 使用的权重。公共偏移把权重放大，方便打包成 E4M3。在精确计算中这个因子同时出现在分母与分子，相除会抵消。实际 FP8 舍入仍会带来数值误差。

### 6.2 364 行累计分母，368 行另存 FP8 权重

**第 364 行 → [accumulate_d 第 599 行](../SpargeAttn-main/csrc/qattn/attn_utils.cuh#L599)。** 我们的 launcher 固定 `kCudaCore`，因此走 620–621 行。每个 lane 的 8 个浮点权重分两条 Q 行，例如下标 `0,1,4,5` 加进第一行的 `d[fq][0]`。同一行的其他 lane 仍各保留一份局部和，末尾才合并。这里的分母使用的是**转换为 FP8 之前**的权重。

**第 368 行 → [RS_32_to_8 第 582 行](../SpargeAttn-main/csrc/qattn/attn_utils.cuh#L582)。** `RS_f32` 每个 lane 是 `[2][4][8]` 的 float 片段。590–593 行按 FP8 MMA 需要的排列，每四个 float 转成四个 E4M3 值，装进一个 32 位寄存器。`RS_f8` 变为 `[2][2][4]`，四字节正好放四个 FP8 权重。数值与寄存器排列在这里改变，逻辑上仍是本次 Q 与 K 块间的权重。

[第 372 行跳转到的 accumulate_d_f8](../SpargeAttn-main/csrc/qattn/attn_utils.cuh#L628) 展示了另一种模板写法。它会从打包的 FP8 权重做 Tensor Core 行求和。如果你正跟本文的 SM89 launcher，这个分支未被选中；实际分母已经在第 364 行更新。

### 6.3 383 行怎样计算 PV，另外两条分支差在哪

**本入口走第 383 行 → [compute_fp8_sv_inst_buf 第 853 行](../SpargeAttn-main/csrc/qattn/attn_utils.cuh#L853)。** PV 的输入对一个 warp 来说是 **32 行 Q × 64 个 K 的 FP8 权重**，乘 **64 个 V token × 128 个通道**，产生 **32 行 Q × 128 个输出通道**的贡献。

- 第 864 行用 K 子片和通道位置计算共享内存偏移。第 871 行的 `ldmatrix` 将对应 V 小片读入 `RV[4]`。权重已经在 `RS_f8`，无需再从全局内存读 P。
- 第 877 行用权重的前 32 个 K 位置与 V 相乘，初始化当前 K 块的临时累加器 `RO_inst_buf`。第 904 行将余下 32 个位置的乘积累加进去。实际两条 `m16n8k32` 指令的片段拼装见 [mma.cuh 第 630 行](../SpargeAttn-main/csrc/mma.cuh#L630)。
- 第 921–928 行逐个把临时结果加到跨 K 块的 `RO`。因此前面例子里的 `1×4+0.5×2` 对应这里加进去的当前块贡献，先前块的贡献还留在 `RO` 里。

**第 377 行 → [compute_fp8_sv 第 817 行](../SpargeAttn-main/csrc/qattn/attn_utils.cuh#L817)** 是没有临时累加缓冲的模板，第 832 行装 V，第 838 行直接累到 `RO`。**第 387 行 → [compute_fp8_sv_inst_buf_fp16_accu 第 936 行](../SpargeAttn-main/csrc/qattn/attn_utils.cuh#L936)** 是 Sage2++ 入口对应的模板。961、989 行把本块的 PV 暂存为 FP16 片段，1006 行解包为 float 再加回 `RO`。`RO_int32` 是半精度片段打包用的整数容器，跨块 `RO` 仍为 float。

## 7 第 353 行失败时，哪些工作已经发生

假如条件失败，直接跳过当前块的指数、分母增量、FP8 权重打包、V 的共享内存到寄存器读取与 PV MMA。第 315 行已经执行。但被跳过意味着当前最大值未超过历史最大值，所以重缩放因子为 1，`d` 与 `RO` 没有加入当前块的任何权重或乘积。

**当前 K/V 已经搬进共享内存，QK 也已完成。** 首块 V 在[第 272 行](../SpargeAttn-main/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh#L272)发起读取，后续块 V 在上一轮的[第 457 行](../SpargeAttn-main/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh#L457)发起。本轮第 348–350 行在检查阈值前就等 V 就绪。无论跳不跳，本轮第 457 行都会为下一轮发起 V 预取。**跳过 PV 省的是这里的计算和寄存器加载，不能按跳过比例把 V 的全局内存流量也减掉。**

[第 467 行的倒数第二块](../SpargeAttn-main/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh#L467)和[第 605 行所在的最后一块](../SpargeAttn-main/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh#L605)直接走 `update_mdo` 和 PV，最后一块还加越界遮罩。因此如果只有两块被保留，根本不进入第 353 行的主循环。例子里 Q1 保留四块，K0 和 K1 会遇到第 353 行，最后两个保留块走收尾。

## 8 一个 query 向量怎样从寄存器写回

**第 661 行 → [normalize_d 第 760 行](../SpargeAttn-main/csrc/qattn/attn_utils.cuh#L760)。** 分母还分在同一 Q 行的 4 个 lane，772、773 行先用两轮 shuffle 加法拿到该行完整的 `d`。787 行求倒数。802 行的 `(k % 4) / 2` 用于将每个输出寄存器元素映射回所属的 Q 行，从那一行取 `1/d` 与它相乘。还是前面的手算，某通道的分子为 7、分母为 2，所以归一化后这个通道是 3.5。

回到第 664–685 行，将每个输出通道乘回同通道的 V scale。因为一个通道的 scale 在全部 K/V 块中相同，可以在跨块累加之后统一补回去。第 688 行开始转成输出 dtype，再用 [第 733 行](../SpargeAttn-main/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh#L733)的地址和 stride 写回。一个样本、一个 head 的输出又是每个 Q token 一行、每行 `D` 个通道。

[core.py 第 160 行](../SpargeAttn-main/spas_sage_attn/core.py#L160)将 `[B,H,Sq,D]` 转回 `[B,Sq,H,D]`。默认只返回输出。`return_sparsity` 为真时才会额外调用 `.item()` 将设备标量读回 host。kernel 里的 `__syncthreads()` 是同一线程块内互相等候，不能据此判断 host 上是否有 `cudaStreamSynchronize`。

## 把两次筛选和实际成本对回同一个例子

Q0 的 `M[0,2]=0`，所以主核连 K2/V2 块都不会访问，更不会算这组 QK。选块前的 K2 统计和量化依然发生。Q1 的 K1 在 M 里是 1，所以要加载、要算逐 token QK。若第 353 行失败，删掉的是这次 QK **之后**的权重和 PV 工作。要从 trace 判断 Sparge 赚了多少，应该分别看选块与数据准备花了多少时间、主核少访问了多少块，以及访问后的块中有多少真的跳过了 PV。
