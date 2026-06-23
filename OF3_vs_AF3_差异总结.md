# OpenFold3 (sokrypton/alphafold3) vs Google DeepMind AlphaFold3 差异总结

## 一、基本概况

| 维度 | google-deepmind/alphafold3 | sokrypton/alphafold3 (OpenFold3) |
|------|--------------------------|----------------------------------|
| 许可证 | CC BY-NC-SA 4.0 | Apache 2.0 |
| 版本 | 3.0.2 | 3.1.1 |
| 上游分支 | 原始 DeepMind | DeepMind → sokrypton fork |
| Python | 3.12 | 3.12 |
| JAX | 0.9.1 | 0.10.1 |
| PyTorch | 不支持 | 支持 2.6.0+cu124 |
| GPU 显存需求 | ~6GB (RTX 3060 可跑) | ~>6GB (JIT 编译时 OOM) |

## 二、模型架构差异

### 1. 权重格式与加载

| 特性 | AF3 | OF3 |
|------|-----|-----|
| 原生格式 | `.bin.zst` (Haiku) | `.pt` (PyTorch) + `.bin.zst` |
| 权重转换器 | 无 | `model/of3_weight_converter.py` (840行) |
| 额外参数 | 无 | `--of3_checkpoint` / `--of3_weights` |

OF3 提供了一个完整的 PyTorch → Haiku 权重转换管线，实现 5 种系统级映射规则：
- 参数重命名 (weight→weights, LayerNorm→scale/offset)
- Linear 权重转置 (PyTorch out×in → JAX in×out)
- Attention 投影重塑
- SwiGLU 权重拼接
- Layer stack 聚合

### 2. 运行时架构差异 (of3_weights=True)

OF3 在 5 个核心网络文件中增加了 `of3_weights` 条件分支：

| 文件 | 差异 | 作用 |
|------|------|------|
| `model/model.py` | +3行 | 元素编号 0/1-index 适配 (C=5 vs C=6) |
| `model/network/modules.py` | +3行 | 列注意力偏置轴交换 |
| `model/network/atom_cross_attention.py` | +3行 | 填充掩码修正 (padding token 0 冲突) |
| `model/network/evoformer.py` | +3行 | 键矩阵对称化 |
| `model/network/diffusion_head.py` | +10行 | 傅里叶常数参数化 (加载权重中存储的 freq) |
| `model/network/diffusion_transformer.py` | ~35行 | 双层 layer_stack (per-block LN+投影) |
| `model/network/noise_level_embeddings.py` | +5行 | 支持可选的 weight/bias 参数 |

### 3. 扩散 Transformer 结构差异 (最关键)

AF3 原始代码：
```
pair_act = LayerNorm(name='pair_input_layer_norm')(pair_cond)  # 共享 LN
super_block:
  pair_logits = Linear(name='pair_logits_projection')(pair_act)  # 外栈堆叠
  block(act, pair_logits):  # pair_logits 作为参数传入
    self_attention(act, mask, pair_logits, ...)
```

OF3 模式：
```
block(act):  # 每个 block 独立 LN+投影
  pair_act = LayerNorm(name='pair_input_layer_norm')(pair_cond)     # 内外栈双层堆叠
  pair_logits = Linear(name='pair_logits_projection')(pair_act)     # shape(6,4,128,16)
  self_attention(act, mask, pair_logits, ...)

super_block = inner_layer_stack(super_block_size)(block)
return outer_layer_stack(num_super_blocks)(super_block)(act)
```

关键差异：参数形状从 `(128,)` / `(128,16)` 变为 `(6,4,128)` / `(6,4,128,16)`，即 (num_super_blocks, super_block_size, feature_dim)。

### 4. mmCIF 元数据

| 项目 | AF3 | OF3 |
|------|-----|-----|
| 软件版本 | `'2.0.0'` | `'3.1.1'` |
| _software.version | `structure.py` 直接写入 | `mmcif_metadata.py` 覆写 |
| model_id 处理 | `model_id.decode("ascii")` | `model_id.rstrip(b"\x00").decode("ascii")` |
| ModelCIF 合规 | 基础 | 更完善的元数据 (audit_conform, ma_data等) |

OF3 的 `mmcif_metadata.py` 添加了大量 ModelCIF 合规字段，包括论文引用、作者信息、pLDDT 评分表等。特别地，它用 `rstrip(b"\x00")` 处理了权重文件中固定64字节标识符的空字符填充问题。

## 三、功能差异

### OF3 独有功能

| 功能 | 参数 | 文件 |
|------|------|------|
| ColabFold MSA 服务器 | `--use_msa_server` | `data/msa_server.py` (288行) |
| OF3 PyTorch 权重转换 | `--of3_checkpoint` | `model/of3_weight_converter.py` |
| OF3 权重模式 | `--of3_weights` | `model/model_config.py` + 5个网络文件 |
| JIT 禁用 | `--nojit` | `run_alphafold.py` |
| 缓存目录 | `--cache_dir` | `run_alphafold.py` |

### 转换后的权重参数命名不兼容

OF3 权重转换器输出的 `.bin.zst` 文件使用 `__layer_stack_no_per_layer` 命名，而 AF3 原始代码期望 `__layer_stack_with_per_layer`。这导致转换后的权重**不能直接用 AF3 软件栈加载**——必须配合 `of3_weights=True` 代码路径或直接使用 OF3 软件栈。

## 四、总结

OF3 不是简单的补丁，而是对 AF3 的**系统性重写与扩展**，涉及：
1. 模型架构：扩散 transformer 重写、参数堆叠方式改变
2. 权重格式：支持 PyTorch 原生格式和转换管线
3. 数据处理：ColabFold MSA 服务器集成
4. 输出格式：更完善的 ModelCIF 元数据
5. 软件栈：更新 JAX/Haiku/tokamax 版本

移植到原版 AF3 需要同步修改 15+ 个文件，总变更约 2000+ 行。
