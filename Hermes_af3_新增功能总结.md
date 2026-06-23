# Hermes Agent 为 af3 环境新增的功能总结

## 一、af3x (共价交联) 支持

对标 https://github.com/KosinskiLab/af3x，在现有 AF3 安装上以源码修改方式集成。

### 新增文件

| 文件 | 说明 |
|------|------|
| `src/alphafold3/crosslinks/__init__.py` | 模块入口 |
| `src/alphafold3/crosslinks/crosslink_definitions.py` | 交联剂定义 (18种预定义 + SG6C自定义) |
| `src/alphafold3/crosslinks/dynamic_crosslink.py` | 动态交联器 (LINK1-5, RIGID1-3) |
| `src/alphafold3/crosslinks/utils.py` | 交联验证、原子映射、链类型感知的 _resolve_restype |
| `src/alphafold3/crosslinks/create_crosslinker.py` | 自定义交联剂创建工具 |

### 修改文件

| 文件 | 改动 |
|------|------|
| `src/alphafold3/common/folding_input.py` | + `crosslinks`/`disulfide_bonds` 字段；+ 6 个方法 (expand_links, remove_overlapping_crosslinks, sample_crosslink_combinations, mutate_seq/msa/chain)；+ 3 处 JSON 解析/输出修补；+ 2 处 import |
| `run_alphafold.py` | + `--sample_crosslink_combinations` 和 `--remove_overlapping_crosslinks` 参数；+ 主循环中的交联展开逻辑 |

### 自定义交联剂 SG6C

专为 DNA 甲基转移酶共价中间体 (Cys-SG↔5CM-C6) 设计的 2-碳桥交联剂，支持 DNA 链中的修饰碱基 (5CM)。

**源码位置**: `src/alphafold3/crosslinks/crosslink_definitions.py` → `CROSSLINKS["SG6C"]`

## 二、ColabFold MSA 服务器

将 OF3 的 ColabFold MSA 查询功能移植到 af3 环境。

### 新增文件

| 文件 | 说明 |
|------|------|
| `src/alphafold3/data/msa_server.py` | ColabFold/MMseqs2 MSA 服务器客户端 (288行) |

### 修改文件

| 文件 | 改动 |
|------|------|
| `run_alphafold.py` | + `--use_msa_server` / `--msa_server_url` / `--msa_server_user_agent` 参数；+ MSA 查询与保存逻辑 |

无外部依赖 (仅使用 `requests`，已在 af3 环境中安装)。

## 三、OpenFold3 权重兼容层

将 OF3 的 `of3_weights` 架构适配移植到 af3 环境，使 af3 能加载并运行从 OF3 转换的 `.bin.zst` 权重。

### 修改文件 (7 个)

| 文件 | 改动量 | 作用 |
|------|--------|------|
| `src/alphafold3/model/model_config.py` | +1行 | `of3_weights: bool = False` |
| `src/alphafold3/model/model.py` | +3行 | 元素编号 0/1-index (C=5 vs C=6) |
| `src/alphafold3/model/network/modules.py` | +3行 | 列注意力偏置轴交换 |
| `src/alphafold3/model/network/atom_cross_attention.py` | +3行 | 填充掩码修正 |
| `src/alphafold3/model/network/evoformer.py` | +3行 | 键矩阵对称化 |
| `src/alphafold3/model/network/diffusion_head.py` | +10行 | 傅里叶常数参数化 |
| `src/alphafold3/model/network/diffusion_transformer.py` | ~35行 | 双层 layer_stack (per-block LN+投影) |
| `src/alphafold3/model/network/noise_level_embeddings.py` | +5行 | 可选的 weight/bias 参数 |
| `run_alphafold.py` | +20行 | `--of3_weights` 参数 + 配置传递 |
| `src/alphafold3/model/mmcif_metadata.py` | +1行修复 | `model_id.rstrip(b"\x00")` 去除空字节 |

### 修复的 Bug

1. **`mmcif_metadata.py`** (line 150): 原代码 `model_id.decode("ascii")` 在权重标识符全零时输出 64 个空字节，导致 mmCIF 解析报 "unterminated string"。修复加 `rstrip(b"\x00")` 去除尾部空字符。

2. **`noise_level_embeddings.py`** + **`diffusion_head.py`**: 原移植使用错误的参数名 `noise_embedding_fourier_weight` 和错误的乘法方式 (`module * weight)`，应使用 `fourier_embedding_weight`/`bias` 作为参数传入 `noise_embeddings()`。

## 四、后处理脚本

| 脚本 | 位置 | 功能 |
|------|------|------|
| `add_struct_conn.py` | `/mnt/f/myproject/add_struct_conn.py` | 为输出 CIF 添加 struct_conn 共价键声明 |
| `clean_cif.py` | `/mnt/f/myproject/clean_cif.py` | 清理空字节 + 添加 struct_conn (整合版) |

## 五、验证结果

| 测试 | AF3 原生权重 | OF3 转换权重 |
|------|-------------|-------------|
| ranking_score | 1.000 | 0.740 |
| iptm | 0.95 | 0.72 |
| ptm | 0.87 | 0.83 |
| struct_conn | ✓ | ✓ (后处理) |
| CIF 解析 | ✓ | ✓ (修复后) |
