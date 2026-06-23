# AlphaFold3 - With af3x Crosslinks + OF3 Weight Support + ColabFold MSA

基于 [google-deepmind/alphafold3](https://github.com/google-deepmind/alphafold3)
的增强分支，集成了 [KosinskiLab/af3x](https://github.com/KosinskiLab/af3x)
共价交联功能、OpenFold3 权重兼容层和 ColabFold MSA 服务器 (https://github.com/sokrypton/alphafold3)。

## 新增功能

### 1. 共价交联 (af3x)
支持在预测结构中显式定义共价交联剂。
预定义 18 种交联剂 (DSSO, DSBSO, azide-A-DSBSO, SG6C 等)
+ 动态交联器 (LINK1-5, RIGID1-3) + 自定义交联剂。

### 2. ColabFold MSA 服务器
使用远程 API 获取 MSA，无需本地数据库。
参数: `--use_msa_server=true --msa_server_url=https://api.colabfold.com`

### 3. OpenFold3 权重兼容
支持加载 OpenFold3 转换的 Haiku 格式权重。
参数: `--model_dir=/path/to/weights --of3_weights=true`

## 修改的文件

### 新增
- src/alphafold3/crosslinks/  - 共价交联模块 (5个文件)
- src/alphafold3/data/msa_server.py - ColabFold MSA 客户端
- .gitignore

### 修改
- run_alphafold.py - 新增参数与逻辑
- src/alphafold3/common/folding_input.py - crosslinks 字段与方法
- src/alphafold3/model/* - 7个文件 (of3_weights 兼容层)
- src/alphafold3/model/network/* - 6个网络文件 (架构适配)
- src/alphafold3/model/mmcif_metadata.py - 空字节修复

详见 Hermes_af3_新增功能总结.md
