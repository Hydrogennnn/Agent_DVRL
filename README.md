# dvrl_pytorch
Data Valuation using Reinforcement Learning Pytorch Version

## WebShop LLM-Agent（RL）+ DVRL（轨迹加权）

本仓库原始代码是用于图像二分类特征的 DVRL（见 `dvrl/dvrl.py`）。我新增了一套 **面向 WebShop 轨迹级特征** 的 DVRL 适配（见 `dvrl/dvrl_rl.py`），并提供一个 **HF 本地模型 + TRL PPO** 的训练入口脚本：`train_webshop_dvrl_agent.py`。

### 安装依赖

在仓库根目录：

```bash
pip install -r requirements.txt
```

### 获取 WebShop（交互环境 + 数据）

优先方案：下载官方 WebShop repo（含 `setup.sh`）。在根目录执行：

```bash
bash webshop_utils/download_webshop.sh small
```

默认会放在 `external/WebShop`。如果你机器无法直接访问 GitHub，可改用离线数据模式（见下文）。

### 运行（交互式 PPO + DVRL）

```bash
python train_webshop_dvrl_agent.py \
  --model_name gpt2 \
  --device cuda \
  --outer_iters 3 \
  --train_episodes_per_iter 8 \
  --val_episodes 4
```

### 离线模式（仅数据管线冒烟测试）

当交互环境不可用时，可以用 HuggingFace 上的专家轨迹数据做“输入管线”验证：

```bash
python train_webshop_dvrl_agent.py --offline_hf --offline_limit 64
```

> 注意：离线模式目前不执行 PPO 更新，只用于确认数据能被读取/解析；完整训练建议使用交互环境。

