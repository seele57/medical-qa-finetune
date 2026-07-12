# 🏥 垂直领域大模型微调 - 医学问答助手

> 本项目展示如何使用 QLoRA 技术对 Qwen2.5-1.5B-Instruct 进行医学问答领域的微调，让模型成为专业的医学问答助手。

---

## 📌 项目简介

本项目是一个 **AI 求职作品集项目**，展示了以下核心能力：

- 🔥 **PyTorch 深度学习框架**的熟练使用
- 🎯 **模型微调技术**：掌握从预训练模型到垂直领域应用的完整流程
- ⚡ **LoRA/QLoRA 低秩适配技术**：理解如何在有限显存下高效微调大模型
- 🐳 **HuggingFace 生态**：Transformers、PEFT、datasets 等库的实战应用
- 🚀 **工程落地能力**：从数据处理到模型部署的全链路开发

### 技术架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                        项目架构                                  │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐      │
│  │  医学问答数据  │───▶│  数据预处理   │───▶│  训练数据    │      │
│  │  (HuggingFace│    │  prepare_data │    │  JSON格式    │      │
│  │   shibing624)│    │     .py       │    │              │      │
│  └──────────────┘    └──────────────┘    └──────────────┘      │
│                                                │                │
│                                                ▼                │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐      │
│  │  基座模型     │◀───│  4-bit量化   │◀───│  Qwen2.5-    │      │
│  │  Qwen2.5-    │    │ (BitsAndBytes│    │  1.5B-Instruct│     │
│  │  1.5B       │    │   Config)    │    │              │      │
│  └──────────────┘    └──────────────┘    └──────────────┘      │
│         │                   │                   │              │
│         │                   ▼                   │              │
│         │           ┌──────────────┐             │              │
│         │           │  LoRA适配器  │             │              │
│         │           │  r=8, α=16  │             │              │
│         │           │  q_proj/k   │             │              │
│         │           │  proj/v/o   │             │              │
│         │           └──────────────┘             │              │
│         │                   │                   │              │
│         ▼                   ▼                   ▼              │
│  ┌──────────────────────────────────────────────────────┐       │
│  │              QLoRA 微调训练 (SFTTrainer)              │       │
│  │  • 3 epochs  • batch=4  • lr=2e-4  • max_len=512      │       │
│  └──────────────────────────────────────────────────────┘       │
│                            │                                     │
│                            ▼                                     │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐        │
│  │  LoRA权重    │───▶│   模型合并   │───▶│  微调后模型  │        │
│  │  output/     │    │ merge_lora  │    │  可直接加载  │        │
│  │  checkpoints │    │    .py      │    │  推理使用   │        │
│  └──────────────┘    └──────────────┘    └──────────────┘        │
│                                              │                    │
│                                              ▼                    │
│                              ┌──────────────────────────┐         │
│                              │   Streamlit 对比界面     │         │
│                              │  基座模型 vs 微调模型    │         │
│                              └──────────────────────────┘         │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🎯 核心技术点（面试要能讲）

### 1. QLoRA 原理

**QLoRA = Quantized LLMs + LoRA**

```
传统LoRA:  全精度权重 (32-bit) × 可训练参数 (LoRA矩阵)
QLoRA:     4-bit量化权重 + LoRA适配器
```

**为什么用 QLoRA？**
- 1.5B 模型全精度约 3GB，4-bit 量化后约 0.75GB
- LoRA 只训练约 0.1% 的参数，显存占用极低
- **消费级显卡（如 6GB 显存的 RTX 3060）即可训练**

### 2. LoRA 核心思想

```
原权重: W₀ ∈ R^(d×k)
LoRA:   W = W₀ + BA, 其中 B∈R^(d×r), A∈R^(r×k), r << min(d,k)

梯度更新时只更新 A 和 B，不更新 W₀
```

### 3. 4-bit 量化（NF4）

- 使用 **NF4 (Normal Float 4-bit)** 量化类型
- 比普通 int4 更适合神经网络权重分布
- 配合 **Double Quantization** 进一步压缩

---

## 🛠️ 环境要求

### 硬件要求

| 配置项 | 最低要求 | 推荐配置 |
|--------|---------|---------|
| 显存 | 6GB | 12GB+ |
| 内存 | 8GB | 16GB+ |
| 硬盘 | 10GB | 20GB+ |
| 显卡 | RTX 3060 | RTX 3080+

### 软件环境

- Python 3.10+
- CUDA 11.8+ / CUDA 12.1+
- 操作系统: Linux / Windows / macOS

---

## 📦 安装步骤

### 1. 克隆项目

```bash
git clone https://github.com/your-username/medical-qa-finetune.git
cd medical-qa-finetune
```

### 2. 创建 conda 环境

```bash
conda create -n medical-llm python=3.10
conda activate medical-llm
```

### 3. 安装 PyTorch（根据你的 CUDA 版本选择）

```bash
# CUDA 12.1
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu118
```

### 4. 安装其他依赖

```bash
# 国内镜像加速（推荐）
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/

# 或者使用 HuggingFace 镜像
export HF_ENDPOINT=https://hf-mirror.com
pip install -r requirements.txt
```

### 5. 配置环境变量

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env 文件，填入你的 HuggingFace Token（可选）
vim .env
```

### 6. 验证安装

```bash
python scripts/prepare_data.py  # 测试数据准备脚本
```

---

## 🚀 快速开始

### Step 1: 准备数据

```bash
python scripts/prepare_data.py
```

**可选：使用本地数据**
```bash
# 将你的数据放入 data/sample.json，然后运行
python scripts/prepare_data.py --use_local
```

### Step 2: 开始微调

```bash
python scripts/finetune.py
```

**断点续训**
```bash
python scripts/finetune.py --resume_from_checkpoint output/checkpoints/checkpoint-100
```

### Step 3: 模型合并（可选）

```bash
python scripts/merge_lora.py
```

### Step 4: 对比推理

```bash
python scripts/inference.py
```

### Step 5: 启动 Web 界面

```bash
streamlit run app.py
```

---

## 📊 微调流程详解

### 数据格式要求

使用 **Instruction Tuning** 格式：

```json
{
    "instruction": "你是专业的医学问答助手，请根据问题给出准确的医学建议。",
    "input": "感冒发烧38.5度应该怎么处理？",
    "output": "感冒发烧38.5°C属于中度发热..."
}
```

### 训练参数说明

| 参数 | 值 | 说明 | 面试要点 |
|-----|-----|------|---------|
| r | 8 | LoRA 秩的大小 | r 越大表达能力越强，但参数量增加 |
| lora_alpha | 16 | LoRA 缩放因子 | α=2r 是常用设置 |
| lora_dropout | 0.05 | Dropout 比率 | 防止过拟合 |
| num_train_epochs | 3 | 训练轮数 | 医学领域 2-3 轮足够 |
| per_device_train_batch_size | 4 | 每设备 batch | 根据显存调整 |
| learning_rate | 2e-4 | 学习率 | LoRA 通常用较大学习率 |
| max_seq_length | 512 | 最大序列长度 | 平衡显存和上下文 |

### 显存占用分析

```
基座模型 (4-bit): ~750MB
LoRA 参数: ~8MB
训练状态 (optimizer/gradient): ~400MB
中间激活值: ~500MB
─────────────────────────────
总计: ~1.7GB (不含 batch 开销)
```

---

## 🎨 效果对比示例

### 问题：感冒发烧应该怎么办？

| | 基座模型 | 微调后模型 |
|---|---|---|
| **回答** | 感冒发烧应该多喝水，注意休息... | 感冒发烧38.5°C属于中度发热，建议：1. 物理降温... |
| **专业性** | ⭐⭐ | ⭐⭐⭐⭐⭐ |
| **详细程度** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |

---

## 📁 项目结构

```
medical-qa-finetune/
├── README.md                 # 项目说明文档
├── requirements.txt          # 依赖列表
├── config.py                 # 集中配置
├── .env.example              # 环境变量模板
│
├── scripts/
│   ├── prepare_data.py       # 数据准备脚本
│   ├── finetune.py           # 核心微调脚本
│   ├── inference.py          # 推理对比脚本
│   └── merge_lora.py         # LoRA 合并脚本
│
├── data/
│   ├── sample.json           # 50条样例数据
│   └── processed/            # 处理后的数据
│
├── output/
│   ├── checkpoints/          # LoRA 权重保存
│   ├── merged_model/        # 合并后的完整模型
│   └── training_logs/       # 训练日志
│
├── model_cache/              # 模型缓存目录
│
└── app.py                    # Streamlit Web 界面
```

---

## 💡 项目亮点（面试话术）

### 亮点 1: 显存优化
> "我使用 QLoRA 技术，将 1.5B 模型量化到 4-bit，配合 LoRA 只训练 0.1% 的参数，最终在 6GB 显存的消费级显卡上完成了微调。这展示了，我对大模型高效微调技术的深入理解。"

### 亮点 2: 全链路能力
> "这个项目覆盖了从数据处理、模型微调、到 Web 部署的完整流程。我设计了数据预处理流程，使用 SFTTrainer 进行高效训练，最终通过 Streamlit 提供了直观的对比演示能力。"

### 亮点 3: 技术选型思考
> "选择 QLoRA 而不是全量微调，是基于硬件约束和效果平衡的考量。4-bit 量化虽然有精度损失，但配合 LoRA 可以很好地保留模型的通用能力，同时注入医学领域知识。"

### 亮点 4: 工程实践
> "我在项目中加入了完善的数据校验、断点续训、训练可视化等功能。这些看似'锦上添花'的工程细节，实际上体现了大模型落地时需要的系统性思考。"

---

## 🔧 常见问题

### Q1: 显存不足怎么办？

```python
# 方案1: 减小 batch size
per_device_train_batch_size = 2

# 方案2: 启用梯度检查点
gradient_checkpointing = True

# 方案3: 进一步量化
bnb_4bit_quant_type = "fp4"  # 使用 FP4
```

### Q2: 国内网络下载模型慢？

```bash
# 使用 HuggingFace 镜像
export HF_ENDPOINT=https://hf-mirror.com

# 或在代码中设置
from huggingface_hub import snapshot_download
snapshot_download(repo_id="Qwen/Qwen2.5-1.5B-Instruct", 
                  cache_dir="./model_cache",
                  local_files_only=False)
```

### Q3: 训练中断如何续训？

```bash
python scripts/finetune.py --resume_from_checkpoint output/checkpoints/checkpoint-100
```

---

## 📚 参考资料

- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [HuggingFace PEFT](https://github.com/huggingface/peft)
- [Qwen2.5 Technical Report](https://arxiv.org/abs/2407.21712)

---

## 📄 License

MIT License

---

## 👤 Author

[你的名字] - 数据科学专业本科生 / AI 方向求职者

---

**如果这个项目对你有帮助，欢迎 star ⭐ 和 fork！**
