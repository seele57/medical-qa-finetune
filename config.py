#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
=================================================================
配置文件 - 集中管理所有超参数和路径配置
=================================================================

为什么需要一个单独的配置文件？
1. 集中管理：所有参数在一个地方，方便修改和调试
2. 避免魔法数字：参数有名字，易于理解
3. 便于调参：修改配置时不需要改动业务代码
4. 面试亮点：展示工程化思维

面试时可以讲：
"我将训练超参数、数据路径等配置集中管理，这样做的好处是..."
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ============================================================
# 加载环境变量
# ============================================================
# 从 .env 文件加载环境变量（如果存在）
# 这样可以保护敏感信息如 HuggingFace Token
load_dotenv()

# 获取项目根目录（config.py 所在目录的父目录）
# 使用 Path 来确保跨平台兼容性
PROJECT_ROOT = Path(__file__).parent
print(f"[配置] 项目根目录: {PROJECT_ROOT}")

# ============================================================
# 环境变量
# ============================================================
# HuggingFace Token（可选，用于下载私有模型）
# 从环境变量读取，如果没有则尝试从 .env 读取
HF_TOKEN = os.getenv("HF_TOKEN", "")
if HF_TOKEN:
    print("[配置] 已加载 HuggingFace Token")
else:
    print("[配置] 未设置 HF_TOKEN，将使用匿名下载（部分模型可能受限）")

# HuggingFace 镜像地址（国内加速）
# 如果网络不佳，可以设置 HF_ENDPOINT 环境变量
HF_ENDPOINT = os.getenv("HF_ENDPOINT", "https://huggingface.co")
print(f"[配置] HuggingFace 端点: {HF_ENDPOINT}")

# ============================================================
# 路径配置
# ============================================================
# 所有路径都基于 PROJECT_ROOT，确保项目可移植

# 模型缓存目录 - 存放下载的基座模型
MODEL_CACHE_DIR = PROJECT_ROOT / "model_cache"
MODEL_CACHE_DIR.mkdir(exist_ok=True)
print(f"[配置] 模型缓存目录: {MODEL_CACHE_DIR}")

# 数据目录
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
print(f"[配置] 数据目录: {DATA_DIR}")

# 处理后的数据目录
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PROCESSED_DATA_DIR.mkdir(exist_ok=True)
print(f"[配置] 处理后数据目录: {PROCESSED_DATA_DIR}")

# 原始样例数据
SAMPLE_DATA_PATH = DATA_DIR / "sample.json"

# 输出目录
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)
print(f"[配置] 输出目录: {OUTPUT_DIR}")

# LoRA 检查点保存目录
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)
print(f"[配置] 检查点目录: {CHECKPOINT_DIR}")

# 合并后的模型保存目录
MERGED_MODEL_DIR = OUTPUT_DIR / "merged_model"
MERGED_MODEL_DIR.mkdir(exist_ok=True)
print(f"[配置] 合并模型目录: {MERGED_MODEL_DIR}")

# 训练日志目录
TRAINING_LOGS_DIR = OUTPUT_DIR / "training_logs"
TRAINING_LOGS_DIR.mkdir(exist_ok=True)
print(f"[配置] 训练日志目录: {TRAINING_LOGS_DIR}")

# ============================================================
# 模型配置
# ============================================================
# 基座模型名称
# Qwen2.5-7B-Instruct 是一个 70亿参数的中文指令模型
# 优点：中文能力强，微调前后对比效果明显
# 13.9GB显存 + QLoRA(4-bit量化) 完全够用
# 面试要点：在消费级显卡上用QLoRA微调7B模型，比1.5B更有说服力
MODEL_NAME = r"C:\Users\30994\PycharmProjects\ai\yi\model_cache\Qwen2.5-1.5B-Instruct"

# 模型下载配置
MODEL_DOWNLOAD_CONFIG = {
    "cache_dir": str(MODEL_CACHE_DIR),  # 缓存到本地目录
    "token": HF_TOKEN if HF_TOKEN else None,  # HuggingFace Token
    "local_files_only": False,  # 允许下载
}

# ============================================================
# QLoRA/LoRA 配置
# ============================================================
# LoRA 是一种参数高效微调技术，核心思想是：
# 不更新原始权重 W，而是添加两个低秩矩阵 A 和 B
# 更新时：W' = W + BA，其中 BA 的秩为 r << original_rank
#
# 面试要点：解释为什么 LoRA 能节省显存
# - 原始权重 W 是 frozen 的，不需要计算梯度
# - 只训练 A 和 B 两个矩阵，参数量大幅减少
# - 梯度回传时，只回传到 A 和 B，不回传到 W

LORA_CONFIG = {
    # LoRA 秩的大小
    # r=8 意味着 A ∈ R^(r×k), B ∈ R^(d×r)
    # r 越大，LoRA 的表达能力越强，但参数量也越多
    # 面试要点：解释 r 的选择权衡
    # - r=4~8：小数据集，简单任务
    # - r=16~32：中等数据集，复杂任务
    # - r=64~128：大规模数据，需要强表达能力
    "r": 8,
    
    # LoRA 缩放因子
    # 缩放因子 = lora_alpha / r
    # 这个比例控制 LoRA 权重对原有权重的影响程度
    # 面试要点：解释 α 和 r 的关系
    # α=2r 是常用的经验公式，如 r=8 时 α=16
    # α 越大，LoRA 的影响越大，收敛可能更快但也更容易过拟合
    "lora_alpha": 16,
    
    # LoRA 的 Dropout 比率
    # 防止 LoRA 层过拟合
    # 面试要点：解释为什么 LoRA 也需要 dropout
    # 虽然 LoRA 参数量小，但仍然可能过拟合，特别是数据量少时
    "lora_dropout": 0.05,
    
    # 是否合并 LoRA 权重到原始权重
    # bias="lora" 表示只训练 bias 中的 LoRA 部分
    # 其他选项还有 "all"（训练所有 bias）和 "none"（不训练 bias）
    "bias": "lora_only",
    
    # LoRA 应用的模块名称
    # 我们选择 attention 的四个投影层：
    # - q_proj: Query 投影矩阵
    # - k_proj: Key 投影矩阵  
    # - v_proj: Value 投影矩阵
    # - o_proj: Output 投影矩阵
    #
    # 面试要点：解释为什么选择这些模块
    # 1. 这些是 Transformer 中注意力机制的核心参数
    # 2. 这些层的参数量大，微调效果显著
    # 3. 相比全量微调，只更新这些层可以大幅降低显存
    # 
    # 其他可选模块：
    # - "gate_proj", "up_proj", "down_proj": FFN 层的投影矩阵
    # - "mlp": 整个 MLP 层
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    
    # LoRA 的任务类型
    # CAUSAL_LM 用于因果语言模型（如 GPT、LLaMA、Qwen）
    # 其他选项还有 SEQ_CLS（序列分类）、TOKEN_CLS（token 分类）等
    "task_type": "CAUSAL_LM",
}

# ============================================================
# 4-bit 量化配置
# ============================================================
# QLoRA = Quantization + LoRA
# 4-bit 量化将模型权重从 32-bit float 压缩到 4-bit
# 这样可以大幅减少模型占用的显存

QUANTIZATION_CONFIG = {
    # 量化类型：NF4（Normal Float 4-bit）
    # NF4 是专为神经网络权重设计的 4-bit 量化方法
    # 
    # 面试要点：解释为什么用 NF4 而不是普通的 int4
    # 1. 神经网络权重通常呈正态分布，NF4 对这种分布更友好
    # 2. NF4 可以更好地保持模型精度
    # 3. bitsandbytes 库的默认推荐
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    
    # 量化计算类型
    # "nf4" 表示使用 4-bit Normal Float 进行存储
    # 计算时使用 bfloat16，以减少精度损失
    "bnb_4bit_compute_dtype": "bfloat16",
    
    # 是否使用双重量化
    # 将量化常数也量化，进一步压缩
    # 面试要点：这个优化进一步减少了显存
    "bnb_4bit_use_double_quant": True,
}

# ============================================================
# 训练配置
# ============================================================
# 训练超参数是深度学习中最需要调优的部分
# 面试要点：解释每个参数的作用和选择依据

TRAINING_CONFIG = {
    # 训练轮数
    # 面试要点：
    # - 对于垂直领域微调，通常 2-3 轮就足够
    # - 轮数过多容易过拟合，丧失泛化能力
    # - 轮数过少则欠拟合，效果不明显
    # - 可以通过验证集 loss 来判断是否需要继续训练
    "num_train_epochs": 3,
    
    # 每设备 batch size
    # 面试要点：解释 batch size 的权衡
    # - batch size 越大，梯度估计越准确，训练越稳定
    # - batch size 越小，梯度噪声越大，有助于探索
    # - 需要根据显存调整：6GB 显存建议 batch=2~4
    "per_device_train_batch_size": 1,
    
    # 梯度累积步数
    # 面试要点：解释虚拟 batch size 的概念
    # - 有效 batch = per_device_batch × gradient_accumulation_steps
    # - 当显存不足时，用时间换空间
    # - 当前配置：2 × 8 = 16 的有效 batch size
    "gradient_accumulation_steps": 16,
    
    # 学习率
    # 面试要点：解释为什么 LoRA 推荐用较大学习率
    # - LoRA 只训练少量参数，需要更大的更新幅度
    # - 全量微调通常用 1e-5 ~ 3e-5
    # - LoRA 通常用 1e-4 ~ 3e-4
    # - 这里是 2e-4 = 0.0002
    "learning_rate": 2e-4,
    
    # Warmup 比例
    # 面试要点：解释学习率预热的作用
    # - 训练初期，模型参数是随机的
    # - 如果直接用大学习率，参数更新剧烈，可能导致训练不稳定
    # - 预热阶段（10%）逐渐增加学习率，让模型平稳起步
    "warmup_ratio": 0.1,
    
    # 最大序列长度
    # 面试要点：解释序列长度对显存的影响
    # - 显存消耗 ∝ sequence_length²（因为 attention 的计算复杂度）
    # - 医学问答的常见问题长度在 128~256 tokens
    # - 回答长度通常在 128~512 tokens
    # - 512 是一个平衡的选择，可以覆盖大多数情况
    "max_seq_length": 512,
    
    # 梯度裁剪
    # 防止梯度爆炸，保持训练稳定
    "max_grad_norm": 0.3,
    
    # 优化器
    # 使用 AdamW，这是 PyTorch 的推荐优化器
    # 面试要点：解释 AdamW 和 Adam 的区别
    # - AdamW 是带权重衰减的 Adam
    # - 权重_decay 可以防止模型参数过大，提升泛化能力
    "optim": "adamw_torch",
    
    # 权重衰减
    # 面试要点：解释正则化的重要性
    # - 权重衰减是一种 L2 正则化
    # - 可以防止模型过拟合训练数据
    "weight_decay": 0.01,
    
    # 学习率调度器类型
    # "cosine" 使用余弦退火
    # 面试要点：解释余弦退火的好处
    # - 训练后期减小学习率，让模型更精细地收敛
    # - 相比固定学习率，效果更好
    "lr_scheduler_type": "cosine",
    
    # 是否打印训练进度
    "logging_steps": 10,
    
    # 保存检查点频率
    "save_steps": 100,
    
    # 是否使用 FP16 混合精度训练
    # 面试要点：解释混合精度训练
    # - FP16 可以加速训练，减少显存占用
    # - 某些操作在 FP16 下可能溢出，混合精度可以缓解
    # - bf16 比 fp16 动态范围更大，更稳定
    "fp16": False,
    "bf16": True,  # 推荐使用 bf16，Apple Silicon 使用 mps
}

# ============================================================
# 推理配置
# ============================================================
INFERENCE_CONFIG = {
    # 最大生成长度
    "max_new_tokens": 256,
    
    # 温度参数
    # 面试要点：解释温度对生成的影响
    # - temperature=0：贪婪解码，始终选择概率最高的词
    # - temperature=1：保持原始概率分布
    # - temperature<1：使分布更尖锐，减少随机性
    # - temperature>1：使分布更平坦，增加随机性
    "temperature": 0.7,
    
    # Top-p 采样
    # 面试要点：解释核采样的作用
    # - 只从累积概率超过 p 的词中选择
    # - 可以过滤掉概率很低的词，同时保持一定多样性
    "top_p": 0.9,
    
    # 是否重复
    # 防止模型生成重复内容
    "repetition_penalty": 1.1,
}

# ============================================================
# 数据配置
# ============================================================
DATA_CONFIG = {
    # HuggingFace 数据集名称
    # shibing624/medical 是一个中文医学问答数据集
    "hf_dataset_name": "shibing624/medical",
    
    # 训练集和验证集的比例
    "train_ratio": 0.9,
    
    # 随机种子（保证数据划分可复现）
    "seed": 42,
}

# ============================================================
# Streamlit 配置
# ============================================================
STREAMLIT_CONFIG = {
    # 页面标题
    "page_title": "🏥 医学问答助手 - 模型对比演示",
    
    # 页面图标
    "page_icon": "🏥",
    
    # 布局：宽屏模式
    "layout": "wide",
    
    # 初始侧边栏状态
    "initial_sidebar_state": "expanded",
}

# ============================================================
# 辅助函数
# ============================================================

def get_training_arguments():
    """
    获取完整的训练参数（用于 SFTTrainer）
    
    这个函数将配置打包成 HuggingFace 的 TrainingArguments 格式
    """
    from transformers import TrainingArguments
    
    return TrainingArguments(
        output_dir=str(CHECKPOINT_DIR),
        num_train_epochs=TRAINING_CONFIG["num_train_epochs"],
        per_device_train_batch_size=TRAINING_CONFIG["per_device_train_batch_size"],
        gradient_accumulation_steps=TRAINING_CONFIG["gradient_accumulation_steps"],
        learning_rate=TRAINING_CONFIG["learning_rate"],
        warmup_ratio=TRAINING_CONFIG["warmup_ratio"],
        max_grad_norm=TRAINING_CONFIG["max_grad_norm"],
        optim=TRAINING_CONFIG["optim"],
        weight_decay=TRAINING_CONFIG["weight_decay"],
        lr_scheduler_type=TRAINING_CONFIG["lr_scheduler_type"],
        logging_steps=TRAINING_CONFIG["logging_steps"],
        save_steps=TRAINING_CONFIG["save_steps"],
        fp16=TRAINING_CONFIG["fp16"],
        bf16=TRAINING_CONFIG["bf16"],
        report_to="tensorboard",
        logging_dir=str(TRAINING_LOGS_DIR),
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )


def print_config():
    """打印当前配置（用于调试）"""
    print("\n" + "="*60)
    print("当前配置汇总")
    print("="*60)
    print(f"模型名称: {MODEL_NAME}")
    print(f"模型缓存: {MODEL_CACHE_DIR}")
    print(f"LoRA r: {LORA_CONFIG['r']}")
    print(f"LoRA alpha: {LORA_CONFIG['lora_alpha']}")
    print(f"LoRA dropout: {LORA_CONFIG['lora_dropout']}")
    print(f"LoRA 目标模块: {LORA_CONFIG['target_modules']}")
    print(f"量化类型: {QUANTIZATION_CONFIG['bnb_4bit_quant_type']}")
    print(f"训练轮数: {TRAINING_CONFIG['num_train_epochs']}")
    print(f"Batch size: {TRAINING_CONFIG['per_device_train_batch_size']}")
    print(f"学习率: {TRAINING_CONFIG['learning_rate']}")
    print(f"最大序列长度: {TRAINING_CONFIG['max_seq_length']}")
    print("="*60 + "\n")


if __name__ == "__main__":
    # 测试配置
    print_config()
    print("[配置] config.py 测试通过！")
