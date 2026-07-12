#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
=================================================================
核心微调脚本 - finetune.py
=================================================================
功能：
  1. 加载 Qwen2.5-1.5B-Instruct 基座模型（4-bit 量化）
  2. 配置 LoRA 适配器
  3. 使用 SFTTrainer 进行 QLoRA 微调
  4. 保存 LoRA 权重和训练日志
  5. 支持断点续训

使用方法：
  python scripts/finetune.py                    # 从零开始训练
  python scripts/finetune.py --resume           # 断点续训
  python scripts/finetune.py --checkpoint xxx   # 从指定检查点恢复
"""

import os
import sys
import json
import torch
from pathlib import Path
from typing import Optional, Dict, Any

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import config


# ============================================================
# 检查运行环境
# ============================================================
def check_environment():
    print("\n" + "=" * 60)
    print("环境检查")
    print("=" * 60)

    print(f"PyTorch 版本: {torch.__version__}")

    if torch.cuda.is_available():
        print(f"✅ CUDA 可用: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA 版本: {torch.version.cuda}")
        print(f"  显存总量: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB")

        if torch.cuda.is_initialized():
            allocated = torch.cuda.memory_allocated(0) / 1024 ** 3
            cached = torch.cuda.memory_reserved(0) / 1024 ** 3
            print(f"  显存占用: {allocated:.2f} GB (缓存: {cached:.2f} GB)")
    else:
        print("⚠️ CUDA 不可用，将使用 CPU 训练（非常慢，不推荐）")

    try:
        import bitsandbytes
        print(f"✅ bitsandbytes 版本: {bitsandbytes.__version__}")
    except ImportError:
        print("❌ bitsandbytes 未安装，QLoRA 需要此库")
        print("  安装命令: pip install bitsandbytes")

    print("=" * 60 + "\n")


# ============================================================
# 模型加载
# ============================================================
def load_model_and_tokenizer():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import get_peft_model, LoraConfig, prepare_model_for_kbit_training

    print("[模型加载] 开始加载模型和分词器...")
    print(f"[模型加载] 模型名称: {config.MODEL_NAME}")

    # 1. 配置 4-bit 量化
    print("[量化配置] 启用 4-bit NF4 量化")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    # 2. 加载分词器
    print("[分词器加载] 加载分词器...")
    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_NAME,
        trust_remote_code=True,
        cache_dir=config.MODEL_CACHE_DIR,
        token=config.HF_TOKEN if config.HF_TOKEN else None,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"  词汇表大小: {len(tokenizer)}")
    print(f"  Pad token: {tokenizer.pad_token}")
    print(f"  Bos token: {tokenizer.bos_token}")
    print(f"  Eos token: {tokenizer.eos_token}")

    # 3. 加载基座模型（4-bit 量化）
    print("[模型加载] 加载基座模型（4-bit 量化）...")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            config.MODEL_NAME,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            cache_dir=config.MODEL_CACHE_DIR,
            token=config.HF_TOKEN if config.HF_TOKEN else None,
            torch_dtype=torch.bfloat16,
        )
        print("  ✅ 4-bit 量化模型加载成功")
    except Exception as e:
        print(f"  ❌ 模型加载失败: {e}")
        raise

    # 4. 准备模型进行 k-bit 训练
    print("[模型准备] 准备模型进行 QLoRA 训练...")
    model = prepare_model_for_kbit_training(model)
    print("  ✅ 模型已准备好进行训练")

    # 5. 配置 LoRA 适配器
    print("[LoRA配置] 配置 LoRA 适配器...")
    print(f"  秩 r: {config.LORA_CONFIG['r']}")
    print(f"  缩放因子 alpha: {config.LORA_CONFIG['lora_alpha']}")
    print(f"  Dropout: {config.LORA_CONFIG['lora_dropout']}")
    print(f"  目标模块: {config.LORA_CONFIG['target_modules']}")

    lora_config = LoraConfig(
        r=config.LORA_CONFIG['r'],
        lora_alpha=config.LORA_CONFIG['lora_alpha'],
        lora_dropout=config.LORA_CONFIG['lora_dropout'],
        bias=config.LORA_CONFIG['bias'],
        task_type=config.LORA_CONFIG['task_type'],
        target_modules=config.LORA_CONFIG['target_modules'],
    )

    model = get_peft_model(model, lora_config)
    print("  ✅ LoRA 适配器已应用")

    # 6. 打印可训练参数统计
    print("\n[参数统计]")
    trainable_params = 0
    all_params = 0
    for _, param in model.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    trainable_pct = 100 * trainable_params / all_params
    print(f"  可训练参数: {trainable_params:,} ({trainable_pct:.2f}%)")
    print(f"  总参数量: {all_params:,}")
    print(f"  模型大小（4-bit）: {all_params * 0.5 / 1e9:.2f} GB")

    model.print_trainable_parameters()

    return model, tokenizer


def load_training_data():
    from datasets import load_dataset

    print("[数据加载] 加载训练数据...")

    train_path = config.PROCESSED_DATA_DIR / "train.json"
    val_path = config.PROCESSED_DATA_DIR / "val.json"

    if not train_path.exists():
        print(f"❌ 训练数据不存在: {train_path}")
        print("[提示] 请先运行 python scripts/prepare_data.py 准备数据")
        raise FileNotFoundError("训练数据不存在")

    data_files = {
        "train": str(train_path),
    }
    if val_path.exists():
        data_files["validation"] = str(val_path)

    dataset = load_dataset(
        "json",
        data_files=data_files,
        keep_in_memory=False,
    )

    # 格式化为 SFTTrainer 需要的 text 字段
    SYSTEM_PROMPT = """你是一位专业的医学问答助手。请根据用户的问题，提供准确、科学、有帮助的医学建议。请注意：
1. 回答应该基于医学知识，但不能替代专业医生的诊断
2. 对于严重症状，建议用户及时就医
3. 用通俗易懂的语言解释医学概念
4. 如有不确定，请明确说明"""

    def format_to_text(example):
        example["text"] = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{example['input']}<|im_end|>\n<|im_start|>assistant\n{example['output']}<|im_end|>"
        return example

    dataset = dataset.map(format_to_text)

    print(f"[数据加载] 训练集大小: {len(dataset['train'])}")
    if "validation" in dataset:
        print(f"[数据加载] 验证集大小: {len(dataset['validation'])}")

    return dataset


def format_prompt_template(sample: Dict) -> str:
    SYSTEM_PROMPT = """你是一位专业的医学问答助手。请根据用户的问题，提供准确、科学、有帮助的医学建议。请注意：
1. 回答应该基于医学知识，但不能替代专业医生的诊断
2. 对于严重症状，建议用户及时就医
3. 用通俗易懂的语言解释医学概念
4. 如有不确定，请明确说明"""

    prompt = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
    prompt += f"<|im_start|>user\n{sample['input']}<|im_end|>\n"
    prompt += f"<|im_start|>assistant\n{sample['output']}<|im_end|>"

    return prompt


def tokenize_function(examples, tokenizer, max_length: int):
    prompts = []
    for i in range(len(examples['input'])):
        sample = {
            'input': examples['input'][i],
            'output': examples['output'][i],
            'instruction': examples.get('instruction', [''])[i] if isinstance(examples.get('instruction'), list) else ''
        }
        prompts.append(format_prompt_template(sample))

    model_inputs = tokenizer(
        prompts,
        max_length=max_length,
        truncation=True,
        padding="max_length",
        return_tensors=None,
    )

    model_inputs["labels"] = model_inputs["input_ids"].copy()

    return model_inputs


def train_model(
        model,
        tokenizer,
        dataset,
        resume_from_checkpoint: Optional[str] = None,
):
    from trl import SFTTrainer
    from transformers import TrainingArguments

    print("[训练] 开始配置训练器...")

    # 限制 tokenizer 最大长度
    tokenizer.model_max_length = config.TRAINING_CONFIG['max_seq_length']

    training_args = TrainingArguments(
        output_dir=str(config.CHECKPOINT_DIR),
        num_train_epochs=config.TRAINING_CONFIG['num_train_epochs'],
        per_device_train_batch_size=config.TRAINING_CONFIG['per_device_train_batch_size'],
        gradient_accumulation_steps=config.TRAINING_CONFIG['gradient_accumulation_steps'],
        learning_rate=config.TRAINING_CONFIG['learning_rate'],
        warmup_ratio=config.TRAINING_CONFIG['warmup_ratio'],
        max_grad_norm=config.TRAINING_CONFIG['max_grad_norm'],
        optim=config.TRAINING_CONFIG['optim'],
        weight_decay=config.TRAINING_CONFIG['weight_decay'],
        lr_scheduler_type=config.TRAINING_CONFIG['lr_scheduler_type'],
        logging_steps=config.TRAINING_CONFIG['logging_steps'],
        save_steps=config.TRAINING_CONFIG['save_steps'],
        fp16=config.TRAINING_CONFIG['fp16'],
        bf16=config.TRAINING_CONFIG['bf16'],
        # 梯度检查点：用计算换显存
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # 评估策略，和 save_strategy 对齐
        eval_strategy="steps",
        eval_steps=config.TRAINING_CONFIG['save_steps'],
        logging_dir=str(config.TRAINING_LOGS_DIR),
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        resume_from_checkpoint=resume_from_checkpoint,
        report_to="none",
    )

    print("[训练器] 创建 SFTTrainer...")
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
        processing_class=tokenizer,
    )

    # 开始训练
    print("\n" + "=" * 60)
    print("开始训练")
    print("=" * 60)
    print(f"训练轮数: {config.TRAINING_CONFIG['num_train_epochs']}")
    print(f"Batch size: {config.TRAINING_CONFIG['per_device_train_batch_size']}")
    effective_batch = config.TRAINING_CONFIG['per_device_train_batch_size'] * config.TRAINING_CONFIG['gradient_accumulation_steps']
    print(f"有效 Batch size: {config.TRAINING_CONFIG['per_device_train_batch_size']} × {config.TRAINING_CONFIG['gradient_accumulation_steps']} = {effective_batch}")
    print(f"学习率: {config.TRAINING_CONFIG['learning_rate']}")
    print(f"最大序列长度: {config.TRAINING_CONFIG['max_seq_length']}")
    print(f"梯度检查点: 已开启（节省显存）")
    print("=" * 60 + "\n")

    train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    # 保存模型
    # 保存模型
    print("\n[保存] 保存 LoRA 权重...")
    trainer.save_model()
    tokenizer.save_pretrained(config.CHECKPOINT_DIR)

    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    print("\n" + "=" * 60)
    print("训练完成！")
    print("=" * 60)
    print(f"最终训练 Loss: {metrics.get('train_loss', 'N/A'):.4f}")
    print(f"总训练步数: {metrics.get('train_steps', 'N/A')}")
    print(f"LoRA 权重保存位置: {config.CHECKPOINT_DIR}")
    print("=" * 60 + "\n")

    return train_result


def save_training_summary():
    summary = {
        "model_name": config.MODEL_NAME,
        "lora_config": config.LORA_CONFIG,
        "quantization_config": config.QUANTIZATION_CONFIG,
        "training_config": config.TRAINING_CONFIG,
        "data_config": config.DATA_CONFIG,
    }

    summary_path = config.OUTPUT_DIR / "training_summary.json"
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[保存] 训练配置摘要: {summary_path}")


# ============================================================
# 主函数
# ============================================================
def main():
    import argparse

    parser = argparse.ArgumentParser(description="QLoRA 微调医学问答模型")
    parser.add_argument(
        "--resume", action="store_true",
        help="从最新检查点恢复训练"
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="从指定检查点恢复训练"
    )
    parser.add_argument(
        "--skip-data-prep", action="store_true",
        help="跳过数据准备步骤（假设数据已准备好）"
    )
    args = parser.parse_args()

    config.print_config()

    check_environment()

    # 确定恢复点
    resume_path = None
    if args.resume:
        checkpoints = list(config.CHECKPOINT_DIR.glob("checkpoint-*"))
        if checkpoints:
            latest = max(checkpoints, key=lambda p: p.stat().st_mtime)
            resume_path = str(latest)
            print(f"[恢复] 从检查点恢复: {resume_path}")
        else:
            print("[警告] 未找到检查点，将从头开始训练")
    elif args.checkpoint:
        resume_path = args.checkpoint
        print(f"[恢复] 从指定检查点恢复: {resume_path}")

    try:
        # 1. 准备数据
        if not args.skip_data_prep:
            print("\n[步骤 1/4] 准备数据...")
            from scripts.prepare_data import prepare_data
            prepare_data(use_local=True)
        else:
            print("\n[步骤 1/4] 跳过数据准备")

        # 2. 先加载数据（模型还没加载，内存充裕）
        print("\n[步骤 2/4] 加载训练数据...")
        dataset = load_training_data()

        # 3. 再加载模型
        print("\n[步骤 3/4] 加载模型...")
        model, tokenizer = load_model_and_tokenizer()

        # 4. 开始训练
        print("\n[步骤 4/4] 开始训练...")
        train_model(model, tokenizer, dataset, resume_from_checkpoint=resume_path)

        # 5. 保存摘要
        save_training_summary()

        print("\n✅ 微调完成！")
        print(f"LoRA 权重保存在: {config.CHECKPOINT_DIR}")
        print(f"可以使用 scripts/inference.py 进行推理测试")

    except KeyboardInterrupt:
        print("\n⚠️ 训练被用户中断")
        print("检查点已保存，可以稍后恢复训练")
    except Exception as e:
        print(f"\n❌ 训练出错: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()