#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
一键部署脚本 - 自动生成医学问答助手QLoRA微调项目的所有文件
用法: python setup.py
"""

import os
from pathlib import Path

PROJECT_NAME = "medical-qa-lora"

# ============================================================
# 文件内容定义
# ============================================================

FILES = {}

# -------------------- config.py --------------------
FILES["config.py"] = r'''#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
配置文件 - 集中管理所有超参数和路径配置
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).parent
print(f"[配置] 项目根目录: {PROJECT_ROOT}")

HF_TOKEN = os.getenv("HF_TOKEN", "")
if HF_TOKEN:
    print("[配置] 已加载 HuggingFace Token")
else:
    print("[配置] 未设置 HF_TOKEN，将使用匿名下载")

HF_ENDPOINT = os.getenv("HF_ENDPOINT", "https://huggingface.co")
print(f"[配置] HuggingFace 端点: {HF_ENDPOINT}")

MODEL_CACHE_DIR = PROJECT_ROOT / "model_cache"
MODEL_CACHE_DIR.mkdir(exist_ok=True)

DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

PROCESSED_DATA_DIR = DATA_DIR / "processed"
PROCESSED_DATA_DIR.mkdir(exist_ok=True)

SAMPLE_DATA_PATH = DATA_DIR / "sample.json"

OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)

MERGED_MODEL_DIR = OUTPUT_DIR / "merged_model"
MERGED_MODEL_DIR.mkdir(exist_ok=True)

TRAINING_LOGS_DIR = OUTPUT_DIR / "training_logs"
TRAINING_LOGS_DIR.mkdir(exist_ok=True)

# ============================================================
# 模型配置 - Qwen2.5-7B-Instruct
# ============================================================
# 70亿参数中文指令模型，13.9GB显存 + QLoRA(4-bit量化) 完全够用
# 面试要点：在消费级显卡上用QLoRA微调7B模型，比1.5B更有说服力
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

MODEL_DOWNLOAD_CONFIG = {
    "cache_dir": str(MODEL_CACHE_DIR),
    "token": HF_TOKEN if HF_TOKEN else None,
    "local_files_only": False,
}

# ============================================================
# QLoRA/LoRA 配置
# ============================================================
LORA_CONFIG = {
    "r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "bias": "lora_only",
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "task_type": "CAUSAL_LM",
}

# ============================================================
# 4-bit 量化配置
# ============================================================
QUANTIZATION_CONFIG = {
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_compute_dtype": "bfloat16",
    "bnb_4bit_use_double_quant": True,
}

# ============================================================
# 训练配置
# ============================================================
TRAINING_CONFIG = {
    "num_train_epochs": 3,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 8,
    "learning_rate": 2e-4,
    "warmup_ratio": 0.1,
    "max_seq_length": 512,
    "max_grad_norm": 0.3,
    "optim": "adamw_torch",
    "weight_decay": 0.01,
    "lr_scheduler_type": "cosine",
    "logging_steps": 10,
    "save_steps": 100,
    "fp16": False,
    "bf16": True,
}

# ============================================================
# 推理配置
# ============================================================
INFERENCE_CONFIG = {
    "max_new_tokens": 256,
    "temperature": 0.7,
    "top_p": 0.9,
    "repetition_penalty": 1.1,
}

# ============================================================
# 数据配置
# ============================================================
DATA_CONFIG = {
    "hf_dataset_name": "shibing624/medical",
    "train_ratio": 0.9,
    "seed": 42,
}

# ============================================================
# Streamlit 配置
# ============================================================
STREAMLIT_CONFIG = {
    "page_title": "🏥 医学问答助手 - 模型对比演示",
    "page_icon": "🏥",
    "layout": "wide",
    "initial_sidebar_state": "expanded",
}


def get_training_arguments():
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
    print_config()
    print("[配置] config.py 测试通过！")
'''

# -------------------- .env.example --------------------
FILES[".env.example"] = r'''# HuggingFace Token（可选，用于下载私有模型）
HF_TOKEN=

# HuggingFace 镜像（国内加速，推荐）
HF_ENDPOINT=https://hf-mirror.com
'''

# -------------------- .gitignore --------------------
FILES[".gitignore"] = r'''# Python
__pycache__/
*.py[cod]
*.so
.Python
venv/
env/
.venv/

# IDE
.idea/
.vscode/

# 模型和缓存
model_cache/
*.bin
*.safetensors
*.pt
*.pth

# 数据和输出
data/processed/
output/

# 环境变量
.env
.env.local

# 日志
*.log
tensorboard/

# OS
.DS_Store
Thumbs.db
Desktop.ini
'''

# -------------------- requirements.txt --------------------
FILES["requirements.txt"] = r'''torch>=2.1.0
transformers>=4.40.0
peft>=0.10.0
accelerate>=0.27.0
datasets>=2.18.0
bitsandbytes>=0.43.0
trl>=0.8.0
streamlit>=1.30.0
python-dotenv>=1.0.0
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
tqdm>=4.66.0
requests>=2.31.0
scipy>=1.11.0
huggingface-hub>=0.20.0
'''

# -------------------- scripts/prepare_data.py --------------------
FILES["scripts/prepare_data.py"] = r'''#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据准备脚本 - 下载/加载医学问答数据，转换为instruction格式
"""

import os
import sys
import json
import random
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

try:
    from datasets import load_dataset, DatasetDict
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False


def set_seed(seed=42):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_local_data(file_path):
    print(f"[数据] 从本地加载: {file_path}")
    if not file_path.exists():
        print(f"[错误] 文件不存在: {file_path}")
        return []
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    valid = [item for item in data if all(k in item for k in ['instruction', 'input', 'output'])]
    print(f"[数据] 加载 {len(valid)} 条有效数据")
    return valid


def load_hf_dataset(dataset_name):
    if not HF_AVAILABLE:
        return []
    print(f"[数据] 从HuggingFace下载: {dataset_name}")
    try:
        dataset = load_dataset(dataset_name)
        data_list = []
        for item in dataset['train'] if 'train' in dataset else dataset:
            if 'instruction' in item and 'output' in item:
                data_list.append({'instruction': item['instruction'], 'input': item.get('input', ''), 'output': item['output']})
            elif 'question' in item and 'answer' in item:
                data_list.append({'instruction': '你是专业的医学问答助手，请根据问题给出准确的医学建议。', 'input': item['question'], 'output': item['answer']})
        print(f"[数据] 提取 {len(data_list)} 条")
        return data_list
    except Exception as e:
        print(f"[错误] HuggingFace加载失败: {e}")
        return []


def split_data(data_list, train_ratio=0.9, seed=42):
    set_seed(seed)
    shuffled = data_list.copy()
    random.shuffle(shuffled)
    idx = int(len(shuffled) * train_ratio)
    return shuffled[:idx], shuffled[idx:]


def prepare_data(use_local=False):
    print("\n" + "="*60)
    print("准备微调数据")
    print("="*60)
    set_seed(config.DATA_CONFIG['seed'])

    if use_local:
        raw = load_local_data(config.SAMPLE_DATA_PATH)
    else:
        raw = load_hf_dataset(config.DATA_CONFIG['hf_dataset_name'])
        if not raw:
            print("[回退] 使用本地数据")
            raw = load_local_data(config.SAMPLE_DATA_PATH)

    if not raw:
        print("[错误] 无数据可用！")
        sys.exit(1)

    train_data, val_data = split_data(raw, config.DATA_CONFIG['train_ratio'], config.DATA_CONFIG['seed'])

    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.PROCESSED_DATA_DIR / "train.json", 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    with open(config.PROCESSED_DATA_DIR / "val.json", 'w', encoding='utf-8') as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 数据准备完成: 训练集 {len(train_data)} 条, 验证集 {len(val_data)} 条")
    print(f"   数据位置: {config.PROCESSED_DATA_DIR}")
    return {'train': train_data, 'val': val_data}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true", help="使用本地数据")
    args = parser.parse_args()
    prepare_data(use_local=args.local)
'''

# -------------------- scripts/finetune.py --------------------
FILES["scripts/finetune.py"] = r'''#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
核心微调脚本 - QLoRA微调医学问答模型
"""

import os
import sys
import json
import torch
from pathlib import Path
from typing import Optional, Dict

sys.path.insert(0, str(Path(__file__).parent.parent))
import config


def check_environment():
    print("\n" + "="*60)
    print("环境检查")
    print("="*60)
    print(f"PyTorch: {torch.__version__}")
    if torch.cuda.is_available():
        print(f"✅ CUDA: {torch.cuda.get_device_name(0)}")
        print(f"   显存: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB" if hasattr(torch.cuda.get_device_properties(0), 'total_mem') else f"   显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("⚠️ CUDA不可用")
    try:
        import bitsandbytes
        print(f"✅ bitsandbytes: {bitsandbytes.__version__}")
    except ImportError:
        print("❌ bitsandbytes未安装")
    print("="*60 + "\n")


SYSTEM_PROMPT = """你是一位专业的医学问答助手。请根据用户的问题，提供准确、科学、有帮助的医学建议。请注意：
1. 回答应该基于医学知识，但不能替代专业医生的诊断
2. 对于严重症状，建议用户及时就医
3. 用通俗易懂的语言解释医学概念
4. 如有不确定，请明确说明"""


def format_prompt(sample):
    prompt = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
    prompt += f"<|im_start|>user\n{sample['input']}<|im_end|>\n"
    prompt += f"<|im_start|>assistant\n{sample['output']}<|im_end|>"
    return prompt


def load_model_and_tokenizer():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import get_peft_model, LoraConfig, prepare_model_for_kbit_training

    print(f"[模型] 加载 {config.MODEL_NAME}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_NAME, trust_remote_code=True,
        cache_dir=config.MODEL_CACHE_DIR,
        token=config.HF_TOKEN if config.HF_TOKEN else None,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME, quantization_config=bnb_config,
        device_map="auto", trust_remote_code=True,
        cache_dir=config.MODEL_CACHE_DIR,
        token=config.HF_TOKEN if config.HF_TOKEN else None,
        torch_dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=config.LORA_CONFIG['r'],
        lora_alpha=config.LORA_CONFIG['lora_alpha'],
        lora_dropout=config.LORA_CONFIG['lora_dropout'],
        bias=config.LORA_CONFIG['bias'],
        task_type=config.LORA_CONFIG['task_type'],
        target_modules=config.LORA_CONFIG['target_modules'],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model, tokenizer


def load_training_data():
    from datasets import load_dataset
    train_path = config.PROCESSED_DATA_DIR / "train.json"
    val_path = config.PROCESSED_DATA_DIR / "val.json"
    if not train_path.exists():
        raise FileNotFoundError(f"训练数据不存在: {train_path}，请先运行 prepare_data.py")
    dataset = load_dataset("json", data_files={
        "train": str(train_path),
        "validation": str(val_path) if val_path.exists() else None,
    })
    print(f"[数据] 训练集: {len(dataset['train'])}")
    return dataset


def train_model(model, tokenizer, dataset, resume_from_checkpoint=None):
    from trl import SFTTrainer
    from transformers import TrainingArguments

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
        logging_dir=str(config.TRAINING_LOGS_DIR),
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        resume_from_checkpoint=resume_from_checkpoint,
        report_to="tensorboard",
    )

    trainer = SFTTrainer(
        model=model, args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
        tokenizer=tokenizer,
        max_seq_length=config.TRAINING_CONFIG['max_seq_length'],
        formatting_func=lambda x: format_prompt(x),
    )

    print("\n" + "="*60)
    print("开始训练")
    print("="*60)
    print(f"有效Batch: {config.TRAINING_CONFIG['per_device_train_batch_size']} x {config.TRAINING_CONFIG['gradient_accumulation_steps']}")
    print("="*60 + "\n")

    train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model()
    trainer.tokenizer.save_pretrained(config.CHECKPOINT_DIR)

    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    print(f"\n✅ 训练完成! Loss: {metrics.get('train_loss', 'N/A'):.4f}")
    return train_result


def main():
    import argparse
    parser = argparse.ArgumentParser(description="QLoRA微调医学问答模型")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--skip-data-prep", action="store_true")
    args = parser.parse_args()

    config.print_config()
    check_environment()

    resume_path = None
    if args.resume:
        checkpoints = list(config.CHECKPOINT_DIR.glob("checkpoint-*"))
        if checkpoints:
            resume_path = str(max(checkpoints, key=lambda p: p.stat().st_mtime))
    elif args.checkpoint:
        resume_path = args.checkpoint

    try:
        if not args.skip_data_prep:
            from scripts.prepare_data import prepare_data
            prepare_data(use_local=True)
        model, tokenizer = load_model_and_tokenizer()
        dataset = load_training_data()
        train_model(model, tokenizer, dataset, resume_from_checkpoint=resume_path)
    except KeyboardInterrupt:
        print("\n⚠️ 训练中断，检查点已保存")
    except Exception as e:
        print(f"\n❌ 训练出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
'''

# -------------------- scripts/inference.py --------------------
FILES["scripts/inference.py"] = r'''#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
推理对比脚本 - 对比基座模型和微调模型
"""

import sys
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

SYSTEM_PROMPT = """你是一位专业的医学问答助手。请根据用户的问题，提供准确、科学、有帮助的医学建议。请注意：
1. 回答应该基于医学知识，但不能替代专业医生的诊断
2. 对于严重症状，建议用户及时就医
3. 用通俗易懂的语言解释医学概念
4. 如有不确定，请明确说明"""


def load_base_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    print("[加载] 基座模型...")
    bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME, trust_remote_code=True, cache_dir=config.MODEL_CACHE_DIR, token=config.HF_TOKEN or None)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(config.MODEL_NAME, quantization_config=bnb_config, device_map="auto", trust_remote_code=True, cache_dir=config.MODEL_CACHE_DIR, token=config.HF_TOKEN or None, torch_dtype=torch.bfloat16)
    model.eval()
    return model, tokenizer


def load_finetuned_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    print("[加载] 微调模型...")
    lora_path = config.CHECKPOINT_DIR
    adapter = lora_path / "adapter_model.safetensors"
    if not adapter.exists():
        adapter = lora_path / "adapter_model.bin"
    if not adapter.exists():
        adapters = list(lora_path.glob("*/adapter_model.safetensors")) + list(lora_path.glob("*/adapter_model.bin"))
        if not adapters:
            raise FileNotFoundError("未找到LoRA权重")
        adapter = adapters[0]
    bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME, trust_remote_code=True, cache_dir=config.MODEL_CACHE_DIR, token=config.HF_TOKEN or None)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(config.MODEL_NAME, quantization_config=bnb_config, device_map="auto", trust_remote_code=True, cache_dir=config.MODEL_CACHE_DIR, token=config.HF_TOKEN or None, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, str(adapter.parent), is_trainable=False)
    model.eval()
    return model, tokenizer


def build_prompt(question):
    return f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"


def generate_response(model, tokenizer, question):
    prompt = build_prompt(question)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.7, top_p=0.9, do_sample=True, repetition_penalty=1.1, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


PRESET_QUESTIONS = [
    "感冒发烧38.5度应该怎么处理？",
    "高血压患者饮食需要注意什么？",
    "宝宝发烧到38度需要立刻去医院吗？",
    "皮肤过敏应该如何处理？",
    "湿气重有哪些表现？应该如何调理？",
]


def compare_models():
    print("="*60)
    print("🏥 医学问答模型对比")
    print("="*60)
    base_model, base_tok = load_base_model()
    lora_exists = (config.CHECKPOINT_DIR / "adapter_model.safetensors").exists() or (config.CHECKPOINT_DIR / "adapter_model.bin").exists() or any(config.CHECKPOINT_DIR.glob("*/adapter_model.*"))
    ft_model, ft_tok = load_finetuned_model() if lora_exists else (None, None)

    for i, q in enumerate(PRESET_QUESTIONS, 1):
        print(f"\n--- 问题 {i} ---")
        print(f"Q: {q}")
        print(f"\n[基座模型]: {generate_response(base_model, base_tok, q)[:300]}...")
        if ft_model:
            print(f"\n[微调模型]: {generate_response(ft_model, ft_tok, q)[:300]}...")
        print()


def interactive():
    print("💬 交互模式 (输入quit退出)")
    base_model, base_tok = load_base_model()
    lora_exists = (config.CHECKPOINT_DIR / "adapter_model.safetensors").exists() or (config.CHECKPOINT_DIR / "adapter_model.bin").exists() or any(config.CHECKPOINT_DIR.glob("*/adapter_model.*"))
    ft_model, ft_tok = load_finetuned_model() if lora_exists else (None, None)
    while True:
        q = input("\n问题: ").strip()
        if q.lower() in ['quit', 'q', 'exit']:
            break
        if not q:
            continue
        print(f"\n[基座]: {generate_response(base_model, base_tok, q)}")
        if ft_model:
            print(f"\n[微调]: {generate_response(ft_model, ft_tok, q)}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--interactive", action="store_true")
    args = parser.parse_args()
    if args.interactive:
        interactive()
    else:
        compare_models()
'''

# -------------------- scripts/merge_lora.py --------------------
FILES["scripts/merge_lora.py"] = r'''#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LoRA权重合并 - 合并LoRA权重回基座模型
"""

import sys
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config


def find_lora_checkpoint():
    if (config.CHECKPOINT_DIR / "adapter_model.safetensors").exists() or (config.CHECKPOINT_DIR / "adapter_model.bin").exists():
        return config.CHECKPOINT_DIR
    for subdir in config.CHECKPOINT_DIR.iterdir():
        if subdir.is_dir() and ((subdir / "adapter_model.safetensors").exists() or (subdir / "adapter_model.bin").exists()):
            return subdir
    raise FileNotFoundError(f"未找到LoRA权重: {config.CHECKPOINT_DIR}")


def merge_and_save():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    print("[1/4] 查找LoRA检查点...")
    lora_ckpt = find_lora_checkpoint()
    print(f"   路径: {lora_ckpt}")

    print("[2/4] 加载基座模型...")
    bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    base_model = AutoModelForCausalLM.from_pretrained(config.MODEL_NAME, quantization_config=bnb_config, device_map="cpu", trust_remote_code=True, cache_dir=config.MODEL_CACHE_DIR, token=config.HF_TOKEN or None, torch_dtype=torch.bfloat16)

    print("[3/4] 加载LoRA权重...")
    model = PeftModel.from_pretrained(base_model, str(lora_ckpt), is_trainable=False)

    print("[4/4] 合并权重...")
    merged = model.merge_and_unload()

    config.MERGED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(config.MERGED_MODEL_DIR), safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME, trust_remote_code=True, cache_dir=config.MODEL_CACHE_DIR, token=config.HF_TOKEN or None)
    tokenizer.save_pretrained(str(config.MERGED_MODEL_DIR))

    print(f"\n✅ 合并完成! 模型保存在: {config.MERGED_MODEL_DIR}")


if __name__ == "__main__":
    lora_exists = (config.CHECKPOINT_DIR / "adapter_model.safetensors").exists() or (config.CHECKPOINT_DIR / "adapter_model.bin").exists() or any(config.CHECKPOINT_DIR.glob("*/adapter_model.*"))
    if not lora_exists:
        print("❌ 未找到LoRA权重，请先运行 finetune.py")
    else:
        merge_and_save()
'''


# ============================================================
# 部署逻辑
# ============================================================

def create_project():
    project_dir = Path(PROJECT_NAME)
    project_dir.mkdir(exist_ok=True)

    # 创建子目录
    (project_dir / "scripts").mkdir(exist_ok=True)
    (project_dir / "data").mkdir(exist_ok=True)
    (project_dir / "model_cache").mkdir(exist_ok=True)
    (project_dir / "output" / "checkpoints").mkdir(parents=True, exist_ok=True)
    (project_dir / "output" / "merged_model").mkdir(parents=True, exist_ok=True)
    (project_dir / "output" / "training_logs").mkdir(parents=True, exist_ok=True)

    # 写入所有文件
    for rel_path, content in FILES.items():
        file_path = project_dir / rel_path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content.lstrip('\n'))
        print(f"  ✅ {rel_path}")

    # 复制 sample.json 数据
    sample_src = Path(__file__).parent / "data" / "sample.json"
    sample_dst = project_dir / "data" / "sample.json"
    if sample_src.exists():
        import shutil
        shutil.copy2(sample_src, sample_dst)
        print(f"  ✅ data/sample.json (复制)")
    else:
        print(f"  ⚠️ data/sample.json 未找到源文件，请手动放入")

    print(f"\n{'='*50}")
    print(f"✅ 项目已创建: {project_dir.resolve()}")
    print(f"{'='*50}")
    print(f"""
下一步:
1. cd {PROJECT_NAME}
2. pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
3. 设置HuggingFace镜像:
   Windows: $env:HF_ENDPOINT = "https://hf-mirror.com"
   Linux:   export HF_ENDPOINT=https://hf-mirror.com
4. python scripts/prepare_data.py --local
5. python scripts/finetune.py
6. streamlit run app.py
""")


if __name__ == "__main__":
    create_project()
