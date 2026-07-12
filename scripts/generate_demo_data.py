#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成 Streamlit 演示所需的预计算数据
运行: $env:PYTHONUTF8="1"; $env:HF_DATASETS_OFFLINE="1"; python scripts/generate_demo_data.py
"""

import os
import sys
import json
import torch
from pathlib import Path
from datetime import datetime

os.environ["PYTHONUTF8"] = "1"

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config

# ============================================================
# 13 道预设医学问题（覆盖多科室）
# ============================================================
QUESTIONS = [
    {"id": 1,  "category": "内科",   "question": "感冒发烧38.5度应该怎么处理？"},
    {"id": 2,  "category": "内科",   "question": "高血压患者在饮食上需要注意什么？"},
    {"id": 3,  "category": "内科",   "question": "糖尿病患者可以吃水果吗？"},
    {"id": 4,  "category": "外科",   "question": "手被烫伤了应该怎么处理？"},
    {"id": 5,  "category": "外科",   "question": "扭伤后应该冰敷还是热敷？"},
    {"id": 6,  "category": "儿科",   "question": "宝宝发烧到38度需要立刻去医院吗？"},
    {"id": 7,  "category": "儿科",   "question": "孩子经常咳嗽是什么原因？"},
    {"id": 8,  "category": "妇科",   "question": "月经不调应该怎么调理？"},
    {"id": 9,  "category": "皮肤科", "question": "皮肤过敏应该如何处理？"},
    {"id": 10, "category": "中医",   "question": "湿气重有哪些表现？应该如何调理？"},
    {"id": 11, "category": "内科",   "question": "经常头痛可能是什么原因？"},
    {"id": 12, "category": "内科",   "question": "胃酸过多应该怎么缓解？"},
    {"id": 13, "category": "内科",   "question": "失眠应该怎么调理？"},
]

SYSTEM_PROMPT = """你是一位专业的医学问答助手。请根据用户的问题，提供准确、科学、有帮助的医学建议。请注意：
1. 回答应该基于医学知识，但不能替代专业医生的诊断
2. 对于严重症状，建议用户及时就医
3. 用通俗易懂的语言解释医学概念
4. 如有不确定，请明确说明"""


def build_prompt(question: str) -> str:
    prompt = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
    prompt += f"<|im_start|>user\n{question}<|im_end|>\n"
    prompt += "<|im_start|>assistant\n"
    return prompt


def generate_response(model, tokenizer, question: str, max_new_tokens=512) -> str:
    prompt = build_prompt(question)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )
    return response.strip()


def main():
    print("=" * 70)
    print("  生成 Streamlit 演示数据")
    print("=" * 70)

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    # ----------------------------------------------------------
    # 1. 加载基座模型
    # ----------------------------------------------------------
    print("\n[1/4] 加载基座模型...")
    base_tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_NAME,
        trust_remote_code=True,
        cache_dir=config.MODEL_CACHE_DIR,
    )
    if base_tokenizer.pad_token is None:
        base_tokenizer.pad_token = base_tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        cache_dir=config.MODEL_CACHE_DIR,
        torch_dtype=torch.bfloat16,
    )
    base_model.eval()
    print("  基座模型加载成功")

    # ----------------------------------------------------------
    # 2. 加载微调模型（优先合并模型）
    # ----------------------------------------------------------
    print("\n[2/4] 加载微调模型...")
    merged_path = getattr(config, "MERGED_MODEL_DIR", config.OUTPUT_DIR / "merged_model")

    if (merged_path / "model.safetensors").exists() or (merged_path / "model.bin").exists():
        print(f"  检测到合并模型: {merged_path}")
        ft_tokenizer = AutoTokenizer.from_pretrained(str(merged_path), trust_remote_code=True)
        ft_model = AutoModelForCausalLM.from_pretrained(
            str(merged_path),
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
    else:
        # 回退到 LoRA 权重
        lora_path = None
        if (config.CHECKPOINT_DIR / "adapter_model.safetensors").exists():
            lora_path = config.CHECKPOINT_DIR
        elif (config.CHECKPOINT_DIR / "adapter_model.bin").exists():
            lora_path = config.CHECKPOINT_DIR
        else:
            adapters = list(config.CHECKPOINT_DIR.glob("*/adapter_model.safetensors"))
            if not adapters:
                adapters = list(config.CHECKPOINT_DIR.glob("*/adapter_model.bin"))
            if adapters:
                lora_path = adapters[0].parent

        if lora_path is None:
            print("  未找到微调模型，请先运行 merge_lora.py")
            return

        print(f"  使用 LoRA 权重: {lora_path}")
        from peft import PeftModel
        ft_tokenizer = AutoTokenizer.from_pretrained(
            config.MODEL_NAME, trust_remote_code=True, cache_dir=config.MODEL_CACHE_DIR,
        )
        base_for_lora = AutoModelForCausalLM.from_pretrained(
            config.MODEL_NAME,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            cache_dir=config.MODEL_CACHE_DIR,
            torch_dtype=torch.bfloat16,
        )
        ft_model = PeftModel.from_pretrained(base_for_lora, str(lora_path))

    if ft_tokenizer.pad_token is None:
        ft_tokenizer.pad_token = ft_tokenizer.eos_token
    ft_model.eval()
    print("  微调模型加载成功")

    # ----------------------------------------------------------
    # 3. 生成对比数据
    # ----------------------------------------------------------
    print(f"\n[3/4] 生成 {len(QUESTIONS)} 题对比数据...")
    comparisons = []
    for i, q in enumerate(QUESTIONS):
        print(f"  [{i+1}/{len(QUESTIONS)}] {q['question'][:25]}...")
        base_resp = generate_response(base_model, base_tokenizer, q["question"])
        ft_resp = generate_response(ft_model, ft_tokenizer, q["question"])
        comparisons.append({
            "id": q["id"],
            "category": q["category"],
            "question": q["question"],
            "base_response": base_resp,
            "finetuned_response": ft_resp,
            "base_length": len(base_resp),
            "finetuned_length": len(ft_resp),
        })

    # ----------------------------------------------------------
    # 4. 收集训练日志与配置
    # ----------------------------------------------------------
    print("\n[4/4] 收集训练日志和配置...")

    # 训练日志
    loss_curve = []
    eval_loss_curve = []
    log_file = config.TRAINING_LOGS_DIR / "trainer_state.json"
    training_meta = {}
    if log_file.exists():
        with open(log_file, "r", encoding="utf-8") as f:
            state = json.load(f)
        for entry in state.get("log_history", []):
            if "loss" in entry and "step" in entry:
                loss_curve.append({
                    "step": entry["step"],
                    "loss": round(entry["loss"], 4),
                    "epoch": round(entry.get("epoch", 0), 2),
                })
            if "eval_loss" in entry and "step" in entry:
                eval_loss_curve.append({
                    "step": entry["step"],
                    "eval_loss": round(entry["eval_loss"], 4),
                    "epoch": round(entry.get("epoch", 0), 2),
                })
        training_meta = {
            "total_steps": state.get("global_step", 0),
            "max_steps": state.get("max_steps", 0),
            "num_train_epochs": state.get("num_train_epochs", 3),
        }

    # LoRA 配置
    lora_config = None
    adapter_cfg = config.CHECKPOINT_DIR / "adapter_config.json"
    if adapter_cfg.exists():
        with open(adapter_cfg, "r", encoding="utf-8") as f:
            lora_config = json.load(f)

    # 训练配置（从 config 读取，兼容可能缺失的 key）
    tc = getattr(config, "TRAINING_CONFIG", {})
    training_config = {
        "num_train_epochs": tc.get("num_train_epochs", 3),
        "per_device_train_batch_size": tc.get("per_device_train_batch_size", 1),
        "learning_rate": tc.get("learning_rate", 2e-4),
        "gradient_accumulation_steps": tc.get("gradient_accumulation_steps", 16),
        "warmup_ratio": tc.get("warmup_ratio", 0.1),
        "max_seq_length": tc.get("max_seq_length", 512),
    }

    # ----------------------------------------------------------
    # 保存
    # ----------------------------------------------------------
    demo_data = {
        "metadata": {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "base_model": str(config.MODEL_NAME),
            "num_questions": len(QUESTIONS),
            "categories": sorted(set(q["category"] for q in QUESTIONS)),
            "final_train_loss": loss_curve[-1]["loss"] if loss_curve else None,
            "final_eval_loss": eval_loss_curve[-1]["eval_loss"] if eval_loss_curve else None,
            **training_meta,
        },
        "comparisons": comparisons,
        "loss_curve": loss_curve,
        "eval_loss_curve": eval_loss_curve,
        "lora_config": lora_config,
        "training_config": training_config,
    }

    output_path = config.OUTPUT_DIR / "demo_data.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(demo_data, f, ensure_ascii=False, indent=2)

    print(f"\n  演示数据已保存: {output_path}")
    print(f"  - 对比题目: {len(comparisons)} 题")
    print(f"  - Loss 数据点: {len(loss_curve)}")
    print(f"  - Eval 数据点: {len(eval_loss_curve)}")
    print("\n下一步: streamlit run app.py")


if __name__ == "__main__":
    main()
