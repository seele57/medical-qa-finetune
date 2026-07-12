#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
=================================================================
推理对比脚本 - inference.py
=================================================================
功能：
1. 优先加载合并模型（output/merged_model/）
2. 回退加载基座+LoRA（output/checkpoints/）
3. 对同一组医学问题，对比微调前后效果
4. 生成对比表格（markdown 格式）
5. 支持交互式问答测试

使用方法：
python scripts/inference.py              # 使用预设问题
python scripts/inference.py --interactive # 交互式问答
python scripts/inference.py --compare     # 对比两个模型
"""

import os
import sys
import torch
from pathlib import Path
from typing import Optional, List, Dict

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))
import config


# ============================================================
# 辅助函数
# ============================================================

def print_separator():
    """打印分隔线"""
    print("\n" + "="*70)
    print("="*70 + "\n")


def check_merged_model():
    """检查合并模型是否存在（优先使用）"""
    merged_dir = config.MERGED_MODEL_DIR
    if merged_dir.exists() and (merged_dir / "model.safetensors").exists():
        return merged_dir
    # 也检查 model.bin
    if merged_dir.exists() and (merged_dir / "model.bin").exists():
        return merged_dir
    return None


def check_lora_weights():
    """检查 LoRA 权重是否存在"""
    checkpoint_dir = config.CHECKPOINT_DIR
    # 直接在目录下找
    for name in ["adapter_model.safetensors", "adapter_model.bin"]:
        if (checkpoint_dir / name).exists():
            return checkpoint_dir
    # 在子目录中找
    for name in ["adapter_model.safetensors", "adapter_model.bin"]:
        adapters = list(checkpoint_dir.glob(f"*/{name}"))
        if adapters:
            return adapters[0].parent
    return None


def load_base_model():
    """
    加载基座模型（未微调）
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print("[加载] 正在加载基座模型（未微调）...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_NAME,
        trust_remote_code=True,
        cache_dir=config.MODEL_CACHE_DIR,
        token=config.HF_TOKEN if config.HF_TOKEN else None,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        cache_dir=config.MODEL_CACHE_DIR,
        token=config.HF_TOKEN if config.HF_TOKEN else None,
        torch_dtype=torch.bfloat16,
    )
    model.eval()
    print(" ✅ 基座模型加载成功\n")
    return model, tokenizer


def load_finetuned_model():
    """
    加载微调后的模型
    优先级：合并模型 > 基座+LoRA
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    # --- 优先尝试加载合并模型 ---
    merged_path = check_merged_model()
    if merged_path:
        print(f"[加载] 检测到合并模型，直接加载: {merged_path}")
        tokenizer = AutoTokenizer.from_pretrained(
            str(merged_path),
            trust_remote_code=True,
            token=config.HF_TOKEN if config.HF_TOKEN else None,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            str(merged_path),
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
        model.eval()
        print(" ✅ 合并模型加载成功\n")
        return model, tokenizer

    # --- 回退：基座 + LoRA ---
    from peft import PeftModel

    lora_path = check_lora_weights()
    if not lora_path:
        raise FileNotFoundError(
            f"❌ 未找到微调模型\n"
            f"请先运行 python scripts/finetune.py 或 python scripts/merge_lora.py"
        )

    print(f"[加载] 加载基座 + LoRA: {lora_path}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_NAME,
        trust_remote_code=True,
        cache_dir=config.MODEL_CACHE_DIR,
        token=config.HF_TOKEN if config.HF_TOKEN else None,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        cache_dir=config.MODEL_CACHE_DIR,
        token=config.HF_TOKEN if config.HF_TOKEN else None,
        torch_dtype=torch.bfloat16,
    )

    model = PeftModel.from_pretrained(
        base_model,
        str(lora_path),
        is_trainable=False,
    )
    model.eval()
    print(" ✅ 微调模型（基座+LoRA）加载成功\n")
    return model, tokenizer


def build_prompt(question: str) -> str:
    """构建输入提示"""
    SYSTEM_PROMPT = """你是一位专业的医学问答助手。请根据用户的问题，提供准确、科学、有帮助的医学建议。请注意：
1. 回答应该基于医学知识，但不能替代专业医生的诊断
2. 对于严重症状，建议用户及时就医
3. 用通俗易懂的语言解释医学概念
4. 如有不确定，请明确说明"""

    prompt = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
    prompt += f"<|im_start|>user\n{question}<|im_end|>\n"
    prompt += "<|im_start|>assistant\n"
    return prompt


def generate_response(
    model,
    tokenizer,
    question: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> str:
    """生成回答"""
    prompt = build_prompt(question)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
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


def format_comparison_table(
    question: str,
    base_response: str,
    finetuned_response: str
) -> str:
    """格式化对比表格为 Markdown"""
    def escape(text):
        return text.replace("|", "\\|").replace("\n", "")

    table = f"""
## 问题
**{escape(question)}**

## 对比结果

| 模型 | 回答 |
|:-----|:-----|
| **基座模型** (未微调) | {escape(base_response[:500])} |
| **微调后模型** (+LoRA) | {escape(finetuned_response[:500])} |

### 基座模型回答：
    

### 微调后模型回答：
    
"""
    return table


# ============================================================
# 预设问题
# ============================================================
PRESET_QUESTIONS = [
    "感冒发烧38.5度应该怎么处理？",
    "高血压患者在饮食上需要注意什么？",
    "糖尿病患者可以吃水果吗？",
    "手被烫伤了应该怎么处理？",
    "扭伤后应该冰敷还是热敷？",
    "宝宝发烧到38度，需要立刻去医院吗？",
    "儿童感冒和成人感冒有什么区别？",
    "月经期间可以剧烈运动吗？",
    "备孕期间需要补充哪些营养？",
    "皮肤过敏应该如何处理？",
    "湿疹是怎么引起的？",
    "湿气重有哪些表现？应该如何调理？",
    "体质虚寒的人应该怎么养生？",
]


# ============================================================
# 对比推理
# ============================================================
def compare_models():
    """对比基座模型和微调模型的回答"""
    print_separator()
    print("🚀 医学问答模型对比")
    print_separator()

    # 检查微调模型是否存在
    merged_path = check_merged_model()
    lora_path = check_lora_weights()
    finetuned_available = bool(merged_path or lora_path)

    if not finetuned_available:
        print("⚠️ 警告：未找到微调后的模型权重")
        print(" 将只测试基座模型")
        print(" 请先运行 python scripts/finetune.py 进行微调\n")
    else:
        if merged_path:
            print(f"✅ 检测到合并模型: {merged_path}")
        if lora_path:
            print(f"✅ 检测到 LoRA 权重: {lora_path}")
        print()

    # 加载模型
    print("[1/3] 加载基座模型...")
    base_model, base_tokenizer = load_base_model()

    if finetuned_available:
        print("[2/3] 加载微调模型...")
        finetuned_model, finetuned_tokenizer = load_finetuned_model()
    else:
        print("[2/3] 跳过微调模型加载")

    print("[3/3] 开始生成回答...\n")

    questions = PRESET_QUESTIONS[:5]
    results = []

    for i, question in enumerate(questions, 1):
        print(f"--- 问题 {i}/{len(questions)} ---")
        print(f"问题: {question}\n")

        print("基座模型回答中...")
        base_response = generate_response(
            base_model, base_tokenizer, question,
            max_new_tokens=config.INFERENCE_CONFIG['max_new_tokens'],
            temperature=config.INFERENCE_CONFIG['temperature'],
            top_p=config.INFERENCE_CONFIG['top_p'],
        )
        print(f"基座模型: {base_response[:200]}...\n")

        if finetuned_available:
            print("微调模型回答中...")
            finetuned_response = generate_response(
                finetuned_model, finetuned_tokenizer, question,
                max_new_tokens=config.INFERENCE_CONFIG['max_new_tokens'],
                temperature=config.INFERENCE_CONFIG['temperature'],
                top_p=config.INFERENCE_CONFIG['top_p'],
            )
            print(f"微调模型: {finetuned_response[:200]}...\n")
        else:
            finetuned_response = "[未进行微调]"

        results.append({
            "question": question,
            "base_response": base_response,
            "finetuned_response": finetuned_response,
        })
        print_separator()

    # 保存对比结果
    output_file = config.OUTPUT_DIR / "comparison_results.md"
    print(f"\n[保存] 对比结果保存到: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("# 医学问答模型对比结果\n\n")
        f.write(f"基座模型: {config.MODEL_NAME}\n\n")
        if finetuned_available:
            f.write(f"微调模型: 基座 + LoRA（已合并）\n")
            f.write(f"合并模型: {config.MERGED_MODEL_DIR}\n\n")
        f.write("---\n\n")
        for i, result in enumerate(results, 1):
            comparison = format_comparison_table(
                result['question'],
                result['base_response'],
                result['finetuned_response']
            )
            f.write(f"## 问题 {i}\n{comparison}\n\n---\n\n")

    print("\n✅ 对比完成！")
    print(f"查看完整结果: {output_file}")


def interactive_mode():
    """交互式问答模式"""
    print_separator()
    print("💬 交互式问答模式")
    print("输入问题获取回答，输入 'quit' 退出")
    print_separator()

    print("[加载] 加载基座模型...")
    base_model, base_tokenizer = load_base_model()

    finetuned_available = bool(check_merged_model() or check_lora_weights())
    if finetuned_available:
        print("[加载] 加载微调模型...")
        finetuned_model, finetuned_tokenizer = load_finetuned_model()
    else:
        print("⚠️ 未找到微调模型，将只使用基座模型\n")

    while True:
        try:
            print("\n" + "-"*50)
            question = input("请输入问题（quit 退出）: ").strip()
            if question.lower() in ['quit', 'q', 'exit']:
                print("再见！")
                break
            if not question:
                continue

            print("\n正在生成回答...\n")

            print("=" * 30 + " 基座模型回答 " + "=" * 30)
            base_response = generate_response(
                base_model, base_tokenizer, question,
                max_new_tokens=config.INFERENCE_CONFIG['max_new_tokens'],
            )
            print(base_response)

            if finetuned_available:
                print("\n" + "=" * 30 + " 微调模型回答 " + "=" * 30)
                finetuned_response = generate_response(
                    finetuned_model, finetuned_tokenizer, question,
                    max_new_tokens=config.INFERENCE_CONFIG['max_new_tokens'],
                )
                print(finetuned_response)
        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"\n❌ 出错: {e}")


def single_question(question: str):
    """回答单个问题"""
    print_separator()
    print(f"问题: {question}")
    print_separator()

    base_model, base_tokenizer = load_base_model()

    finetuned_available = bool(check_merged_model() or check_lora_weights())
    if finetuned_available:
        finetuned_model, finetuned_tokenizer = load_finetuned_model()

    print("\n" + "=" * 30 + " 基座模型回答 " + "=" * 30)
    base_response = generate_response(
        base_model, base_tokenizer, question,
        max_new_tokens=config.INFERENCE_CONFIG['max_new_tokens'],
    )
    print(base_response)

    if finetuned_available:
        print("\n" + "=" * 30 + " 微调模型回答 " + "=" * 30)
        finetuned_response = generate_response(
            finetuned_model, finetuned_tokenizer, question,
            max_new_tokens=config.INFERENCE_CONFIG['max_new_tokens'],
        )
        print(finetuned_response)


# ============================================================
# 主函数
# ============================================================
def main():
    import argparse
    parser = argparse.ArgumentParser(description="医学问答模型推理")
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="交互式问答模式")
    parser.add_argument("--compare", "-c", action="store_true",
                        help="对比模式（测试预设问题）")
    parser.add_argument("--question", "-q", type=str, default=None,
                        help="单独测试一个问题")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="最大生成长度")
    parser.add_argument("--temperature", type=float, default=None,
                        help="生成温度（0-1）")
    args = parser.parse_args()

    if args.max_tokens:
        config.INFERENCE_CONFIG['max_new_tokens'] = args.max_tokens
    if args.temperature is not None:
        config.INFERENCE_CONFIG['temperature'] = args.temperature

    if args.interactive:
        interactive_mode()
    elif args.question:
        single_question(args.question)
    else:
        compare_models()


if __name__ == "__main__":
    main()