#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
=================================================================
LoRA 权重合并脚本 - merge_lora.py
=================================================================
功能：
  将 LoRA 权重合并回基座模型，生成完整的微调模型

合并后的模型：
  - 可以直接使用 AutoModelForCausalLM.from_pretrained 加载
  - 不需要 PeftModel 和 LoRA 配置
  - 适合部署到生产环境

使用方法：
  python scripts/merge_lora.py

面试要点：
  - LoRA 合并的原理
  - 为什么需要合并
  - 合并后模型的使用方式
"""

import os
import sys
import torch
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import config


# ============================================================
# 辅助函数
# ============================================================
def find_lora_checkpoint(checkpoint_dir: Path) -> Path:
    """
    查找 LoRA 检查点目录
    支持 adapter_model.bin 和 adapter_model.safetensors
    """
    # 直接在目录下
    if (checkpoint_dir / "adapter_model.safetensors").exists():
        return checkpoint_dir
    if (checkpoint_dir / "adapter_model.bin").exists():
        return checkpoint_dir

    # 在子目录中
    for subdir in sorted(checkpoint_dir.iterdir()):
        if subdir.is_dir():
            if (subdir / "adapter_model.safetensors").exists():
                return subdir
            if (subdir / "adapter_model.bin").exists():
                return subdir

    raise FileNotFoundError(f"未找到 LoRA 权重: {checkpoint_dir}")


def merge_and_save():
    """
    合并 LoRA 权重并保存

    面试要点：
      合并原理：
        W_merged = W_base + (alpha/r) * W_lora
      其中：
        - W_base: 基座模型权重（冻结）
        - W_lora: LoRA 的 A×B 矩阵
        - alpha/r: 缩放因子

      合并后：
        - 生成新的权重矩阵 W_merged
        - 保存为标准格式
        - 不再需要 LoRA 配置
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    print("\n" + "=" * 60)
    print("开始合并 LoRA 权重")
    print("=" * 60 + "\n")

    # --------------------
    # 1. 查找 LoRA 检查点
    # --------------------
    print("[步骤 1/4] 查找 LoRA 检查点...")
    lora_checkpoint = find_lora_checkpoint(config.CHECKPOINT_DIR)
    print(f"  LoRA 权重路径: {lora_checkpoint}")

    # --------------------
    # 2. 加载基座模型
    # --------------------
    print("\n[步骤 2/4] 加载基座模型...")

    # 配置 4-bit 量化加载
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    # 加载基座模型
    base_model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME,
        quantization_config=bnb_config,
        device_map="cpu",  # 合并到 CPU 上进行
        trust_remote_code=True,
        cache_dir=config.MODEL_CACHE_DIR,
        token=config.HF_TOKEN if config.HF_TOKEN else None,
        torch_dtype=torch.bfloat16,
    )
    print("  ✅ 基座模型加载成功")

    # --------------------
    # 3. 加载 LoRA 权重
    # --------------------
    print("\n[步骤 3/4] 加载 LoRA 权重...")
    model = PeftModel.from_pretrained(
        base_model,
        str(lora_checkpoint),
        is_trainable=False,
    )
    print("  ✅ LoRA 权重加载成功")

    # --------------------
    # 4. 合并权重
    # --------------------
    print("\n[步骤 4/4] 合并 LoRA 权重...")
    print("  ⚠️ 这可能需要几分钟时间，请耐心等待...")

    merged_model = model.merge_and_unload()
    print("  ✅ 权重合并完成")

    # --------------------
    # 5. 保存合并后的模型
    # --------------------
    print("\n[保存] 保存合并后的模型...")

    # 确保输出目录存在
    config.MERGED_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 保存模型
    merged_model.save_pretrained(
        str(config.MERGED_MODEL_DIR),
        safe_serialization=True,
    )

    # 保存分词器
    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_NAME,
        trust_remote_code=True,
        cache_dir=config.MODEL_CACHE_DIR,
        token=config.HF_TOKEN if config.HF_TOKEN else None,
    )
    tokenizer.save_pretrained(str(config.MERGED_MODEL_DIR))

    # --------------------
    # 6. 验证保存的模型
    # --------------------
    print("\n[验证] 验证保存的模型...")
    saved_files = list(config.MERGED_MODEL_DIR.glob("*"))
    print(f"  保存的文件列表:")
    for f in saved_files:
        size_mb = f.stat().st_size / 1024 / 1024 if f.is_file() else 0
        print(f"    - {f.name} ({size_mb:.1f} MB)" if size_mb else f"    - {f.name}/")

    # --------------------
    # 完成
    # --------------------
    print("\n" + "=" * 60)
    print("✅ 合并完成！")
    print("=" * 60)
    print(f"合并后模型路径: {config.MERGED_MODEL_DIR}")
    print(f"\n使用方法:")
    print(f"```python")
    print(f"from transformers import AutoModelForCausalLM, AutoTokenizer")
    print(f"")
    print(f"model = AutoModelForCausalLM.from_pretrained(")
    print(f"    '{config.MERGED_MODEL_DIR}'")
    print(")")
    print(f"tokenizer = AutoTokenizer.from_pretrained(")
    print(f"    '{config.MERGED_MODEL_DIR}'")
    print(f")")
    print(f"```")
    print("=" * 60 + "\n")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="合并 LoRA 权重到基座模型")
    parser.add_argument(
        "--output", type=str, default=None,
        help="指定输出目录（可选）"
    )
    args = parser.parse_args()

    # 更新输出目录
    if args.output:
        config.MERGED_MODEL_DIR = Path(args.output)

    # 检查 LoRA 权重是否存在（支持 .safetensors 和 .bin）
    lora_exists = (config.CHECKPOINT_DIR / "adapter_model.safetensors").exists() or \
                  (config.CHECKPOINT_DIR / "adapter_model.bin").exists() or \
                  any(config.CHECKPOINT_DIR.glob("*/adapter_model.safetensors")) or \
                  any(config.CHECKPOINT_DIR.glob("*/adapter_model.bin"))

    if not lora_exists:
        print("❌ 错误：未找到 LoRA 权重")
        print(f"  请先运行 python scripts/finetune.py 进行微调")
        print(f"  LoRA 权重应保存在: {config.CHECKPOINT_DIR}")
        return

    # 执行合并
    try:
        merge_and_save()
    except Exception as e:
        print(f"\n❌ 合并失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()