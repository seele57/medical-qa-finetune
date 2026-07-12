#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
=================================================================
数据准备脚本 - prepare_data.py
=================================================================

功能：
1. 从 HuggingFace 下载医学问答数据集（或使用本地数据）
2. 转换为微调格式（instruction/input/output）
3. 划分训练集和验证集（9:1）
4. 保存到 data/processed/ 目录
5. 打印数据统计信息

使用方法：
    python scripts/prepare_data.py          # 从 HuggingFace 下载
    python scripts/prepare_data.py --local  # 使用本地 sample.json

面试要点：
- 数据格式：instruction tuning 使用 instruction-input-output 格式
- 数据划分：9:1 划分是经验值，兼顾训练和验证
- 数据清洗：为什么需要对数据进行格式转换
"""

import os
import sys
import json
import random
from pathlib import Path
from typing import Dict, List, Any, Optional

# 添加项目根目录到路径，以便导入 config
sys.path.insert(0, str(Path(__file__).parent.parent))
import config

# 尝试导入 huggingface 库
try:
    from datasets import load_dataset, DatasetDict
    HF_DATASETS_AVAILABLE = True
except ImportError:
    HF_DATASETS_AVAILABLE = False
    print("[警告] datasets 库未安装，将使用本地数据")


# ============================================================
# 辅助函数
# ============================================================

def set_seed(seed: int = 42):
    """
    设置随机种子，保证结果可复现
    
    面试要点：
    - 深度学习中的随机性来源：权重初始化、数据 shuffle、dropout 等
    - 设置种子是为了让实验可复现，这是科研的基本要求
    """
    random.seed(seed)
    if HF_DATASETS_AVAILABLE:
        try:
            import numpy as np
            np.random.seed(seed)
            import torch
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except ImportError:
            pass
    print(f"[随机种子] 已设置为 {seed}")


def load_local_sample_data(file_path: Path) -> List[Dict[str, str]]:
    """
    从本地 JSON 文件加载样例数据
    
    这个函数作为 HuggingFace 下载失败时的 fallback
    """
    print(f"[数据加载] 从本地文件加载: {file_path}")
    
    if not file_path.exists():
        print(f"[错误] 本地文件不存在: {file_path}")
        return []
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 验证数据格式
        if not isinstance(data, list):
            print("[错误] 数据格式错误：应为列表")
            return []
        
        # 验证每条数据的必要字段
        required_fields = ['instruction', 'input', 'output']
        valid_data = []
        for item in data:
            if all(field in item for field in required_fields):
                valid_data.append(item)
            else:
                print(f"[警告] 跳过格式不正确的样本: {item.keys()}")
        
        print(f"[数据加载] 成功加载 {len(valid_data)} 条有效数据")
        return valid_data
        
    except json.JSONDecodeError as e:
        print(f"[错误] JSON 解析失败: {e}")
        return []
    except Exception as e:
        print(f"[错误] 加载文件失败: {e}")
        return []


def load_hf_dataset(dataset_name: str) -> List[Dict[str, str]]:
    """
    从 HuggingFace 加载数据集
    
    面试要点：
    - HuggingFace datasets 库的优势：统一的接口、自动缓存、支持大数据集
    - shibing624/medical 是中文医学问答数据集
    
    国内网络加速：
    - 设置 HF_ENDPOINT=https://hf-mirror.com
    - 或使用 huggingface-cli 下载
    """
    if not HF_DATASETS_AVAILABLE:
        print("[错误] 需要安装 datasets 库: pip install datasets")
        return []
    
    print(f"[数据加载] 从 HuggingFace 下载数据集: {dataset_name}")
    print("[提示] 如果下载慢，可以设置镜像: export HF_ENDPOINT=https://hf-mirror.com")
    
    try:
        # 加载数据集
        # load_dataset 会自动下载和缓存数据集
        dataset = load_dataset(dataset_name)
        
        # 查看数据集结构
        print(f"[数据集结构] {dataset}")
        
        # 根据数据集格式提取数据
        # 不同数据集可能有不同的列名
        data_list = []
        
        if isinstance(dataset, DatasetDict):
            # DatasetDict 格式，可能是 train/test 分离
            for split_name, split_data in dataset.items():
                print(f"[数据集] {split_name}: {len(split_data)} 条样本")
                for item in split_data:
                    # 尝试不同的列名格式
                    # 格式1: instruction-input-output
                    # 格式2: question-answer
                    # 格式3: prompt-completion
                    
                    if 'instruction' in item and 'output' in item:
                        data_list.append({
                            'instruction': item['instruction'],
                            'input': item.get('input', ''),
                            'output': item['output']
                        })
                    elif 'question' in item and 'answer' in item:
                        data_list.append({
                            'instruction': '你是专业的医学问答助手，请根据问题给出准确的医学建议。',
                            'input': item['question'],
                            'output': item['answer']
                        })
                    elif 'prompt' in item and 'completion' in item:
                        data_list.append({
                            'instruction': '你是专业的医学问答助手，请根据问题给出准确的医学建议。',
                            'input': item['prompt'],
                            'output': item['completion']
                        })
        else:
            # 普通 Dataset 格式
            for item in dataset:
                if 'instruction' in item and 'output' in item:
                    data_list.append({
                        'instruction': item['instruction'],
                        'input': item.get('input', ''),
                        'output': item['output']
                    })
        
        print(f"[数据加载] 共提取 {len(data_list)} 条数据")
        return data_list
        
    except Exception as e:
        print(f"[错误] 从 HuggingFace 加载数据失败: {e}")
        print("[提示] 将使用本地数据作为 fallback")
        return []


def convert_to_instruction_format(
    instruction: str,
    input_text: str,
    output: str,
    default_instruction: str = "你是专业的医学问答助手，请根据问题给出准确的医学建议。"
) -> Dict[str, str]:
    """
    统一数据格式为 instruction-input-output 格式
    
    面试要点：
    为什么需要统一的格式？
    - 不同的预训练模型可能用不同的格式进行指令微调
    - 统一的格式方便切换不同的基座模型
    - 格式包含三部分：
      1. instruction：任务指令，告诉模型要做什么
      2. input：用户输入的问题
      3. output：期望的输出回答
    
    模板格式：
    <|im_start|>system
    {instruction}<|im_end|>
    <|im_start|>user
    {input}<|im_end|>
    <|im_start|>assistant
    {output}<|im_end|>
    """
    # 如果 input 为空，使用默认的 instruction
    if not input_text.strip():
        final_instruction = instruction
        final_input = ""
    else:
        final_instruction = instruction if instruction else default_instruction
        final_input = input_text
    
    return {
        'instruction': final_instruction,
        'input': final_input,
        'output': output
    }


def split_train_val(
    data_list: List[Dict[str, str]],
    train_ratio: float = 0.9,
    seed: int = 42
) -> tuple:
    """
    划分训练集和验证集
    
    面试要点：
    - 9:1 划分是经验值，在数据量足够时效果良好
    - 为什么要划分验证集？
      1. 监控模型在未见过的数据上的表现
      2. 防止过拟合（当验证集 loss 开始上升时停止训练）
      3. 调参时用验证集评估不同超参数的效果
    - 随机划分 vs 顺序划分的权衡
    """
    set_seed(seed)
    
    # 打乱数据
    shuffled_data = data_list.copy()
    random.shuffle(shuffled_data)
    
    # 计算分割点
    split_idx = int(len(shuffled_data) * train_ratio)
    
    # 分割
    train_data = shuffled_data[:split_idx]
    val_data = shuffled_data[split_idx:]
    
    print(f"[数据划分] 训练集: {len(train_data)} 条 ({len(train_data)/len(shuffled_data)*100:.1f}%)")
    print(f"[数据划分] 验证集: {len(val_data)} 条 ({len(val_data)/len(shuffled_data)*100:.1f}%)")
    
    return train_data, val_data


def save_processed_data(
    train_data: List[Dict],
    val_data: List[Dict],
    output_dir: Path
) -> None:
    """
    保存处理后的数据到 JSON 文件
    
    输出格式：
    - train.json: 训练集
    - val.json: 验证集
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    train_path = output_dir / "train.json"
    val_path = output_dir / "val.json"
    
    # 保存训练集
    with open(train_path, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    print(f"[数据保存] 训练集已保存: {train_path}")
    
    # 保存验证集
    with open(val_path, 'w', encoding='utf-8') as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)
    print(f"[数据保存] 验证集已保存: {val_path}")


def print_data_statistics(data_list: List[Dict]) -> None:
    """
    打印数据统计信息
    
    包括：
    - 数据条数
    - instruction 平均长度
    - input 平均长度
    - output 平均长度
    - 数据来源分布（如果有）
    """
    if not data_list:
        print("[统计] 无数据")
        return
    
    print("\n" + "="*60)
    print("数据集统计信息")
    print("="*60)
    print(f"总数据条数: {len(data_list)}")
    
    # 计算长度统计
    instruction_lens = [len(d['instruction']) for d in data_list]
    input_lens = [len(d['input']) for d in data_list]
    output_lens = [len(d['output']) for d in data_list]
    
    print(f"\nInstruction 长度:")
    print(f"  - 平均: {sum(instruction_lens)/len(instruction_lens):.1f} 字符")
    print(f"  - 最大: {max(instruction_lens)} 字符")
    print(f"  - 最小: {min(instruction_lens)} 字符")
    
    print(f"\nInput 长度:")
    print(f"  - 平均: {sum(input_lens)/len(input_lens):.1f} 字符")
    print(f"  - 最大: {max(input_lens)} 字符")
    print(f"  - 最小: {min(input_lens)} 字符")
    
    print(f"\nOutput 长度:")
    print(f"  - 平均: {sum(output_lens)/len(output_lens):.1f} 字符")
    print(f"  - 最大: {max(output_lens)} 字符")
    print(f"  - 最小: {min(output_lens)} 字符")
    
    # 打印样例
    print("\n" + "-"*60)
    print("数据样例（前3条）:")
    print("-"*60)
    for i, item in enumerate(data_list[:3]):
        print(f"\n【样本 {i+1}】")
        print(f"Instruction: {item['instruction'][:50]}...")
        print(f"Input: {item['input'][:80]}...")
        print(f"Output: {item['output'][:100]}...")
    
    print("\n" + "="*60)


def print_category_distribution(data_list: List[Dict]) -> None:
    """
    打印数据类别分布
    
    如果数据中有类别标签，会统计各类别的数量
    """
    # 从 instruction 中尝试提取类别
    categories = {
        '内科': 0,
        '外科': 0,
        '儿科': 0,
        '妇科': 0,
        '皮肤科': 0,
        '中医': 0,
        '其他': 0
    }
    
    # 统计关键词出现次数
    keywords = {
        '内科': ['感冒', '发烧', '高血压', '糖尿病', '咳嗽', '肺炎'],
        '外科': ['骨折', '扭伤', '外伤', '手术', '伤口'],
        '儿科': ['小儿', '儿童', '宝宝', '婴儿', '小孩'],
        '妇科': ['月经', '怀孕', '孕期', '妇科', '月经不调'],
        '皮肤科': ['湿疹', '过敏', '皮疹', '皮肤病', '痘痘'],
        '中医': ['体质', '中医', '调理', '养生', '补气']
    }
    
    for item in data_list:
        text = item['input'] + item['output']
        found = False
        for category, words in keywords.items():
            if any(word in text for word in words):
                categories[category] += 1
                found = True
                break
        if not found:
            categories['其他'] += 1
    
    print("\n[类别分布]")
    for category, count in sorted(categories.items(), key=lambda x: -x[1]):
        if count > 0:
            pct = count / len(data_list) * 100
            bar = "█" * int(pct / 2)
            print(f"  {category}: {count} ({pct:.1f}%) {bar}")


# ============================================================
# 主函数
# ============================================================

def prepare_data(use_local: bool = False) -> Dict[str, List[Dict]]:
    """
    主函数：准备微调数据
    
    参数：
        use_local: 是否使用本地数据（默认从 HuggingFace 下载）
    
    返回：
        包含 'train' 和 'val' 的字典
    """
    print("\n" + "="*60)
    print("开始准备微调数据")
    print("="*60)
    
    # 设置随机种子
    set_seed(config.DATA_CONFIG['seed'])
    
    # 加载数据
    if use_local:
        print("[模式] 使用本地数据")
        raw_data = load_local_sample_data(config.SAMPLE_DATA_PATH)
    else:
        print("[模式] 尝试从 HuggingFace 下载数据")
        raw_data = load_hf_dataset(config.DATA_CONFIG['hf_dataset_name'])
        
        # 如果下载失败，使用本地数据
        if not raw_data:
            print("\n[回退] HuggingFace 下载失败，使用本地数据")
            raw_data = load_local_sample_data(config.SAMPLE_DATA_PATH)
    
    # 检查是否有数据
    if not raw_data:
        print("[错误] 无法加载任何数据！")
        print("[提示] 请确保 data/sample.json 文件存在且格式正确")
        sys.exit(1)
    
    # 转换格式
    print("\n[数据转换] 统一为 instruction-input-output 格式")
    converted_data = []
    for item in raw_data:
        converted = convert_to_instruction_format(
            instruction=item.get('instruction', ''),
            input_text=item.get('input', ''),
            output=item.get('output', '')
        )
        converted_data.append(converted)
    
    # 打印统计信息
    print_data_statistics(converted_data)
    print_category_distribution(converted_data)
    
    # 划分数据集
    train_data, val_data = split_train_val(
        converted_data,
        train_ratio=config.DATA_CONFIG['train_ratio'],
        seed=config.DATA_CONFIG['seed']
    )
    
    # 保存处理后的数据
    save_processed_data(train_data, val_data, config.PROCESSED_DATA_DIR)
    
    print("\n" + "="*60)
    print("✅ 数据准备完成！")
    print("="*60)
    print(f"训练集: {len(train_data)} 条")
    print(f"验证集: {len(val_data)} 条")
    print(f"数据位置: {config.PROCESSED_DATA_DIR}")
    print("="*60 + "\n")
    
    return {
        'train': train_data,
        'val': val_data
    }


def main():
    """命令行入口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="准备医学问答微调数据")
    parser.add_argument(
        "--local", 
        action="store_true",
        help="使用本地 data/sample.json 而非从 HuggingFace 下载"
    )
    parser.add_argument(
        "--stats-only",
        action="store_true", 
        help="只打印统计信息，不保存数据"
    )
    
    args = parser.parse_args()
    
    if args.stats_only:
        # 只打印统计
        print("[模式] 统计模式")
        raw_data = load_local_sample_data(config.SAMPLE_DATA_PATH)
        if raw_data:
            print_data_statistics(raw_data)
            print_category_distribution(raw_data)
    else:
        # 执行完整的数据准备流程
        prepare_data(use_local=args.local)


if __name__ == "__main__":
    main()
