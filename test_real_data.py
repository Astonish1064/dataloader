"""
Test script for GPT Streaming Dataset Wrapper using real data
"""

import torch
import os
from typing import List
from transformers import AutoTokenizer
from gpt_streaming_dataset_wrapper import GPTStreamingDatasetWrapper, GPTStreamingDatasetConfig, convert_raw_data_to_mds

def test_real_data():
    """Test with your real data"""
    print("Testing with real data...")
    
    # ====== 在这里修改你的数据路径 ======
    input_data_path = "/root/workspace/slime_latest/stream/data/origin/data.jsonl"
    output_mds_path = "/root/workspace/slime_latest/stream/data/train"
    tokenizer_path = "/root/workspace/models/HF/gpt2"
    # =====================================
    
    # 检查输入文件是否存在
    if not os.path.exists(input_data_path):
        print(f"❌ 输入文件不存在: {input_data_path}")
        print("请修改 input_data_path 变量为你的真实数据路径")
        return False
    
    # 创建 tokenizer
    print(f"Loading tokenizer from: {tokenizer_path}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, use_fast=True)
    except Exception as e:
        print(f"❌ 加载 tokenizer 失败: {e}")
        return False
    
    # 创建配置
    config = GPTStreamingDatasetConfig(
        tokenizer=tokenizer,
        sequence_length=512,  # 调整序列长度
        add_extra_token_to_sequence=True,
        create_attention_mask=True,
        eod_token_id=tokenizer.eos_token_id if hasattr(tokenizer, 'eos_token_id') else 2,
        shard_size="100MB",  # 调整分片大小
        compression="zstd",
        drop_last=False  # 不丢弃短序列
    )
    
    print(f"配置信息:")
    print(f"  - 序列长度: {config.sequence_length}")
    print(f"  - EOD token ID: {config.eod_token_id}")
    print(f"  - 分片大小: {config.shard_size}")
    
    try:
        print("\n===  使用 GPTStreamingDatasetWrapper 自动转换 ===")
        dataset = GPTStreamingDatasetWrapper(
            config=config,
            raw_data_path=input_data_path,
            mds_output_path=output_mds_path + "_auto"
        )
        
        print(f"✅ 数据集创建成功!")
        print(f"数据集大小: {dataset.num_samples} samples")
        
        # 测试获取样本
        print("\n=== 测试样本 ===")
        if dataset.num_samples > 0:
            sample = dataset[0]
            print(f"样本字段: {sample.keys()}")
            print(f"tokens shape: {sample['tokens'].shape}")
            print(f"labels shape: {sample['labels'].shape}")
            print(f"loss_mask shape: {sample['loss_mask'].shape}")
            print(f"position_ids shape: {sample['position_ids'].shape}")
            
            if 'attention_mask' in sample:
                print(f"attention_mask shape: {sample['attention_mask'].shape}")
            
            # 打印前几个 token
            print(f"前10个 tokens: {sample['tokens'][:10]}")
            print(f"前10个 labels: {sample['labels'][:10]}")
        
        # 测试迭代
        print("\n=== 测试迭代 ===")
        count = 0
        for sample in dataset:
            count += 1
            if count >= 3:  # 只测试前3个样本
                break
        print(f"✅ 成功迭代了 {count} 个样本")
        
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_existing_mds():
    """测试加载已有的 MDS 数据"""
    print("\n=== 测试加载已有 MDS 数据 ===")
    
    # 已有 MDS 数据的路径
    existing_mds_path = "/root/workspace/slime_latest/stream/data/train"
    tokenizer_path = "/root/workspace/models/HF/gpt2"
    
    if not os.path.exists(existing_mds_path):
        print(f"❌ MDS 数据不存在: {existing_mds_path}")
        print("请先运行 test_real_data() 创建 MDS 数据")
        return False
    
    try:
        # 创建 tokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, use_fast=True)
        
        # 创建配置
        config = GPTStreamingDatasetConfig(
            tokenizer=tokenizer,
            sequence_length=512,
            add_extra_token_to_sequence=True,
            create_attention_mask=True
        )
        
        # 直接从 MDS 数据创建数据集
        dataset = GPTStreamingDatasetWrapper(
            config=config,
            local=existing_mds_path
        )
        
        print(f"✅ 从已有 MDS 数据加载成功!")
        print(f"数据集大小: {dataset.num_samples} samples")
        
        # 测试样本
        if dataset.num_samples > 0:
            sample = dataset[0]
            print(sample)
            print(f"样本字段: {sample.keys()}")
            print(f"tokens shape: {sample['tokens'].shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主测试函数"""
    print("=" * 60)
    print("测试 GPT Streaming Dataset Wrapper 与真实数据")
    print("=" * 60)
    
    # 测试真实数据
    success1 = test_real_data()
    
    # 测试加载已有 MDS 数据
    success2 = test_existing_mds()
    
    if success1 and success2:
        print("\n" + "=" * 60)
        print("✅ 所有测试通过!")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("❌ 部分测试失败")
        print("=" * 60)

if __name__ == "__main__":
    main()
