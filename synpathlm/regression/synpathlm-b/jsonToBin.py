# json->bin
import os
import json
import pickle
import numpy as np
from tqdm import tqdm
from collections import defaultdict

def extract_temperature(token_ids):
    """从token序列中提取温度值"""
    try:
        # 找到calcin token的位置（119是"calcin"的token_id）
        calcin_idx = token_ids.index(119)
        # 温度数字开始的位置：跳过calcin和冒号
        temp_start = calcin_idx + 2
        # 提取温度数字，直到遇到非数字token
        digits = []
        for i in range(4):  # 假设温度最多4位数
            if temp_start + i >= len(token_ids):
                break
            token = token_ids[temp_start + i]
            if 103 <= token <= 112:  # 数字0-9的token_id范围
                digits.append(str(token - 103))
            else:
                break
        if digits:
            return float(''.join(digits))
        else:
            return 0.0
    except ValueError:
        return 0.0

def preprocess_data(input_dir, output_dir, block_size=2048, start_token_id=113):
    os.makedirs(output_dir, exist_ok=True)
    
    splits = ["train", "val", "test"]
    
    # 用于构建词汇表的数据结构
    token_counter = defaultdict(int)
    id_to_token = {}
    token_to_id = {}
    
    # 第一遍：构建完整的词汇表
    print("Building vocabulary from all splits...")
    for split in splits:
        input_path = os.path.join(input_dir, f"{split}.json")
        if not os.path.exists(input_path):
            if split == "test":  # 测试集可选
                continue
            raise FileNotFoundError(f"Missing {input_path}")
            
        with open(input_path, "r") as f:
            data = json.load(f)
            
        for sample in tqdm(data, desc=f"Processing {split} for vocabulary"):
            tokens = sample["tokens"]
            token_ids = sample["token_ids"]
            
            if len(tokens) != len(token_ids):
                raise ValueError(f"Token and token_id length mismatch in sample {sample['id']}")
                
            for token, token_id in zip(tokens, token_ids):
                token_counter[token] += 1
                
                if token_id in id_to_token:
                    if id_to_token[token_id] != token:
                        raise ValueError(f"Token ID {token_id} mapped to both '{id_to_token[token_id]}' and '{token}'")
                else:
                    id_to_token[token_id] = token
                    
                if token in token_to_id:
                    if token_to_id[token] != token_id:
                        raise ValueError(f"Token '{token}' mapped to both {token_to_id[token]} and {token_id}")
                else:
                    token_to_id[token] = token_id
    
    # 确定词汇表大小
    vocab_size = max(id_to_token.keys()) + 1
    print(f"Max token ID found: {max(id_to_token.keys())}, setting vocab_size to {vocab_size}")
    
    # 构建完整的itos映射（索引到字符串）
    itos = {}
    for i in range(vocab_size):
        if i in id_to_token:
            itos[i] = id_to_token[i]
        else:
            itos[i] = "<unused>"
            print(f"Warning: Token ID {i} not found in data, mapping to '<unused>'")
    
    # 第二遍：处理每个split的数据
    for split in splits:
        input_path = os.path.join(input_dir, f"{split}.json")
        output_bin = os.path.join(output_dir, f"{split}.bin")
        output_starts = os.path.join(output_dir, f"starts_{split}.pkl")
        output_temps = os.path.join(output_dir, f"{split}_temps.npy")  # 保存温度值
        
        if not os.path.exists(input_path):
            if split == "test":
                continue
            raise FileNotFoundError(f"Missing {input_path}")

        print(f"Processing {split} data for tokens...")
        with open(input_path, "r") as f:
            data = json.load(f)

        # 合并所有token IDs，但只保留到<type>部分结束
        all_tokens = []
        start_indices = []
        temperatures = []  # 存储温度值
        current_pos = 0
        
        for sample in tqdm(data):
            token_ids = sample["token_ids"]
            
            # 找到<operations> token的位置（116是"<operations>"的token_id）
            operations_idx = None
            for i, token_id in enumerate(token_ids):
                if token_id == 116:  # <operations> token
                    operations_idx = i
                    break
            
            # 如果找到<operations>，截断序列到<operations>之前
            if operations_idx is not None:
                truncated_token_ids = token_ids[:operations_idx]
            else:
                truncated_token_ids = token_ids
            
            # 检查是否以目标token ID开头
            if truncated_token_ids and truncated_token_ids[0] == start_token_id:
                start_indices.append(current_pos)
            
            # 提取温度值（从完整序列中）
            temp = extract_temperature(token_ids)  # 注意：这里使用完整序列提取温度
            temperatures.append(temp)
            
            all_tokens.extend(truncated_token_ids)  # 只添加截断后的序列
            current_pos += len(truncated_token_ids)
        
        # 保存为二进制文件
        arr = np.array(all_tokens, dtype=np.uint16)
        with open(output_bin, "wb") as f:
            f.write(arr.tobytes())
        
        # 保存起始索引
        with open(output_starts, "wb") as f:
            pickle.dump(start_indices, f)
        
        # 保存温度值
        np.save(output_temps, np.array(temperatures, dtype=np.float32))
        
        print(f"{split}: Total tokens = {len(all_tokens)}, Start positions = {len(start_indices)}, Temperature samples = {len(temperatures)}")
    
    # 保存元数据
    meta = {
        "vocab_size": vocab_size,
        "itos": itos,
        "stoi": token_to_id
    }
    
    meta_path = os.path.join(output_dir, "meta.pkl")
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)
    
    print(f"Vocabulary size: {vocab_size}")
    print(f"Start token ID used: {start_token_id} ({itos.get(start_token_id, 'unknown')})")
    print(f"Saved metadata to {meta_path}")
    print("Preprocessing completed!")

if __name__ == "__main__":
    preprocess_data("data/calcin_token", "data/calcin_bin", block_size=158, start_token_id=113)