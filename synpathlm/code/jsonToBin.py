
# json-》bin
import os
import json
import pickle
import numpy as np
from tqdm import tqdm
from collections import defaultdict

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
            
            # 确保token和token_id长度一致
            if len(tokens) != len(token_ids):
                raise ValueError(f"Token and token_id length mismatch in sample {sample['id']}")
                
            # 收集词汇表信息
            for token, token_id in zip(tokens, token_ids):
                token_counter[token] += 1
                
                # 检查映射一致性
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
        
        if not os.path.exists(input_path):
            if split == "test":  # 测试集可选
                continue
            raise FileNotFoundError(f"Missing {input_path}")

        print(f"Processing {split} data for tokens...")
        with open(input_path, "r") as f:
            data = json.load(f)

        # 合并所有token IDs
        all_tokens = []
        start_indices = []  # 保存以start_token_id开头的样本起始位置
        current_pos = 0
        
        for sample in tqdm(data):
            token_ids = sample["token_ids"]
            
            # 检查是否以目标token ID开头
            if token_ids and token_ids[0] == start_token_id:
                start_indices.append(current_pos)
            
            all_tokens.extend(token_ids)
            current_pos += len(token_ids)
        
        # 保存为二进制文件
        arr = np.array(all_tokens, dtype=np.uint16)
        with open(output_bin, "wb") as f:
            f.write(arr.tobytes())
        
        # 保存起始索引
        with open(output_starts, "wb") as f:
            pickle.dump(start_indices, f)
        
        print(f"{split}: Total tokens = {len(all_tokens)}, Start positions = {len(start_indices)}")
    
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
    preprocess_data("data0_part", "data1_part", block_size=2048, start_token_id=113)