# [file name]: extract_embeddings.py
# t-sne实验：
# 加载预训练模型并提取每个token的隐藏向量
import json
import torch
import numpy as np
import pickle
import os
from tqdm import tqdm
from omegaconf import OmegaConf

# 导入必要的模型组件
from Model import parse_config, GPT, GPTConfig
from _tokenizer import JSONTokenizer

def load_pretrained_model(checkpoint_path, device="cuda"):
    """加载预训练模型"""
    print(f"Loading model from {checkpoint_path}...")
    
    # 加载检查点
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_args = checkpoint["model_args"]
    
    # 创建模型配置
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    
    # 加载权重
    state_dict = checkpoint["model"]
    unwanted_prefix = "_orig_mod."
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    
    print(f"Model loaded. Vocabulary size: {model.config.vocab_size}")
    return model

def extract_token_embeddings(model, vocab_file, output_dir, device="cuda"):
    """提取词汇表中所有token的嵌入向量"""
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载词汇表
    print(f"Loading vocabulary from {vocab_file}...")
    with open(vocab_file, 'r') as f:
        vocab_data = json.load(f)
    
    tokens = vocab_data["tokens"]
    print(f"Total tokens in vocabulary: {len(tokens)}")
    
    # 获取模型的token嵌入层
    token_embedding_layer = model.transformer.wte
    print(f"Embedding dimension: {token_embedding_layer.embedding_dim}")
    
    # 提取每个token的嵌入向量
    embeddings = []
    token_info = []
    
    for token_data in tqdm(tokens, desc="Extracting embeddings"):
        token = token_data["token"]
        token_id = token_data["id"]
        category = token_data.get("category", "unknown")
        
        # 检查token_id是否在模型词汇表范围内
        if token_id >= model.config.vocab_size:
            print(f"Warning: token_id {token_id} for token '{token}' is out of vocabulary range (max: {model.config.vocab_size-1})")
            continue
        
        # 获取嵌入向量
        with torch.no_grad():
            token_tensor = torch.tensor([token_id], device=device)
            embedding = token_embedding_layer(token_tensor)
            
        # 转换为numpy数组并保存
        embedding_np = embedding.cpu().numpy().squeeze()  # 形状: (embedding_dim,)
        
        embeddings.append(embedding_np)
        token_info.append({
            "token": token,
            "id": token_id,
            "category": category,
            "element_group": token_data.get("element_group", None),
            "special_type": token_data.get("special_type", None)
        })
    
    # 转换为numpy数组
    embeddings_array = np.array(embeddings)  # 形状: (n_tokens, embedding_dim)
    
    print(f"Extracted embeddings shape: {embeddings_array.shape}")
    
    # 保存结果
    output_path = os.path.join(output_dir, "token_embeddings.npy")
    info_path = os.path.join(output_dir, "token_info.pkl")
    
    np.save(output_path, embeddings_array)
    
    with open(info_path, 'wb') as f:
        pickle.dump(token_info, f)
    
    print(f"Embeddings saved to {output_path}")
    print(f"Token info saved to {info_path}")
    
    return embeddings_array, token_info

def main():
    # 配置参数
    checkpoint_path = "/lab/Jky/code/SynPathLM/outs/v1/ckpt.pt"  # 您的模型检查点路径
    vocab_file = "/lab/Jky/code/SynPathLM/synpathlm/plot/t-sne/vocabulary.json"  # 您的词汇表文件
    output_dir = "/lab/Jky/code/SynPathLM/synpathlm/plot/t-sne/embedding_analysis"  # 输出目录
    device = "cuda"  # 使用GPU
    
    # 加载模型
    model = load_pretrained_model(checkpoint_path, device)
    
    # 提取嵌入向量
    embeddings, token_info = extract_token_embeddings(model, vocab_file, output_dir, device)
    
    # 打印一些统计信息
    print("\n=== Embedding Statistics ===")
    print(f"Total tokens with embeddings: {len(embeddings)}")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    print(f"Embedding mean: {np.mean(embeddings):.6f}")
    print(f"Embedding std: {np.std(embeddings):.6f}")
    
    # 按类别统计
    categories = {}
    for info in token_info:
        cat = info["category"]
        categories[cat] = categories.get(cat, 0) + 1
    
    print("\n=== Token Categories ===")
    for cat, count in categories.items():
        print(f"{cat}: {count}")

if __name__ == "__main__":
    main()