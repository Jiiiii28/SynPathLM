# x版本的评估（加入归一化处理）
import os
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import json
import pickle
from omegaconf import OmegaConf

# 导入你的模型类
from Model import (
    GPT,
    GPTConfig,
)

def load_test_data(dataset_dir):
    """加载测试集数据"""
    # 加载测试集token数据（已经是截断后的序列）
    test_data = np.memmap(os.path.join(dataset_dir, "test.bin"), dtype=np.uint16, mode="r")
    
    # 加载测试集温度标签
    test_temps_path = os.path.join(dataset_dir, "test_temps.npy")
    test_temperatures = np.load(test_temps_path)
    
    
    # 加载测试集起始索引
    test_starts_path = os.path.join(dataset_dir, "starts_test.pkl")
    test_start_indices = None
    if os.path.exists(test_starts_path):
        with open(test_starts_path, "rb") as f:
            test_start_indices = torch.tensor(pickle.load(f))
    
    return test_data, test_temperatures, test_start_indices

def evaluate_model(model, test_data, test_temperatures, test_start_indices, config, batch_size=32, temp_mean=0.0, temp_std=1.0):
    """评估模型在测试集上的性能"""
    model.eval()
    device = next(model.parameters()).device
    
    all_predictions = []
    all_targets = []
    
    # 确定评估的样本数量
    if test_start_indices is not None and len(test_start_indices) > 0:
        num_samples = len(test_start_indices)
    else:
        num_samples = len(test_temperatures)
    
    # 分批处理
    for i in range(0, num_samples, batch_size):
        batch_indices = range(i, min(i + batch_size, num_samples))
        
        # 构建输入批次
        batch_inputs = []
        batch_targets = []
        
        for idx in batch_indices:
            if test_start_indices is not None and len(test_start_indices) > 0:
                # 使用起始索引
                start_idx = test_start_indices[idx]
                # 确保不超过数据范围
                end_idx = min(start_idx + config.block_size, len(test_data))
                # 获取输入序列（已经是截断后的序列）
                seq = test_data[start_idx:end_idx]
                # 如果序列长度不足，填充0
                if len(seq) < config.block_size:
                    seq = np.pad(seq, (0, config.block_size - len(seq)), 'constant')
            else:
                # 如果没有起始索引，使用样本索引
                start_idx = idx
                end_idx = min(start_idx + config.block_size, len(test_data))
                seq = test_data[start_idx:end_idx]
                if len(seq) < config.block_size:
                    seq = np.pad(seq, (0, config.block_size - len(seq)), 'constant')
            
            batch_inputs.append(seq)
            # 归一化目标温度
            norm_target = (test_temperatures[idx] - temp_mean) / temp_std
            batch_targets.append(norm_target)
        
        # 转换为张量
        inputs = torch.tensor(batch_inputs, dtype=torch.long, device=device)
        targets = torch.tensor(batch_targets, dtype=torch.float32, device=device)
        
        # 前向传播
        with torch.no_grad():
            predictions, _ = model(inputs, targets)
        
        # 反归一化预测值
        predictions = predictions.cpu().numpy() * temp_std + temp_mean
        # 反归一化目标值
        targets = targets.cpu().numpy() * temp_std + temp_mean
        
        # 收集结果
        all_predictions.extend(predictions)
        all_targets.extend(targets)
    
    # 计算评估指标
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    
    mae = np.mean(np.abs(all_predictions - all_targets))
    rmse = np.sqrt(mean_squared_error(all_targets, all_predictions))
    r2 = r2_score(all_targets, all_predictions)
    
    return mae, rmse, r2, all_predictions, all_targets


def main():
    # 配置参数
    checkpoint_path = "/lab/Jky/code/SynPathLM/synpathlm/regression/synpathlm-b/outs/sinter_outs/v1/ckpt.pt"  # 替换为你的检查点路径
    dataset_dir = "/lab/Jky/code/SynPathLM/synpathlm/regression/synpathlm-b/data/sinter_bin"  # 替换为你的数据集路径
    batch_size = 32
    
    # 加载检查点
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    
    # 获取模型配置
    model_args = checkpoint["model_args"]
    config = GPTConfig(**model_args)
    
    # 获取归一化参数（如果存在）
    temp_mean = checkpoint.get("temp_mean")
    temp_std = checkpoint.get("temp_std")
    print(f"Using temperature normalization: mean={temp_mean:.2f}, std={temp_std:.2f}")
    
    # 创建模型
    model = GPT(config)
    
    # 加载模型权重
    model.load_state_dict(checkpoint["model"])
    
    # 将模型移动到合适的设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # 加载测试数据
    test_data, test_temperatures, test_start_indices = load_test_data(dataset_dir)
    
    # 评估模型
    mae, rmse, r2, predictions, targets = evaluate_model(
        model, test_data, test_temperatures, test_start_indices, 
        config, batch_size, temp_mean, temp_std
    )
    
    # 打印结果
    print(f"Test Results:")
    print(f"MAE: {mae:.2f}°C")
    print(f"RMSE: {rmse:.2f}°C")
    print(f"R²: {r2:.4f}")
    

if __name__ == "__main__":
    main()