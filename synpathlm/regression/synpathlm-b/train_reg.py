
"""
Adapted from:
https://github.com/karpathy/nanoGPT/blob/eba36e84649f3c6d840a93092cb779a260544d08/train.py
"""
import os
from dataclasses import dataclass
from typing import Union
import math
import time
import sys
import atexit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json

from Model import parse_config
from omegaconf import OmegaConf
import numpy as np
import torch
import pickle
from contextlib import nullcontext
import torch.nn.functional as F
from Model import (
    GPT,
    GPTConfig,
)

@dataclass
class TrainDefaults:
    out_dir: str = "/lab/Jky/code/SynPathLM/synpathlm/regression/synpathlm-b/outs/sinter_outs/v1"
    eval_interval: int = 200
    log_interval: int = 200
    eval_iters_train: int = 100
    eval_iters_val: int = 100
    eval_only: bool = False
    always_save_checkpoint: bool = False
    init_from: str = "scratch"

    # 数据相关
    dataset: str = "/lab/Jky/code/SynPathLM/synpathlm/regression/synpathlm-b/data/sinter_bin"
    
    block_size: int = 156
    gradient_accumulation_steps: int = 4
    batch_size: int = 64
    # 模型相关
    n_layer: int = 3
    n_head: int = 5
    n_embd: int = 520
    reg_hidden: int = 1024
    dropout: float = 0
    learning_rate: float = 1e-4 # 学习率 1e-4

    min_lr: float = 1e-6 # 最小学习率，建议为learning_rate的1/10 1e-6
    weight_decay: float = 0
    seed: int=1337
    bias: bool = True
    # AdamW优化器
    
    max_iters: int = 30000
    beta1: float = 0.9
    beta2: float = 0.99
    grad_clip: float = 1.0
    # 学习率衰减设置
    decay_lr: bool = True
    warmup_iters: int = 1500
    lr_decay_iters: int = 30000
    

    # 系统相关
    device: str = "cuda:1"
    dtype: str = "float32"
    compile: bool = False
    underrep_p: float = 0
    validate: bool = True
    patience: int = 15


def read_start_indices(
    max_start_index: int,
    data_dir: str,
    starts_fname: str,
    on_condition: bool = True,
    required: bool = False,
) -> Union[torch.Tensor, None]:
    start_indices = None
    starts_path = os.path.join(data_dir, starts_fname)
    
    if on_condition:
        if os.path.exists(starts_path):
            print(f"Reading start indices from {starts_path}...")
            with open(starts_path, "rb") as f:
                start_indices = torch.tensor(pickle.load(f))
            start_indices = start_indices[start_indices <= max_start_index]
        elif required:
            raise Exception(f"Expected to find a file in dataset dir named '{starts_fname}'")
    
    return start_indices


if __name__ == "__main__":
    C = parse_config(TrainDefaults)
    os.makedirs(C.out_dir, exist_ok=True)

    # Tee输出到文件
    class _Tee:
        def __init__(self, stream, logfile):
            self.stream = stream
            self.logfile = logfile
        def write(self, data):
            self.stream.write(data)
            self.logfile.write(data)
        def flush(self):
            self.stream.flush()
            self.logfile.flush()

    _orig_stdout, _orig_stderr = sys.stdout, sys.stderr
    _log_path = os.path.join(C.out_dir, "terminal_out.log")
    _log_fp = open(_log_path, "a", buffering=1)
    sys.stdout = _Tee(_orig_stdout, _log_fp)
    sys.stderr = _Tee(_orig_stderr, _log_fp)

    def _restore_streams():
        try:
            sys.stdout = _orig_stdout
            sys.stderr = _orig_stderr
        finally:
            try:
                _log_fp.close()
            except Exception:
                pass

    atexit.register(_restore_streams)

    print("Using configuration:")
    print(OmegaConf.to_yaml(C))
    print(f"Creating {C.out_dir}...")

    # 设置随机种子
    torch.manual_seed(C.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device_type = "cuda" if "cuda" in C.device else "cpu"
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[C.dtype]
    ctx = nullcontext() if device_type == "cpu" else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

    if not C.dataset:
        raise Exception("The 'dataset' option is required and cannot be empty")

    # 加载训练集和验证集的二进制数据
    train_data = np.memmap(os.path.join(C.dataset, "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(C.dataset, "val.bin"), dtype=np.uint16, mode="r") if C.validate else None

    # 加载温度标签（从npy文件）
    def load_temperatures(split):
        temp_path = os.path.join(C.dataset, f"{split}_temps.npy")
        if os.path.exists(temp_path):
            temperatures = np.load(temp_path)
            return temperatures.astype(np.float32)
        else:
            # 如果npy文件不存在，则从json提取（为了兼容性）
            print(f"Warning: {temp_path} not found, extracting temperatures from JSON...")
            data_path = os.path.join(C.dataset, f"{split}.json")
            temperatures = []
            
            def extract_temperature(token_ids):
                """从token序列中提取温度值"""
                try:
                    # 找到calcin token的位置（119是"calcin"的token_id, sinter:124 ）
                    calcin_idx = token_ids.index(124)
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
            
            with open(data_path, "r") as f:
                data = json.load(f)
                for sample in data:
                    temp = extract_temperature(sample["token_ids"])
                    temperatures.append(temp)
            
            # 保存为npy文件供下次使用
            np.save(temp_path, np.array(temperatures, dtype=np.float32))
            print(f"Saved temperatures to {temp_path}")
            
            return np.array(temperatures, dtype=np.float32)
    
    # 在加载温度标签后添加归一化代码
    train_temperatures = load_temperatures("train")
    val_temperatures = load_temperatures("val") if C.validate else None

    # 计算训练集温度的均值和标准差
    temp_mean = train_temperatures.mean()
    temp_std = train_temperatures.std()
    print(f"Training temperature mean: {temp_mean:.2f}, std: {temp_std:.2f}")

    # 归一化温度标签
    train_temperatures = (train_temperatures - temp_mean) / temp_std
    if C.validate:
        val_temperatures = (val_temperatures - temp_mean) / temp_std

    # 读取起始索引
    start_indices = read_start_indices(
        max_start_index=len(train_data) - C.block_size,
        data_dir=C.dataset,
        starts_fname="starts.pkl",
    )

    start_indices_val = read_start_indices(
        max_start_index=(len(val_data) - C.block_size) if C.validate else -1,
        data_dir=C.dataset,
        starts_fname="starts_val.pkl",
        on_condition=C.validate,
    )

    # 记录与绘图辅助
    eval_steps: list[int] = []
    eval_train_losses: list[float] = []
    eval_val_losses: list[float] = []
    eval_train_maes: list[float] = []
    eval_val_maes: list[float] = []
    iter_steps: list[int] = []
    iter_losses: list[float] = []
    saved_ckpt_steps: list[int] = []

    def _save_loss_plot():
        try:
            plt.figure(figsize=(12, 6))
            
            # 创建两个子图
            plt.subplot(1, 2, 1)
            # 损失曲线
            if len(iter_steps) > 0:
                plt.plot(iter_steps, iter_losses, color="#999999", alpha=0.6, label="iter loss (train, noisy)")
            if len(eval_steps) > 0 and len(eval_train_losses) == len(eval_steps):
                plt.plot(eval_steps, eval_train_losses, "-o", color="#1f77b4", label="train loss (eval mode)")
            if C.validate and len(eval_steps) > 0 and len(eval_val_losses) == len(eval_steps):
                plt.plot(eval_steps, eval_val_losses, "-o", color="#d62728", label="val loss")
            plt.xlabel("iter")
            plt.ylabel("MSE Loss")
            plt.title("Training/Validation Loss")
            plt.legend()
            plt.grid(True, linestyle=":", alpha=0.4)
            
            # MAE曲线
            plt.subplot(1, 2, 2)
            if len(eval_steps) > 0 and len(eval_train_maes) == len(eval_steps):
                plt.plot(eval_steps, eval_train_maes, "-o", color="#1f77b4", label="train MAE")
            if C.validate and len(eval_steps) > 0 and len(eval_val_maes) == len(eval_steps):
                plt.plot(eval_steps, eval_val_maes, "-o", color="#d62728", label="val MAE")
            plt.xlabel("iter")
            plt.ylabel("MAE (°C)")
            plt.title("Mean Absolute Error")
            plt.legend()
            plt.grid(True, linestyle=":", alpha=0.4)
            
            plt.tight_layout()
            out_png = os.path.join(C.out_dir, "loss_curves.png")
            plt.savefig(out_png)
            plt.close()
        except Exception as e:
            print(f"Warning: failed to save loss plot: {e}")

    def get_batch(split):
        data = train_data if split == "train" else val_data
        temperatures = train_temperatures if split == "train" else val_temperatures
        start_indices = start_indices if split == "train" else start_indices_val
        
        # 确保我们有可用的起始索引
        if start_indices is not None and len(start_indices) > 0:
            # 从起始索引中随机选择
            selected_indices = torch.randint(len(start_indices), (C.batch_size,))
            actual_indices = start_indices[selected_indices]
            
            # 获取对应的温度标签
            y = torch.tensor([temperatures[i] for i in selected_indices], dtype=torch.float32)
        else:
            # 如果没有起始索引，回退到随机选择，但要确保不超过温度数组的范围
            max_index = min(len(data) - C.block_size, len(temperatures) - 1)
            actual_indices = torch.randint(max_index, (C.batch_size,))
            
            # 获取对应的温度标签
            y = torch.tensor([temperatures[i] for i in actual_indices], dtype=torch.float32)
        
        # 构建输入序列
        x = torch.stack([torch.from_numpy((data[i:i+C.block_size]).astype(np.int64)) for i in actual_indices])
        
        if device_type == "cuda":
            x = x.pin_memory().to(C.device, non_blocking=True)
            y = y.to(C.device)
        else:
            x = x.to(C.device)
            y = y.to(C.device)
        
        return x, y

    # 训练状态变量初始化
    iter_num = 0
    best_val_loss = 1e9
    no_improve_count = 0

    # 读取meta信息
    meta_path = os.path.join(C.dataset, "meta.pkl")
    meta_vocab_size = None
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        meta_vocab_size = meta["vocab_size"]
        print(f"Found vocab_size = {meta_vocab_size} (inside {meta_path})")

    # 构建模型参数字典
    model_args = dict(n_layer=C.n_layer, n_head=C.n_head, n_embd=C.n_embd, block_size=C.block_size,
                      bias=C.bias, vocab_size=None, dropout=C.dropout, reg_hidden=C.reg_hidden)
    
    if C.init_from == "scratch":
        print("Initializing a new regression model from scratch...")
        if meta_vocab_size is None:
            print("Defaulting to vocab_size of 371...")
        model_args["vocab_size"] = meta_vocab_size if meta_vocab_size is not None else 371
        gptconf = GPTConfig(**model_args)
        model = GPT(gptconf)
    
    elif C.init_from == "resume":
        print(f"Resuming training from {C.out_dir}...")
        ckpt_path = os.path.join(C.out_dir, "ckpt.pt")
        checkpoint = torch.load(ckpt_path, map_location=C.device)
        checkpoint_model_args = checkpoint["model_args"]
        
        for k in ["n_layer", "n_head", "n_embd", "block_size", "bias", "vocab_size", "reg_hidden"]:
            # 兼容旧检查点：若缺少reg_hidden则使用当前配置值
            model_args[k] = checkpoint_model_args.get(k, model_args.get(k))
        
        gptconf = GPTConfig(**model_args)
        model = GPT(gptconf)
        state_dict = checkpoint["model"]
        
        unwanted_prefix = "_orig_mod."
        for k, v in list(state_dict.items()):
            if k.startswith(unwanted_prefix):
                state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
        
        model.load_state_dict(state_dict)
        iter_num = checkpoint["iter_num"]
        best_val_loss = checkpoint["best_val_loss"]
        temp_mean = checkpoint["temp_mean"]  # 加载均值
        temp_std = checkpoint["temp_std"]    # 加载标准差

    if C.block_size < model.config.block_size:
        model.crop_block_size(C.block_size)
        model_args["block_size"] = C.block_size

    try:
        model_cfg_yaml_path = os.path.join(C.out_dir, "model_config.yaml")
        OmegaConf.save(config=OmegaConf.create(model_args), f=model_cfg_yaml_path)
        print(f"Saved model config to {model_cfg_yaml_path}")
    except Exception as e:
        print(f"Warning: failed to save model_config.yaml due to: {e}")

    model.to(C.device)
    scaler = torch.cuda.amp.GradScaler(enabled=(C.dtype == "float16"))
    optimizer = model.configure_optimizers(C.weight_decay, C.learning_rate, (C.beta1, C.beta2))
    if C.init_from == "resume":
        optimizer.load_state_dict(checkpoint["optimizer"])

    if C.compile:
        print("Compiling the model (takes a ~minute)...")
        unoptimized_model = model
        model = torch.compile(model)

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        
        for split, eval_iters in [("train", C.eval_iters_train), ("val", C.eval_iters_val)]:
            if split == "val" and not C.validate:
                continue
                
            losses = torch.zeros(eval_iters)
            maes = torch.zeros(eval_iters)  # 反归一化后的MAE
            
            for k in range(eval_iters):
                X, Y_temp = get_batch(split)
                with ctx:
                    prediction, loss = model(X, Y_temp)
                losses[k] = loss.item()
                # 反归一化预测和真实值
                prediction_actual = prediction * temp_std + temp_mean
                Y_temp_actual = Y_temp * temp_std + temp_mean
                maes[k] = F.l1_loss(prediction_actual, Y_temp_actual).item()
            
            out[f"{split}_mse"] = losses.mean().item()
            out[f"{split}_mae"] = maes.mean().item()
        
        model.train()
        return out

    # 学习率调度函数
    def get_lr(it):
        if it < C.warmup_iters:
            return C.learning_rate * it / C.warmup_iters
        if it > C.lr_decay_iters:
            return C.min_lr
        decay_ratio = (it - C.warmup_iters) / (C.lr_decay_iters - C.warmup_iters)
        assert 0 <= decay_ratio <= 1
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return C.min_lr + coeff * (C.learning_rate - C.min_lr)

    # 训练主循环
    X, Y = get_batch("train")
    t0 = time.time()
    local_iter_num = 0
    running_mfu = -1.0
    
    while True:
        lr = get_lr(iter_num) if C.decay_lr else C.learning_rate
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        if iter_num % C.eval_interval == 0:
            losses = estimate_loss()
            
            if C.validate:
                print(f"step {iter_num}: train loss {losses['train_mse']:.4f}, val loss {losses['val_mse']:.4f}")
                print(f"          train MAE {losses['train_mae']:.2f}°C, val MAE {losses['val_mae']:.2f}°C")
                
                # 记录评估态损失和MAE
                eval_steps.append(iter_num)
                eval_train_losses.append(float(losses['train_mse']))
                eval_val_losses.append(float(losses['val_mse']))
                eval_train_maes.append(float(losses['train_mae']))
                eval_val_maes.append(float(losses['val_mae']))
            else:
                print(f"step {iter_num}: train loss {losses['train_mse']:.4f}")
                print(f"          train MAE {losses['train_mae']:.2f}°C")
                eval_steps.append(iter_num)
                eval_train_losses.append(float(losses['train_mse']))
                eval_train_maes.append(float(losses['train_mae']))
            
            # 判断是否需要保存检查点
            _saved_now = False
            if (C.validate and losses.get('val_mse', float("inf")) < best_val_loss) or C.always_save_checkpoint:
                if C.validate and losses.get('val_mse', float("inf")) < best_val_loss:
                    no_improve_count = 0
                best_val_loss = losses['val_mse'] if C.validate else 0.
                
                if iter_num > 0:
                    checkpoint = {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "model_args": model_args,
                        "iter_num": iter_num,
                        "best_val_loss": best_val_loss,
                        "temp_mean": temp_mean,  # 保存均值
                        "temp_std": temp_std,    # 保存标准差
                        "config": dict(C),
                    }
                    print(f"iter_num:{iter_num} saving checkpoint to {C.out_dir}...")
                    torch.save(checkpoint, os.path.join(C.out_dir, "ckpt.pt"))
                    saved_ckpt_steps.append(iter_num)
                    _saved_now = True
            if C.validate and not _saved_now:
                no_improve_count += 1
                print(f"[EarlyStopping] val loss no improve for {no_improve_count} evals (patience={C.patience})")
            
            _save_loss_plot()
            
            if C.validate and no_improve_count >= C.patience:
                print(f"[EarlyStopping] val loss no improve for {C.patience} evals, stop training early.")
                break
        
        if iter_num == 0 and C.eval_only:
            break

        # 前向-反向-参数更新
        for micro_step in range(C.gradient_accumulation_steps):
            X, Y_temp = get_batch("train")
            
            with ctx:
                prediction, loss = model(X, Y_temp)
                loss = loss / C.gradient_accumulation_steps
            
            scaler.scale(loss).backward()
        
        if C.grad_clip != 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), C.grad_clip)
        
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        t1 = time.time()
        dt = t1 - t0
        t0 = t1
        
        if iter_num % C.log_interval == 0:
            lossf = loss.item() * C.gradient_accumulation_steps
            # 反归一化计算MAE
            prediction_actual = prediction * temp_std + temp_mean
            Y_temp_actual = Y_temp * temp_std + temp_mean
            mae = F.l1_loss(prediction_actual, Y_temp_actual).item()
            
            if local_iter_num >= 5:
                mfu = model.estimate_mfu(C.batch_size * C.gradient_accumulation_steps, dt)
                running_mfu = mfu if running_mfu == -1.0 else 0.9 * running_mfu + 0.1 * mfu
            
            print(f"iter {iter_num}: loss {lossf:.4f}, MAE {mae:.2f}°C, time {dt * 1000:.2f}ms, mfu {running_mfu * 100:.2f}%")
            iter_steps.append(iter_num)
            iter_losses.append(float(lossf))
        
        iter_num += 1
        local_iter_num += 1

        if iter_num > C.max_iters:
            break

    _save_loss_plot()