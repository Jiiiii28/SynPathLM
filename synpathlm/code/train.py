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

from Model import parse_config
from omegaconf import OmegaConf
import numpy as np
import torch
import pickle
from contextlib import nullcontext

from Model import (
    GPT,
    GPTConfig,
)



@dataclass
class TrainDefaults:
    out_dir: str = "/lab/Jky/code/SynPathLM/outs/v1"   # 模型检查点保存的文件夹路径
    eval_interval: int = 500  # 多久在验证集上评估保存一次
    log_interval: int = 250  # 多久打印一次日志
    eval_iters_train: int = 100  # 训练集评估时的迭代次数
    eval_iters_val: int = 100  # 验证集评估时的迭代次数
    eval_only: bool = False  # 如果为True，脚本在第一次评估后直接退出
    always_save_checkpoint: bool = False  # 如果为True，每次评估后都保存检查点（默认False）
    init_from: str = "scratch"  # 'scratch'表示从头训练，'resume'表示从断点恢复

    # 数据相关
    dataset: str = "/lab/Jky/code/SynPathLM/synpathlm/data/processed_tokenized_bin"  # 包含已编码token的.bin文件的文件夹路径
    gradient_accumulation_steps: int = 6  # 用于模拟更大批量的梯度累积步数 1
    batch_size: int = 96   # 如果gradient_accumulation_steps > 1，这是微批量大小（默认36）
    block_size: int = 156  # 上下文长度，最多包含block_size个前序字符 从1024减少到256，因为您的最大长度只有136

    # 模型相关
    n_layer: int = 8  # Transformer层数
    n_head: int = 8  # 注意力头数
    n_embd: int = 384  # 嵌入维度
    dropout: float = 0.3  # 预训练时建议为0，微调时可尝试0.1+
    bias: bool = True  # LayerNorm和Linear层是否使用偏置

    # AdamW优化器
    learning_rate: float = 3e-5  # 最大学习率 3e-4
    max_iters: int = 30000  # 总训练迭代次数
    weight_decay: float = 0.1  # 权重衰减
    beta1: float = 0.9  # AdamW的beta1参数
    beta2: float = 0.99  # AdamW的beta2参数，token数较小时建议大一点
    grad_clip: float = 1.0  # 梯度裁剪阈值，0.0表示不裁剪

    # 学习率衰减设置
    decay_lr: bool = True  # 是否使用学习率衰减
    warmup_iters: int = 1000  # 学习率预热步数 减少预热步数
    lr_decay_iters: int = 30000  # 学习率衰减步数，建议与max_iters一致
    min_lr: float = 3e-7  # 最小学习率，建议为learning_rate的1/10 3e-5 

    # 系统相关
    device: str = "cuda:2"  # 设备类型，如'cpu'、'cuda'、'cuda:0'、'cuda:1'等
    dtype: str = "float32"  # 数据类型，可选'float32'、'bfloat16'、'float16'，float16会自动使用GradScaler 使用float32，因为模型较小
    compile: bool = False  # 是否使用PyTorch 2.0的编译加速
    underrep_p: float = 0.0  # 欠采样概率
    validate: bool = True  # 是否使用验证集评估模型（默认False）
    patience: int = 15 # 验证集损失无提升时容忍的评估次数（早停） 增加耐心值，因为训练可能更不稳定




def read_start_indices(
    max_start_index: int,      # 最大起始索引值，用于过滤超出范围的索引
    data_dir: str,             # 数据集目录路径
    starts_fname: str,         # 起始索引文件名
    on_condition: bool = True, # 是否启用读取条件（默认启用）
    required: bool = False,    # 文件是否必需（默认非必需）
) -> Union[torch.Tensor, None]:
    """
    读取起始索引文件，用于训练时的数据采样
    
    Args:
        max_start_index: 最大起始索引值，防止序列越界
        data_dir: 数据集目录路径
        starts_fname: 起始索引文件名
        on_condition: 是否启用读取条件，为False时直接返回None
        required: 文件是否必需，为True且文件不存在时会抛出异常
    
    Returns:
        torch.Tensor: 起始索引张量，已排序且过滤了越界索引
        None: 如果条件不满足或文件不存在
    """
    start_indices = None
    starts_path = os.path.join(data_dir, starts_fname)  # 构建完整的文件路径
    
    if on_condition:  # 只有在启用条件下才读取文件
        if os.path.exists(starts_path):  # 检查文件是否存在
            print(f"Reading start indices from {starts_path}...")
            with open(starts_path, "rb") as f:  # 以二进制模式打开文件
                start_indices = torch.tensor(pickle.load(f))  # 加载pickle文件并转换为张量，应该是已排序的
            
            # 移除会导致序列越界的索引（索引值不能超过max_start_index）
            start_indices = start_indices[start_indices <= max_start_index]
        elif required:  # 如果文件是必需的但不存在，抛出异常
            raise Exception(f"Expected to find a file in dataset dir named '{starts_fname}'")
    
    return start_indices  # 返回起始索引张量或None


if __name__ == "__main__":
    # 解析配置，生成配置对象C，包含所有训练参数
    C = parse_config(TrainDefaults)

    # 创建输出目录（用于保存模型检查点等），如果不存在则自动创建
    os.makedirs(C.out_dir, exist_ok=True)

    # 将终端输出同时写入文件（tee 到 terminal_out.log）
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

    # 打印当前使用的配置参数
    print("Using configuration:")
    print(OmegaConf.to_yaml(C))

    # 输出目录提示
    print(f"Creating {C.out_dir}...")

    # 设置随机种子，保证实验可复现
    torch.manual_seed(1337)
    # 允许在matmul和cudnn中使用tf32，提高训练速度（仅对A100等新卡有效）
    torch.backends.cuda.matmul.allow_tf32 = True  # 允许matmul使用tf32
    torch.backends.cudnn.allow_tf32 = True  # 允许cudnn使用tf32
    # 判断设备类型（cuda或cpu），后续用于自动混合精度
    device_type = "cuda" if "cuda" in C.device else "cpu"  # 供torch.autocast使用
    # 根据dtype选择PyTorch的数据类型
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[C.dtype]
    # 设置自动混合精度上下文（仅在cuda上生效）
    ctx = nullcontext() if device_type == "cpu" else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

    # 检查数据集路径是否设置
    if not C.dataset:
        raise Exception("The 'dataset' option is required and cannot be empty")

    # 加载训练集和验证集的二进制数据（np.memmap方式，节省内存）
    train_data = np.memmap(os.path.join(C.dataset, "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(C.dataset, "val.bin"), dtype=np.uint16, mode="r") if C.validate else None

    # 读取训练集的起始索引（用于采样batch）
    cif_start_indices = read_start_indices(
        max_start_index=len(train_data) - C.block_size,
        data_dir=C.dataset,
        starts_fname="starts.pkl",
    )

    # 读取验证集的起始索引（仅在validate为True时使用）
    cif_start_indices_val = read_start_indices(
        max_start_index=(len(val_data) - C.block_size) if C.validate else -1,
        data_dir=C.dataset,
        starts_fname="starts_val.pkl",
        on_condition=C.validate,
    )

    # 读取欠采样的起始索引（用于欠采样训练，underrep_p>0时必需）
    cif_start_indices_underrep = read_start_indices(
        max_start_index=len(train_data) - C.block_size,
        data_dir=C.dataset,
        starts_fname="starts_underrep.pkl",
        on_condition=C.underrep_p > 0,
        required=True,
    )

    # --------- 记录与绘图辅助 ---------
    eval_steps: list[int] = []
    eval_train_losses: list[float] = []
    eval_val_losses: list[float] = []
    iter_steps: list[int] = []
    iter_losses: list[float] = []
    saved_ckpt_steps: list[int] = []

    def _save_loss_plot():
        try:
            plt.figure(figsize=(10, 6))
            # 即时训练损失（稀疏采样于log_interval）
            if len(iter_steps) > 0:
                plt.plot(iter_steps, iter_losses, color="#999999", alpha=0.6, label="iter loss (train, noisy)")
            # 评估态训练/验证损失
            if len(eval_steps) > 0 and len(eval_train_losses) == len(eval_steps):
                plt.plot(eval_steps, eval_train_losses, "-o", color="#1f77b4", label="train loss (eval mode)")
            if C.validate and len(eval_steps) > 0 and len(eval_val_losses) == len(eval_steps):
                plt.plot(eval_steps, eval_val_losses, "-o", color="#d62728", label="val loss")
            # 保存检查点标注
            if len(saved_ckpt_steps) > 0:
                for s in saved_ckpt_steps:
                    plt.axvline(s, color="#2ca02c", linestyle=":", alpha=0.5)
                # 在val曲线上标出保存点
                for s in saved_ckpt_steps:
                    if C.validate and s in eval_steps:
                        idx = eval_steps.index(s)
                        y = eval_val_losses[idx] if idx < len(eval_val_losses) else None
                        if y is not None:
                            plt.scatter([s], [y], color="#2ca02c", marker="*", s=120, zorder=5, label=None)
            plt.xlabel("iter")
            plt.ylabel("loss")
            plt.title("Training/Validation Loss vs Iter")
            plt.legend()
            plt.grid(True, linestyle=":", alpha=0.4)
            out_png = os.path.join(C.out_dir, "loss_curves.png")
            plt.tight_layout()
            plt.savefig(out_png)
            plt.close()
        except Exception as e:
            print(f"Warning: failed to save loss plot: {e}")

    def get_batch(split):
        """
        获取训练或验证批次数据
        
        Args:
            split: 数据集分割类型，"train"表示训练集，"val"表示验证集
        
        Returns:
            tuple: (x, y) 输入序列和目标序列的张量对
        """
        # 根据分割类型选择对应的数据集
        data = train_data if split == "train" else val_data

        # 随机生成起始索引，确保序列不会越界
        ix = torch.randint(len(data) - C.block_size, (C.batch_size,))
        
        if split == "train":  # 训练集采样策略
            if C.underrep_p is not None and np.random.random() < C.underrep_p:
                # 欠采样策略：以underrep_p概率从欠采样索引中随机选择
                ix = cif_start_indices_underrep[torch.randperm(len(cif_start_indices_underrep))[:C.batch_size]]
            elif cif_start_indices is not None:
                # 正常采样：从预定义的起始索引中随机选择
                ix = cif_start_indices[torch.randperm(len(cif_start_indices))[:C.batch_size]]
        elif cif_start_indices_val is not None:  # 验证集采样策略
            # 验证集：从验证集特定的起始索引中随机选择
            ix = cif_start_indices_val[torch.randperm(len(cif_start_indices_val))[:C.batch_size]]

        # 构建输入序列x和目标序列y
        # x: 从索引i开始，长度为block_size的序列
        # y: 从索引i+1开始，长度为block_size的序列（用于预测下一个token）
        x = torch.stack([torch.from_numpy((data[i:i + C.block_size]).astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy((data[i + 1:i + 1 + C.block_size]).astype(np.int64)) for i in ix])

        if device_type == "cuda":
            # GPU模式：使用pin_memory和异步传输提高效率
            # pin_memory允许数据异步传输到GPU，non_blocking=True避免阻塞
            x, y = x.pin_memory().to(C.device, non_blocking=True), y.pin_memory().to(C.device, non_blocking=True)
        else:
            # CPU模式：直接传输到指定设备
            x, y = x.to(C.device), y.to(C.device)
        return x, y
    
    

    # 训练状态变量初始化
    iter_num = 0                    # 当前训练迭代次数
    best_val_loss = 1e9            # 最佳验证集损失值（初始化为很大的数）
    no_improve_count = 0           # 记录验证集损失无提升的连续次数（用于早停）

    # 读取meta信息（如词表大小），如果存在则用于模型配置
    meta_path = os.path.join(C.dataset, "meta.pkl")
    meta_vocab_size = None
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        meta_vocab_size = meta["vocab_size"]  # 获取词表大小
        print(f"Found vocab_size = {meta_vocab_size} (inside {meta_path})")

    # 构建模型参数字典，包含所有必要的模型配置
    model_args = dict(n_layer=C.n_layer, n_head=C.n_head, n_embd=C.n_embd, block_size=C.block_size,
                      bias=C.bias, vocab_size=None, dropout=C.dropout)
    
    if C.init_from == "scratch":
        # 从头开始训练：创建全新的模型
        print("Initializing a new model from scratch...")
        if meta_vocab_size is None:
            print("Defaulting to vocab_size of 371...")  # 如果没有元信息，使用默认词表大小
        model_args["vocab_size"] = meta_vocab_size if meta_vocab_size is not None else 371
        gptconf = GPTConfig(**model_args)  # 创建GPT配置对象
        model = GPT(gptconf)               # 根据配置创建GPT模型
    
    elif C.init_from == "resume":
        # 从检查点恢复训练：加载已有的模型状态
        print(f"Resuming training from {C.out_dir}...")
        ckpt_path = os.path.join(C.out_dir, "ckpt.pt")
        checkpoint = torch.load(ckpt_path, map_location=C.device)  # 加载检查点
        checkpoint_model_args = checkpoint["model_args"]
        
        # 强制关键参数与检查点一致，确保模型结构兼容
        for k in ["n_layer", "n_head", "n_embd", "block_size", "bias", "vocab_size"]:
            model_args[k] = checkpoint_model_args[k]
        
        gptconf = GPTConfig(**model_args)
        model = GPT(gptconf)
        state_dict = checkpoint["model"]
        
        # 修正state_dict中的key，去除PyTorch编译时添加的前缀
        unwanted_prefix = "_orig_mod."
        for k, v in list(state_dict.items()):
            if k.startswith(unwanted_prefix):
                state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
        
        # 加载模型权重
        model.load_state_dict(state_dict)
        # 恢复训练状态
        iter_num = checkpoint["iter_num"]
        best_val_loss = checkpoint["best_val_loss"]

    # 如果配置的block_size小于模型当前block_size，需要裁剪模型
    if C.block_size < model.config.block_size:
        model.crop_block_size(C.block_size)  # 裁剪模型的上下文长度
        model_args["block_size"] = C.block_size  # 更新参数字典，确保保存的检查点参数正确

    # 将当前模型结构参数保存为 YAML 文件
    try:
        model_cfg_yaml_path = os.path.join(C.out_dir, "model_config.yaml")
        OmegaConf.save(config=OmegaConf.create(model_args), f=model_cfg_yaml_path)
        print(f"Saved model config to {model_cfg_yaml_path}")
    except Exception as e:
        print(f"Warning: failed to save model_config.yaml due to: {e}")

    # 将模型移动到指定设备（GPU/CPU）
    model.to(C.device)

    # 初始化梯度缩放器（仅在使用float16时有效，用于防止梯度下溢）
    scaler = torch.cuda.amp.GradScaler(enabled=(C.dtype == "float16"))

    # 配置优化器（AdamW）
    optimizer = model.configure_optimizers(C.weight_decay, C.learning_rate, (C.beta1, C.beta2))
    if C.init_from == "resume":
        optimizer.load_state_dict(checkpoint["optimizer"])  # 恢复优化器状态

    # 是否使用PyTorch 2.0的编译加速功能
    if C.compile:
        print("Compiling the model (takes a ~minute)...")
        unoptimized_model = model  # 保存未编译的模型副本
        model = torch.compile(model)  # 编译模型以提高训练速度（需要PyTorch 2.0+）

    # ------------------ 评估函数定义 ------------------
    # 用于在训练/验证集上评估模型性能
    @torch.no_grad()  # 禁用梯度计算，节省内存和计算时间
    def estimate_loss():
        """
        评估模型在训练集和验证集上的损失
        
        Returns:
            dict: 包含训练集和验证集平均损失的字典
        """
        out = {}
        model.eval()  # 设置为评估模式（禁用dropout等）
        
        # 分别在训练集和验证集上评估
        for split, eval_iters in [("train", C.eval_iters_train), ("val", C.eval_iters_val)]:
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                X, Y = get_batch(split)  # 获取评估批次
                with ctx:  # 使用混合精度上下文
                    logits, loss = model(X, Y)  # 前向传播 loss为cross_entropy
                losses[k] = loss.item()  # 记录损失值
            out[split] = losses.mean()  # 计算平均损失
        
        model.train()  # 恢复训练模式
        return out

    # ------------------ 学习率调度函数 ------------------
    # 实现余弦退火+线性预热的组合学习率调度策略
    def get_lr(it):
        """
        根据当前迭代次数计算学习率
        
        Args:
            it: 当前迭代次数
        
        Returns:
            float: 当前应该使用的学习率
        """
        # 1) 线性预热阶段：从0线性增加到目标学习率
        if it < C.warmup_iters:
            return C.learning_rate * it / C.warmup_iters
        
        # 2) 衰减结束后：返回最小学习率
        if it > C.lr_decay_iters:
            return C.min_lr
        
        # 3) 余弦衰减阶段：使用余弦函数平滑衰减学习率
        decay_ratio = (it - C.warmup_iters) / (C.lr_decay_iters - C.warmup_iters)
        assert 0 <= decay_ratio <= 1  # 确保衰减比例在合理范围内
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # 余弦系数，范围0~1
        return C.min_lr + coeff * (C.learning_rate - C.min_lr)


    # ------------------ 训练主循环 ------------------
    X, Y = get_batch("train")  # 预取第一个训练批次，提高效率
    t0 = time.time()           # 记录训练开始时间
    local_iter_num = 0         # 当前进程的迭代次数（用于MFU统计）
    running_mfu = -1.0         # 运行中的MFU（Model FLOPs Utilization）统计值
    
    while True:  # 主训练循环
        # 根据学习率调度策略设置当前迭代的学习率
        lr = get_lr(iter_num) if C.decay_lr else C.learning_rate
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # 每eval_interval步评估一次模型性能，并根据条件保存检查点
        if iter_num % C.eval_interval == 0:
            if C.validate:
                losses = estimate_loss()  # 评估训练集和验证集损失
                print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
                # 记录评估态损失
                eval_steps.append(iter_num)
                eval_train_losses.append(float(losses["train"]))
                eval_val_losses.append(float(losses["val"]))
            else:
                # 仅记录训练损失
                losses = estimate_loss()
                print(f"step {iter_num}: train loss {losses['train']:.4f}")
                eval_steps.append(iter_num)
                eval_train_losses.append(float(losses["train"]))
            
            # 判断是否需要保存检查点
            _saved_now = False
            if (C.validate and losses.get("val", float("inf")) < best_val_loss) or C.always_save_checkpoint:
                # 验证集损失有提升，保存模型并重置早停计数
                if C.validate and losses.get("val", float("inf")) < best_val_loss:
                    no_improve_count = 0  # 重置无提升计数
                best_val_loss = losses["val"] if C.validate else 0.
                
                if iter_num > 0:  # 避免在第一步就保存
                    # 构建检查点数据
                    checkpoint = {
                        "model": model.state_dict(),           # 模型权重
                        "optimizer": optimizer.state_dict(),   # 优化器状态
                        "model_args": model_args,              # 模型参数
                        "iter_num": iter_num,                  # 当前迭代次数
                        "best_val_loss": best_val_loss,        # 最佳验证损失
                        "config": dict(C),                     # 完整配置
                    }
                    print(f"iter_num:{iter_num} saving checkpoint to {C.out_dir}...")
                    torch.save(checkpoint, os.path.join(C.out_dir, "ckpt.pt"))
                    saved_ckpt_steps.append(iter_num)
                    _saved_now = True
            if C.validate and not _saved_now:
                # 验证集损失无提升，计数加一
                no_improve_count += 1
                print(f"[EarlyStopping] val loss no improve for {no_improve_count} evals (patience={C.patience})")
            # 每次评估后尝试更新一次曲线图
            _save_loss_plot()
            
            # 早停判断：如果连续多次验证集损失无提升，提前结束训练
            if C.validate and no_improve_count >= C.patience:
                print(f"[EarlyStopping] val loss no improve for {C.patience} evals, stop training early.")
                break
        
        # 如果只是评估模式，评估一次后直接退出
        if iter_num == 0 and C.eval_only:
            break

        # 前向-反向-参数更新，支持梯度累积和混合精度训练
        for micro_step in range(C.gradient_accumulation_steps):
            with ctx:  # 使用混合精度上下文
                logits, loss = model(X, Y)  # 前向传播
            
            # 预取下一个batch，提高训练效率
            X, Y = get_batch("train")
            
            # 反向传播，float16时使用GradScaler防止梯度下溢
            scaler.scale(loss).backward()
        
        # 梯度裁剪：防止梯度爆炸
        if C.grad_clip != 0.0:
            scaler.unscale_(optimizer)  # 反缩放梯度
            torch.nn.utils.clip_grad_norm_(model.parameters(), C.grad_clip)  # 裁剪梯度范数
        
        # 优化器步进和scaler更新
        scaler.step(optimizer)  # 优化器更新参数
        scaler.update()         # 更新scaler状态
        
        # 清空梯度，节省内存
        optimizer.zero_grad(set_to_none=True)

        # 计时与日志输出
        t1 = time.time()
        dt = t1 - t0  # 计算本次迭代耗时
        t0 = t1       # 更新时间戳
        
        if iter_num % C.log_interval == 0:
            lossf = loss.item()  # 获取当前损失值
            
            if local_iter_num >= 5:  # 等待跑分稳定后再统计MFU
                # 计算模型FLOPs利用率（Model FLOPs Utilization）
                mfu = model.estimate_mfu(C.batch_size * C.gradient_accumulation_steps, dt)
                # 使用指数移动平均更新MFU统计
                running_mfu = mfu if running_mfu == -1.0 else 0.9 * running_mfu + 0.1 * mfu
            
            # 打印训练日志：迭代次数、损失、耗时、MFU
            print(f"iter {iter_num}: loss {lossf:.4f}, time {dt * 1000:.2f}ms, mfu {running_mfu * 100:.2f}%")
            # 记录即时训练损失（稀疏采样）
            iter_steps.append(iter_num)
            iter_losses.append(float(lossf))
        
        # 更新迭代计数
        iter_num += 1
        local_iter_num += 1

        # 检查是否达到最大迭代次数
        if iter_num > C.max_iters:
            break

    # 训练结束后再保存一次曲线
    _save_loss_plot()
