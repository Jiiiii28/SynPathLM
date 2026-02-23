import os
import csv
from dataclasses import dataclass
from contextlib import nullcontext
from omegaconf import OmegaConf
import torch
import time
from tqdm import tqdm

from _tokenizer import JSONTokenizer
from Model import parse_config, GPT, GPTConfig

@dataclass
class SampleDefaults:
    # 参数设置
    num_samples: int = 10
    max_new_tokens: int = 200
    temperature: float = 1.0
    top_k: int = 10
    seed: int = 1337
    device: str = "cuda"
    dtype: str = "float32"
    compile: bool = False

    out_dir: str = "/lab/Jky/code/SynPathLM/outs/v1"  # 含ckpt.pt的文件夹
    input_csv: str = "/lab/Jky/code/SynPathLM/outs/prompts.csv"
    # 输出文件路径（用户必须指定）
    output_csv: str = "/lab/Jky/code/SynPathLM/outs/v1/generate_samples.csv"

def main():
    # 解析配置
    C = parse_config(SampleDefaults)

    # 确保输出文件所在目录存在
    os.makedirs(os.path.dirname(C.output_csv), exist_ok=True)

    # 打印当前配置
    print("Using configuration:")
    print(OmegaConf.to_yaml(C))

    # 设定随机种子
    torch.manual_seed(C.seed)
    if "cuda" in C.device:
        torch.cuda.manual_seed(C.seed)

    # 允许在 matmul 和 cudnn 中使用 tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # 根据设备选择自动混合精度的上下文
    device_type = "cuda" if "cuda" in C.device else "cpu"
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[C.dtype]
    ctx = nullcontext() if device_type == "cpu" else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

    # 初始化分词器
    tokenizer = JSONTokenizer()

    # 加载检查点
    ckpt_path = os.path.join(C.out_dir, "ckpt.pt")
    checkpoint = torch.load(ckpt_path, map_location=C.device)

    # 从检查点恢复 GPT 配置并构建模型骨架
    model_args = checkpoint["model_args"]
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)

    # 处理可能由 torch.compile 引入的前缀
    state_dict = checkpoint["model"]
    unwanted_prefix = "_orig_mod."
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)

    # 加载权重到模型
    model.load_state_dict(state_dict)

    # 切换到评估模式并移动到目标设备
    model.eval()
    model.to(C.device)

    # 可选：PyTorch 2.0 编译以加速推理
    if C.compile:
        model = torch.compile(model)

    # 读取输入CSV文件
    with open(C.input_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames

    # 添加样本列到字段名
    for i in range(C.num_samples):
        fieldnames.append(f"sample_{i+1}")

    # 处理每一行
    with open(C.output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        # 创建简洁的进度条
        progress_bar = tqdm(
            rows,
            desc="Generating",
            unit="prompt",
            bar_format="{desc}: {percentage:.0f}%|{bar}| {n_fmt}/{total_fmt} [Time: {elapsed}<{remaining}]"
        )

        for row in progress_bar:
            prompt = row["prompt"]

            # 分词和编码
            tokens = tokenizer.tokenize_text(prompt)
            start_ids = tokenizer.encode(tokens)
            x = torch.tensor(start_ids, dtype=torch.long, device=C.device)[None, ...]

            # 生成样本
            samples = []
            with torch.inference_mode():
                with ctx:
                    # 针对同一提示，重复输入一次性生成多条样本（无填充，避免质量下降）
                    x_repeat = x.repeat(C.num_samples, 1)
                    y = model.generate(x_repeat, C.max_new_tokens, temperature=C.temperature, top_k=C.top_k)
                    for i_sample in range(C.num_samples):
                        generated_tokens = y[i_sample].tolist()[len(start_ids):]
                        generated_text = tokenizer.decode(generated_tokens)
                        samples.append(generated_text)

            # 添加样本到行
            for i, sample in enumerate(samples):
                row[f"sample_{i+1}"] = sample

            # 写入行
            writer.writerow(row)

    print(f"All samples generated and saved to {C.output_csv}")

if __name__ == "__main__":
    main()