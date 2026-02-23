"""
Adapted from:
https://github.com/karpathy/nanoGPT/blob/eba36e84649f3c6d840a93092cb779a260544d08/model.py
"""
import math
from dataclasses import dataclass

import torch
from torch import Tensor
import torch.nn as nn
from torch.nn import functional as F

from Model import CIFTokenizer



# 会被train.py脚本的参数覆盖
@dataclass
class GPTConfig:
    block_size: int = 156  # 从1024减少到256，因为您的最大长度只有136
    vocab_size: int = 138  # 根据您的词汇表大小调整
    n_layer: int = 6       # 减少层数，适合中小型数据集
    n_head: int = 6        # 减少头数，与层数保持比例
    n_embd: int = 384      # 减少嵌入维度，适合较小的词汇表
    dropout: float = 0.1   # 添加dropout防止过拟合
    bias: bool = True      # 保持偏置


class LayerNorm(nn.Module):

    def __init__(self, ndim: int, bias: bool):
        """
        初始化LayerNorm模块。

        :param ndim: 输入张量的维度
        :param bias: 是否在输出中添加可学习的偏置
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input: Tensor) -> Tensor:
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.flash = hasattr(torch.nn.functional, "scaled_dot_product_attention")
        if not self.flash:
            print("警告: 使用慢速注意力。Flash Attention需要PyTorch >= 2.0")
            # 因果掩码确保注意力只应用于输入序列的左侧
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x: Tensor) -> Tensor:
        """
        对给定张量应用因果自注意力，
        使用掩码防止对未来的位置进行注意力计算。

        :param x: 形状为(批次大小, 序列长度, 嵌入维度)的张量
        :returns: 应用因果自注意力操作的结果
        """
        B, T, C = x.size()  # 批次大小, 序列长度, 嵌入维度 (n_embd)

        # 计算所有头的查询、键、值，并将头维度移到批次维度前面
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)

        # 因果自注意力; 自注意力: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        if self.flash:
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout, is_causal=True)
        else:
            # 手动实现注意力
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v  # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # 重新组装所有头的输出

        y = self.resid_dropout(self.c_proj(y))
        return y


def gelu(x: Tensor) -> Tensor:
    """
    实现高斯误差线性单元(GELU)激活函数，如Google BERT和
    OpenAI GPT模型中所使用的。参见: "Gaussian Error Linear Units (GELUs)", https://arxiv.org/abs/1606.08415

    :param x: 将应用GELU激活函数的张量
    :returns: 应用GELU激活函数后的结果张量，
              具有与输入张量相同的形状
    """
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


class MLP(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = self.c_fc(x)
        x = gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x: Tensor) -> Tensor:
        """
        Transformer Block模块的前向传播。Block模块包括因果自注意力、
        层归一化和MLP，以及残差连接。

        :param x: transformer block的输入
        :returns: transformer block的输出，与输入具有相同的形状
        """
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()
        # 检查配置参数，确保词表大小和block_size已设置
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        # 构建Transformer主结构
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),  # token嵌入层
            wpe=nn.Embedding(config.block_size, config.n_embd),  # 位置嵌入层
            drop=nn.Dropout(config.dropout),                    # dropout层
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),  # 多层Transformer Block
            ln_f=LayerNorm(config.n_embd, bias=config.bias),     # 最终层归一化
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)  # 输出层（语言建模头）
        # https://paperswithcode.com/method/weight-tying
        # 权重绑定：token嵌入层和输出层权重共享，减少参数量
        self.transformer.wte.weight = self.lm_head.weight

        # 初始化所有参数
        self.apply(self._init_weights)
        # 对残差投影应用特殊的缩放初始化，按照GPT-2论文
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

        # 打印模型参数总数（单位：百万）
        print("参数数量: %.2fM" % (self.get_num_params()/1e6,))

    def get_num_params(self, non_embedding: bool = True) -> int:
        """
        返回模型中的参数数量。默认减去位置嵌入。
        由于权重绑定，token嵌入总是包含在内，因为它们用于最终层。

        :param non_embedding: 是否减去位置嵌入（默认为True）
        :returns: 模型中的参数数量
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        # 检查输入序列长度不能超过block_size
        assert t <= self.config.block_size, f"无法前向传播长度为{t}的序列，块大小仅为{self.config.block_size}"
        # 构造位置索引（形状为(1, t)）
        pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0)  # 形状 (1, t)

        # 前向传播GPT模型本身
        tok_emb = self.transformer.wte(idx)  # token嵌入，形状 (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos)  # 位置嵌入，形状 (1, t, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)  # token嵌入与位置嵌入相加后dropout
        for block in self.transformer.h:
            x = block(x)  # 依次通过每个Transformer Block
        x = self.transformer.ln_f(x)  # 最终层归一化

        if targets is not None:
            # 训练/评估阶段：计算所有位置的logits和交叉熵损失
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # 推理阶段：只计算最后一个位置的logits，不计算损失
            logits = self.lm_head(x[:, [-1], :]) # 注意：使用列表[-1]来保持时间维度
            loss = None

        return logits, loss

    def crop_block_size(self, block_size: int):
        # 模型手术，在必要时减小块大小
        # 例如，我们可能加载GPT2预训练模型检查点（块大小1024）
        # 但想为某个更小、更简单的模型使用更小的块大小
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])
        for block in self.transformer.h:
            block.attn.bias = block.attn.bias[:,:,:block_size,:block_size]

    def configure_optimizers(self, weight_decay, learning_rate, betas):
        """
        这个长函数不幸地做了一件非常简单的事情，并且非常防御性：
        我们将模型的所有参数分为两个桶：那些将经历权重衰减正则化的参数
        和那些不会的参数（偏置，以及层归一化/嵌入权重）。
        然后我们返回PyTorch优化器对象。
        """

        # 将所有参数分离为将经历和不将经历正则化权重衰减的参数
        decay = set()
        no_decay = set()
        whitelist_weight_modules = (torch.nn.Linear, )
        blacklist_weight_modules = (torch.nn.LayerNorm, LayerNorm, torch.nn.Embedding)
        for mn, m in self.named_modules():
            for pn, p in m.named_parameters():
                fpn = "%s.%s" % (mn, pn) if mn else pn # 完整参数名
                # 随机注意：因为named_modules和named_parameters是递归的
                # 我们会看到同一个张量p很多很多次。但这样做
                # 允许我们知道任何张量p属于哪个父模块...
                if pn.endswith("bias"):
                    # 所有偏置都不会被衰减
                    no_decay.add(fpn)
                elif pn.endswith("weight") and isinstance(m, whitelist_weight_modules):
                    # 白名单模块的权重将被权重衰减
                    decay.add(fpn)
                elif pn.endswith("weight") and isinstance(m, blacklist_weight_modules):
                    # 黑名单模块的权重将不会被权重衰减
                    no_decay.add(fpn)

        # 微妙之处："transformer.wte.weight"和"lm_head.weight"是绑定的，所以它们
        # 会在上面的操作后分别出现在no_decay和decay集合中。
        # 此外，因为named_parameters()不返回重复项，它
        # 只会返回第一次出现，由"transformer.wte.weight"键控，如下所示。
        # 所以让我们手动从decay集合中移除"lm_head.weight"。这将包括
        # 这个张量到优化中，仅通过transformer.wte.weight，并且不被衰减。
        decay.remove("lm_head.weight")

        # 验证我们考虑了每个参数
        param_dict = {pn: p for pn, p in self.named_parameters()}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert len(inter_params) == 0, "参数 %s 同时出现在decay/no_decay集合中！" % (str(inter_params), )
        assert len(param_dict.keys() - union_params) == 0, "参数 %s 没有被分离到decay/no_decay集合中的任何一个！" \
                                                    % (str(param_dict.keys() - union_params), )

        # 创建pytorch优化器对象
        optim_groups = [
            {"params": [param_dict[pn] for pn in sorted(list(decay))], "weight_decay": weight_decay},
            {"params": [param_dict[pn] for pn in sorted(list(no_decay))], "weight_decay": 0.0},
        ]

        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas)
        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """ 以A100 bfloat16峰值FLOPS为单位估计模型浮点运算利用率(MFU) """
        # 首先估计我们每次迭代所做的浮点运算数量。
        # 参见PaLM论文附录B作为参考: https://arxiv.org/abs/2204.02311
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size
        flops_per_token = 6*N + 12*L*H*Q*T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # 将我们的浮点运算吞吐量表示为A100 bfloat16峰值浮点运算的比率
        flops_achieved = flops_per_iter * (1.0/dt)  # 每秒
        flops_promised = 312e12  # A100 GPU bfloat16峰值浮点运算为312 TFLOPS
        mfu = flops_achieved / flops_promised
        return mfu



# 原版采样
    # @torch.no_grad()
    # def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
    #     """
    #     取条件序列索引idx（形状为(b,t)的LongTensor）并完成
    #     序列max_new_tokens次，每次将预测反馈到模型中。
    #     最可能的是，你会想要确保为此处于model.eval()操作模式。
    #     """
    #     # 根据您的数据格式确定停止token ID
    #     end_token_id = 117  # 对应您的<end> token ID
        
    #     # 如果输入是单个序列，添加批次维度
    #     if idx.dim() == 1:
    #         idx = idx.unsqueeze(0)
        
    #     # 跟踪生成的token
    #     generated_tokens = []
        
    #     for _ in range(max_new_tokens):
    #         # 如果序列上下文变得太长，我们必须在block_size处裁剪它
    #         idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
    #         # 前向传播模型以获得序列中索引的logits
    #         logits, _ = self(idx_cond)
    #         # 在最后一步提取logits并按所需温度缩放
    #         logits = logits[:, -1, :] / temperature
    #         # 可选地裁剪logits只保留前k个选项
    #         if top_k is not None:
    #             v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
    #             logits[logits < v[:, [-1]]] = -float("Inf")
    #         # 应用softmax将logits转换为（归一化的）概率
    #         probs = F.softmax(logits, dim=-1)
    #         # 从分布中采样
    #         idx_next = torch.multinomial(probs, num_samples=1)
    #         # 将采样的索引附加到运行序列并继续
    #         idx = torch.cat((idx, idx_next), dim=1)
            
    #         # 记录生成的token
    #         generated_tokens.append(idx_next.item())
            
    #         # 检查是否生成了结束token
    #         if idx_next.item() == end_token_id:
    #             break

    #     return idx

# 快速采样
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        取条件序列索引idx（形状为(b,t)的LongTensor）并完成
        序列max_new_tokens次，每次将预测反馈到模型中。
        最可能的是，你会想要确保为此处于model.eval()操作模式。
        """
        # 根据您的数据格式确定停止token ID
        end_token_id = 117  # 对应您的<end> token ID
        
        # 如果输入是单个序列，添加批次维度
        if idx.dim() == 1:
            idx = idx.unsqueeze(0)
        
        # 跟踪生成的token（仅用于单序列）
        # 对于批量生成，不追踪逐token的标量ID以避免.item()错误
        # generated_tokens = []
        
        for _ in range(max_new_tokens):
            # 如果序列上下文变得太长，我们必须在block_size处裁剪它
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            # 前向传播模型以获得序列中索引的logits
            logits, _ = self(idx_cond)
            # 在最后一步提取logits并按所需温度缩放
            logits = logits[:, -1, :] / temperature
            # 可选地裁剪logits只保留前k个选项
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
            # 应用softmax将logits转换为（归一化的）概率
            probs = F.softmax(logits, dim=-1)
            # 从分布中采样，形状为 (B, 1)
            idx_next = torch.multinomial(probs, num_samples=1)
            # 将采样的索引附加到运行序列并继续
            idx = torch.cat((idx, idx_next), dim=1)
            
            # 仅当是单序列生成时，才进行结束token检测
            if idx.size(0) == 1:
                next_token_id = idx_next.item()
                # generated_tokens.append(next_token_id)
                if next_token_id == end_token_id:
                    break
        
        return idx
