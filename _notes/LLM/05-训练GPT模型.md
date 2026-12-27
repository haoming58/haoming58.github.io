---
layout: note_with_toc
title: 4. 训练一个 GPT：数据集与训练循环
description: 精简版 GPT 实现，配合 tiktoken 数据集、训练/验证循环、学习率调度、checkpoint 与文本生成
category: LLM
subcategory: GPT Implementation
tags: [LLM, GPT, Pretraining, tiktoken, DataLoader, PyTorch, TextGeneration]
permalink: /notes/gpt-training/
---

# 4. 训练一个 GPT：数据集与训练循环

上一篇搭出了 GPT-2 的完整结构，但模型还没训练过。这一篇用一份更精简的实现，把剩下的环节补齐：

```
jsonl 语料 ──tiktoken 编码──▶ 拼成长序列 ──按 block_size+1 切块──▶ (x, y) 错位一格
                                                                   │
                         ┌─────────────────────────────────────────┘
                         ▼
          DataLoader [B, T] ──▶ GPT ──▶ logits [B, T, vocab] ──▶ cross_entropy(logits, y)
                                                                   │
                                     AdamW 更新 + StepLR 衰减 ◀────┘
                                                                   │
                                     每个 epoch 存 checkpoint ──▶ 加载后 generate 续写
```

## 模块一：配置

```python
import json
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

torch.manual_seed(1024)


@dataclass
class GPTConfig:
    block_size: int = 512    # 上下文长度：一次最多看多少个 token
    batch_size: int = 4
    n_layer: int = 2         # Transformer Block 层数
    n_head: int = 12         # 注意力头数
    n_embed: int = 768       # 隐藏层维度
    dropout: float = 0.1
    vocab_size: int = 50257  # GPT-2 词表大小

    @property
    def hidden_dim(self) -> int:
        return self.n_embed

    @property
    def head_size(self) -> int:
        return self.n_embed // self.n_head
```

`hidden_dim` 和 `head_size` 是由别的字段算出来的，要写成 `@property`，不能写成 dataclass 字段。如果写成 `head_size: int = n_embed // n_head`，这个默认值在类定义的那一刻就算死了：

    字段写法   n_embed=128, n_head=4 -> head_size = 64
    property  n_embed=128, n_head=4 -> head_size = 32

字段写法下改了 `n_embed`，`head_size` 还停在 768 // 12 = 64，多头拼接后的维度就对不上了。

## 模块二：模型

结构和上一篇一样：词嵌入 + 位置嵌入 → 若干个 Block → LayerNorm → 输出头。区别是注意力这里先写单头，再用 `ModuleList` 拼成多头，更直观。

```python
class SingleHeadAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.key = nn.Linear(config.hidden_dim, config.head_size, bias=False)
        self.query = nn.Linear(config.hidden_dim, config.head_size, bias=False)
        self.value = nn.Linear(config.hidden_dim, config.head_size, bias=False)
        # 下三角因果掩码。用 register_buffer 注册：跟着模型保存/加载、跟着 .to(device) 移动，
        # 但它不是参数，不参与梯度更新
        self.register_buffer("tril", torch.tril(torch.ones(config.block_size, config.block_size)))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        B, T, C = x.size()
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)
        v = self.value(x)  # (B, T, head_size)

        # 注意力分数 (B, T, hs) @ (B, hs, T) -> (B, T, T)，第 i 行是第 i 个词对每个词的关注度
        # 缩放用的是 head_size，不是 hidden_dim
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
        # 遮住未来：第 i 个词只能看第 0..i 个词
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        return wei @ v  # (B, T, T) @ (B, T, hs) -> (B, T, hs)


class MultiHeadAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.heads = nn.ModuleList([SingleHeadAttention(config) for _ in range(config.n_head)])
        self.proj = nn.Linear(config.n_head * config.head_size, config.hidden_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        # 每个头输出 (B, T, hs)，在最后一维拼起来 -> (B, T, n_head * hs) = (B, T, C)
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        # 每个 token 独立地先升维到 4 倍再降回来
        self.net = nn.Sequential(
            nn.Linear(config.hidden_dim, 4 * config.hidden_dim),
            nn.GELU(),
            nn.Linear(4 * config.hidden_dim, config.hidden_dim),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.att = MultiHeadAttention(config)
        self.ffwd = FeedForward(config)
        self.ln1 = nn.LayerNorm(config.hidden_dim)
        self.ln2 = nn.LayerNorm(config.hidden_dim)

    def forward(self, x):
        # Pre-LN：先归一化再进子层，子层输出加回残差
        x = x + self.att(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.pos_embedding = nn.Embedding(config.block_size, config.hidden_dim)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.hidden_dim)
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)

        # 权重共享：「词 -> 向量」和「向量 -> 词」用同一个 (vocab_size, hidden_dim) 矩阵
        self.token_embedding.weight = self.lm_head.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        token_emb = self.token_embedding(idx)                                   # (B, T, C)
        pos_emb = self.pos_embedding(torch.arange(T, device=idx.device))        # (T, C)
        x = token_emb + pos_emb                                                 # 广播 -> (B, T, C)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)                                                # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            # 超过上下文长度就只保留最后 block_size 个 token
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            probs = F.softmax(logits[:, -1, :], dim=-1)   # 只要最后一个位置的预测
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
```

注意力里三个矩阵的变化，用 3 个词的例子来看：

```
q @ k^T（缩放后）            masked_fill 遮住未来            softmax + dropout
[ 2.1,  1.5,  0.8 ]          [ 2.1, -inf, -inf ]            [ 1.00, 0.00, 0.00 ]
[ 1.2,  3.0,  2.2 ]   ──▶    [ 1.2,  3.0, -inf ]     ──▶    [ 0.00, 0.95, 0.00 ]  ← dropout 随机清零
[ 0.5,  1.1,  4.0 ]          [ 0.5,  1.1,  4.0 ]            [ 0.02, 0.05, 0.93 ]
第 i 行：第 i 个词对每个词的关联度   第 i 个词只能看第 0..i 个词       每行是一组加权系数
```

嵌入层的维度变化（B=2, T=4, C=64 的例子）：

```
idx (词 ID)                 [B, T]    -> [2, 4]
 ├─> token_embedding(idx)   [B, T, C] -> [2, 4, 64] ──┐
 │                                                    ├─> x = token_emb + pos_emb  [2, 4, 64]
 └─> pos_embedding(0..T-1)  [T, C]    ->    [4, 64] ──┘   (位置嵌入广播到每个 batch)
```

几个细节：

- `generate` 里用 `torch.multinomial` 按概率**采样**下一个 token，不是取概率最大的那个，所以每次续写的结果不一样。
- 权重共享后，`model.parameters()` 只会把这个 (50257, 768) 矩阵算一次。

## 模块三：数据集

语料是 jsonl 格式，每行一个 `{"text": "..."}`。处理分三步：

1. 每条文本编码后接一个结束符 `<|endoftext|>`，全部拼成一条长序列；
2. 每 `block_size` 个 token 切一块，但每块取 `block_size + 1` 个；
3. `x` 是这块的前 `block_size` 个，`y` 是往后错一位的 `block_size` 个：模型在每个位置都练习「预测下一个 token」。

```
block_size = 4, 结束符 = 99
第一行 "我爱"   -> [1, 2]         full_encoded = [1, 2, 99, 10, 4, 5, 99]
第二行 "吃苹果" -> [10, 4, 5]     第一块 chunk = [1, 2, 99, 10, 4]
                                  x = [1, 2, 99, 10]
                                  y = [2, 99, 10, 4]
```

```python
class MyDataset(Dataset):
    def __init__(self, path, block_size=512, max_lines=1000):
        import tiktoken

        self.enc = tiktoken.get_encoding("gpt2")
        self.block_size = block_size
        # GPT-2 的结束符是 <|endoftext|>，id 50256
        self.eos_token = self.enc.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]

        raw_data = []
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= max_lines:
                    break
                try:
                    raw_data.append(json.loads(line)["text"])
                except (json.JSONDecodeError, KeyError):
                    continue

        # 每条文本编码后接一个结束符，全部拼成一条长序列
        full_encoded = []
        for text in raw_data:
            full_encoded.extend(self.enc.encode(text) + [self.eos_token])

        # 每块取 block_size + 1 个 token：x 是前 block_size 个，y 是往后错一位的 block_size 个
        self.encoded_data = []
        for i in range(0, len(full_encoded), self.block_size):
            chunk = full_encoded[i:i + self.block_size + 1]
            if len(chunk) < self.block_size + 1:
                chunk = chunk + [self.eos_token] * (self.block_size + 1 - len(chunk))
            self.encoded_data.append(chunk)

    def __len__(self):
        return len(self.encoded_data)

    def __getitem__(self, idx):
        chunk = self.encoded_data[idx]
        # 必须返回张量：返回 list 的话，DataLoader 会把它拼成 T 个 (B,) 张量的列表
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y

    def encode(self, text):
        return self.enc.encode(text)

    def decode(self, ids):
        return self.enc.decode(ids)
```

这里有两个很容易写错、而且不会立刻报错的地方，都实际验证过：

**结束符的写法**。GPT-2 的特殊 token 是 `<|endoftext|>`，带竖线。如果写成 `<endotext>`，tiktoken 会把它当普通文本切开，`[0]` 取到的是 `<` 这个字符：

    错误写法 encode('<endotext>')      = [27, 437, 1258, 742, 29] -> [0] = 27 ('<')
    正确写法 encode('<|endoftext|>')   = [50256]   （也可以直接用 enc.eot_token）

**`__getitem__` 要返回张量**。如果返回 Python list，DataLoader 默认的拼接方式会「转置」：

    样本 x = [1,2,3,4] 和 [6,7,8,9]，batch_size=2
    返回 list   -> x 是长度为 4 的 list，x[0] = tensor([1, 6])
    返回 tensor -> x 是 tensor，形状 (2, 4)

## 模块四：训练与验证

```python
def train_epoch(model, optimizer, train_loader, device, epoch):
    model.train()
    total_loss = 0.0
    for batch_idx, (x, y) in enumerate(train_loader):
        x, y = x.to(device), y.to(device)
        _, loss = model(x, targets=y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        if batch_idx % 100 == 0:
            print(f"Epoch: {epoch}, Batch: {batch_idx}, Loss: {loss.item():.4f}")
    return total_loss / len(train_loader)


@torch.no_grad()
def eval_epoch(model, val_loader, device):
    model.eval()
    val_loss = 0.0
    for x, y in val_loader:
        x, y = x.to(device), y.to(device)
        _, loss = model(x, targets=y)
        val_loss += loss.item()
    return val_loss / len(val_loader)
```

- `model.train()` / `model.eval()` 控制 Dropout 开关：训练时随机清零，验证时关掉。
- 验证不需要梯度，用 `@torch.no_grad()` 省显存、加速。

## 模块五：跑起来

```python
config = GPTConfig()
model = GPT(config)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

dataset = MyDataset("/root/fs/mobvoi_seq_monkey_general_open_corpus.jsonl", block_size=config.block_size)
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [0.9, 0.1])
train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
# StepLR：每 step_size 次 scheduler.step()，学习率乘以 gamma
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

import os
os.makedirs("checkpoints", exist_ok=True)

num_epochs = 2
for epoch in range(num_epochs):
    train_loss = train_epoch(model, optimizer, train_loader, device, epoch)
    val_loss = eval_epoch(model, val_loader, device)
    scheduler.step()  # 按 epoch 衰减学习率
    print(f"==> Epoch {epoch} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "val_loss": val_loss,
    }, f"checkpoints/model_epoch_{epoch}.pt")

# 加载最后一个 checkpoint，续写一段文本
ckpt = torch.load(f"checkpoints/model_epoch_{num_epochs - 1}.pt", map_location=device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
prompt = torch.tensor([dataset.encode("今天")], dtype=torch.long, device=device)
print("续写:", dataset.decode(model.generate(prompt, max_new_tokens=30)[0].tolist()))
```

默认配置（2 层、768 维）的参数量：

    Total parameters: 53,163,264

其中词嵌入矩阵 50257 × 768 ≈ 3860 万，占了七成多。层数少的小模型里，大部分参数都在词表上。

`scheduler.step()` 要放在 epoch 循环里，每个 epoch 调一次。如果放进 `train_epoch` 的 batch 循环里，`step_size=5` 就变成了每 5 个 batch 减半一次，几百个 batch 之后学习率基本归零。

### 本地 CPU 小配置的运行结果

没有 GPU 时可以先用小配置把流程跑通。下面这组输出是在 CPU 上用 `GPTConfig(block_size=64, batch_size=8, n_layer=2, n_head=4, n_embed=128)`、学习率 `1e-3`、训练 8 个 epoch，在一份 400 行的小语料上跑出来的（每行是「周末妈妈去公园散步，非常开心。」这种句子）：

    Total parameters: 6,837,120
    样本数: 204, 一个 batch: x (8, 64), y (8, 64)
    Epoch: 0, Batch: 0, Loss: 10.8300
    ==> Epoch 0 | Train Loss: 8.3046 | Val Loss: 5.5867
    Epoch: 1, Batch: 0, Loss: 5.6879
    ==> Epoch 1 | Train Loss: 3.9498 | Val Loss: 2.6494
    Epoch: 2, Batch: 0, Loss: 2.6986
    ==> Epoch 2 | Train Loss: 2.0488 | Val Loss: 1.4357
    Epoch: 3, Batch: 0, Loss: 1.4290
    ==> Epoch 3 | Train Loss: 1.1657 | Val Loss: 0.8998
    Epoch: 4, Batch: 0, Loss: 0.9566
    ==> Epoch 4 | Train Loss: 0.7780 | Val Loss: 0.6047
    Epoch: 5, Batch: 0, Loss: 0.5922
    ==> Epoch 5 | Train Loss: 0.5477 | Val Loss: 0.4372
    Epoch: 6, Batch: 0, Loss: 0.4515
    ==> Epoch 6 | Train Loss: 0.4285 | Val Loss: 0.3589
    Epoch: 7, Batch: 0, Loss: 0.3840
    ==> Epoch 7 | Train Loss: 0.3595 | Val Loss: 0.3181
    续写: 今天小明天�看书，非常开心。<|endoftext|>今天小�

几个可以从输出里读出来的东西：

- **初始 loss ≈ 10.83**：随机初始化时模型对 50257 个词几乎均匀猜测，交叉熵约为 $\ln 50257 \approx 10.82$，正好对上。
- **验证 loss 比训练 loss 低**：训练时开着 Dropout，验证时关掉；而且这份语料句式高度重复，验证集和训练集很像。
- **续写学会了句式**：「今天……看书，非常开心。」然后生成结束符，开始下一句。
- **`�` 是半个汉字**：GPT-2 的 BPE 是字节级的，一个汉字常被拆成 2～3 个 token。模型只生成了其中一部分字节时，解码出来就是 `�`。用 GPT-2 词表训练中文，这种情况会比较常见。

## 小结

| 环节 | 要点 |
|---|---|
| 配置 | 派生字段用 `@property`，不要写成 dataclass 字段 |
| 注意力 | 缩放用 `head_size`；因果掩码用 `register_buffer` 注册 |
| 数据集 | 结束符用 GPT-2 的 50256（`enc.eot_token`）；每块取 `block_size + 1`，x/y 错一位；`__getitem__` 返回张量 |
| 训练 | `train()` / `eval()` 切换 Dropout；验证用 `no_grad`；`scheduler.step()` 每个 epoch 调一次 |
| 保存 | checkpoint 里同时存模型、优化器、调度器的 `state_dict`，才能接着训练 |
