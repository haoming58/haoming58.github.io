---
layout: note_with_toc
title: 5. 混合专家模型（MoE）
description: 从 Dense MoE 到 Top-K 稀疏 MoE 再到共享专家 MoE，逐步实现并验证
category: LLM
subcategory: MoE
tags: [LLM, MoE, Mixture of Experts, Sparse MoE, Router, PyTorch]
permalink: /notes/mixture-of-experts/
---

# 5. 混合专家模型（MoE）

上一篇 GPT 里，每个 Block 的 FeedForward 对所有 token 都是同一个网络。MoE（Mixture of Experts）把这个 FFN 换成**多个专家 + 一个门控（gate）**：

- **专家**就是一个 MLP（FFN）；
- **gate** 计算每个 token 和每个专家的匹配度，决定这个 token 交给哪些专家处理。

好处是参数量可以做得很大（专家多），但每个 token 只激活其中几个专家，计算量不随专家数增长。这一篇分三步实现：

```
① Basic (Dense) MoE   每个样本过所有专家，按 gate 权重加权求和
        │  只挑 top-k 个专家
        ▼
② Sparse MoE          每个 token 只过 top-k 个专家（Mixtral 的做法）
        │  再加几个所有 token 都过的专家
        ▼
③ Shared Expert MoE   共享专家学通用知识，路由专家学专门知识（DeepSeekMoE 的做法）
```

## 模块一：专家

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1024)


class BasicExpert(nn.Module):
    # 一个专家就是一个小网络。这里为了看清结构只用一层 Linear，真实模型里是一个 FFN
    def __init__(self, feature_in, feature_out):
        super().__init__()
        self.fc = nn.Linear(feature_in, feature_out)

    def forward(self, x):
        return self.fc(x)
```

## 模块二：Basic MoE（Dense MoE）

最朴素的版本：每个专家都算一遍，再用 gate 给出的权重加权求和。

```python
class BasicMOE(nn.Module):
    def __init__(self, feature_in, feature_out, expert_number):
        super().__init__()
        self.experts = nn.ModuleList(
            [BasicExpert(feature_in, feature_out) for _ in range(expert_number)]
        )
        self.gate = nn.Linear(feature_in, expert_number)

    def forward(self, x):
        # x: (batch, feature_in)
        # 1. gate 给每个专家打分，softmax 成权重
        expert_weight = F.softmax(self.gate(x), dim=-1)                    # (batch, expert_number)

        # 2. 每个专家都算一遍，unsqueeze(1) 加出「专家」这一维
        expert_out_list = [expert(x).unsqueeze(1) for expert in self.experts]  # 每个 (batch, 1, feature_out)
        expert_output = torch.cat(expert_out_list, dim=1)                  # (batch, expert_number, feature_out)

        # 3. 加权求和：(batch, 1, E) @ (batch, E, feature_out) -> (batch, 1, feature_out)
        output = expert_weight.unsqueeze(1) @ expert_output

        # 4. 只去掉第 1 维；不写 dim 的 squeeze() 在 batch=1 时会把 batch 维也删掉
        return output.squeeze(1)                                           # (batch, feature_out)


def test_basic_moe():
    x = torch.rand(2, 4)
    basic_moe = BasicMOE(4, 3, 2)
    out = basic_moe(x)
    print(out.shape)
    print(out)


test_basic_moe()
```

    torch.Size([2, 3])
    tensor([[-0.4029, -0.1207,  0.1374],
            [-0.1794, -0.1239,  0.0774]], grad_fn=<SqueezeBackward1>)

`unsqueeze` 增加一个维度，本质上就是套上一层方括号 `[]`。加出专家维以后，「对专家加权求和」就能写成一次批量矩阵乘法。

最后一步为什么要写 `squeeze(1)` 而不是 `squeeze()`：

    batch=1 时：squeeze(1) -> (1, 3)    不带 dim 的 squeeze() -> (3,)

batch 维被误删，后面的代码拿到的形状就不对了。

Dense MoE 的问题是**所有专家都要算**，专家越多越慢，失去了 MoE 的意义。

## 模块三：Sparse MoE

每个 token 只选概率最高的 `top_k` 个专家。分成两部分：路由器（Router）决定每个 token 去哪，SparseMOE 按专家把 token 分组计算再加回去。

### 路由器

```python
class MOERouter(nn.Module):
    def __init__(self, hidden_dim, expert_number, top_k):
        super().__init__()
        self.gate = nn.Linear(hidden_dim, expert_number)
        self.expert_number = expert_number
        self.top_k = top_k

    def forward(self, hidden_states):
        # hidden_states: (b * s, hidden_dim)
        router_logits = self.gate(hidden_states)                            # (b * s, expert_number)
        routing_probs = F.softmax(router_logits, dim=-1, dtype=torch.float)

        # 每个 token 只挑概率最大的 top_k 个专家
        router_weights, selected_experts = torch.topk(routing_probs, self.top_k, dim=-1)  # 都是 (b * s, top_k)

        # 被选中的 top_k 个权重重新归一化，和为 1
        router_weights = router_weights / router_weights.sum(dim=-1, keepdim=True)
        router_weights = router_weights.to(hidden_states.dtype)

        # one-hot 成掩码，再换成「专家优先」的维度顺序，方便按专家遍历
        expert_mask = F.one_hot(selected_experts, num_classes=self.expert_number)  # (b * s, top_k, expert_number)
        expert_mask = expert_mask.permute(2, 1, 0)                                # (expert_number, top_k, b * s)

        return router_logits, router_weights, selected_experts, expert_mask


class MOEConfig:
    def __init__(self, hidden_dim, expert_number, top_k, shared_experts_number=2):
        self.hidden_dim = hidden_dim
        self.expert_number = expert_number
        self.top_k = top_k
        self.shared_experts_number = shared_experts_number
```

### 按专家分组计算

```python
class SparseMOE(nn.Module):
    # 稀疏 MoE：每个 token 只过 top_k 个专家（参考 Mistral / Mixtral 的实现）
    def __init__(self, config):
        super().__init__()
        self.hidden_dim = config.hidden_dim
        self.expert_number = config.expert_number
        self.top_k = config.top_k
        self.experts = nn.ModuleList(
            [BasicExpert(self.hidden_dim, self.hidden_dim) for _ in range(self.expert_number)]
        )
        self.router = MOERouter(self.hidden_dim, self.expert_number, self.top_k)

    def forward(self, x):
        # x: (b, s, hidden_dim)
        batch_size, seq_len, hidden_dim = x.size()

        # 路由按 token 进行，和 batch、序列位置无关，所以先把前两维压平
        hidden_states = x.view(-1, hidden_dim)                              # (b * s, hidden_dim)

        router_logits, router_weights, selected_experts, expert_mask = self.router(hidden_states)

        final_hidden_states = torch.zeros(
            (batch_size * seq_len, hidden_dim), dtype=hidden_states.dtype, device=hidden_states.device
        )

        for expert_idx in range(self.expert_number):
            expert_layer = self.experts[expert_idx]
            # expert_mask[expert_idx]: (top_k, b * s)，为 1 的位置就是选中了这个专家的 token
            # idx:   这个专家是该 token 的第几选择（0 = top1, 1 = top2 ...）
            # top_x: token 在压平后 b * s 个位置里的下标
            idx, top_x = torch.where(expert_mask[expert_idx])
            if top_x.numel() == 0:
                continue  # 这一批没有 token 选它

            current_state = hidden_states[top_x]                            # (selected_token_number, hidden_dim)
            # 专家输出乘上对应的路由权重，(n, 1) 广播到 (n, hidden_dim)
            current_hidden_states = expert_layer(current_state) * router_weights[top_x, idx].unsqueeze(-1)

            # 按 token 下标累加回去
            final_hidden_states.index_add_(0, top_x, current_hidden_states.to(hidden_states.dtype))

        final_hidden_states = final_hidden_states.reshape(batch_size, seq_len, hidden_dim)
        return final_hidden_states, router_logits                           # router_logits: (b * s, expert_number)


def test_token_level_moe():
    x = torch.rand(2, 4, 16)
    config = MOEConfig(16, 2, 2)
    token_level_moe = SparseMOE(config)
    out = token_level_moe(x)
    print(out[0].shape, out[1].shape)


test_token_level_moe()
```

    torch.Size([2, 4, 16]) torch.Size([8, 2])

### 用一个小例子看懂 mask 和 where

`expert_mask` 那几行是 Sparse MoE 最绕的地方。用 3 个 token、4 个专家、top_k=2 跑一次路由器，打印中间结果：

    selected_experts:          router_weights:
    tensor([[1, 3],            tensor([[0.52, 0.48],
            [2, 0],                    [0.50, 0.50],
            [1, 3]])                   [0.67, 0.33]])
    expert_mask.shape: (4, 2, 3)      # (expert_number, top_k, b * s)
    专家 0: idx=[1],    top_x=[1]
    专家 1: idx=[0, 0], top_x=[0, 2]
    专家 2: idx=[0],    top_x=[1]
    专家 3: idx=[1, 1], top_x=[0, 2]

按行读 `selected_experts`：token 0 选了专家 1 和 3，token 1 选了专家 2 和 0，token 2 选了专家 1 和 3。

`permute` 之后换成按专家看：专家 1 收到 `top_x=[0, 2]`，也就是 token 0 和 token 2；`idx=[0, 0]` 表示它对这两个 token 都是第一选择，所以取 `router_weights[0, 0] = 0.52` 和 `router_weights[2, 0] = 0.67` 作为权重。专家 3 也处理 token 0 和 2，但都是第二选择，取 `0.48` 和 `0.33`。

于是 token 0 的最终输出 = 0.52 × 专家1(token0) + 0.48 × 专家3(token0)，`index_add_` 就是把各个专家算出来的这些部分按 `top_x` 加回对应的位置。

### 为什么用 index_add_

把结果加回去也可以写成 `final_hidden_states[top_x] += ...`，但这种写法遇到**重复下标**只会生效一次：

    下标 [0, 0, 2] 各加 1:   t[i] += v -> [1.0, 0.0, 1.0]    index_add_ -> [2.0, 0.0, 1.0]

`t[i] += v` 实际上是「先读 `t[i]`、加上 `v`、再写回」，下标 0 被写了两次，后一次覆盖前一次。`index_add_` 会真正累加。

在这份代码里，一个 token 不会两次选中同一个专家，同一个专家的 `top_x` 里没有重复，所以两种写法结果相同。用 `index_add_` 是更稳妥的习惯，它也是一次原地操作。

### 验证

为了确认向量化写法没写错，用最朴素的方式重算一遍：逐个 token 找 top_k 个专家，权重归一化后加权求和，和 SparseMOE 的输出比较：

    E=2 top_k=2: 与逐 token 朴素实现最大误差 2.38e-07
    E=4 top_k=2: 与逐 token 朴素实现最大误差 1.79e-07
    E=8 top_k=2: 与逐 token 朴素实现最大误差 1.79e-07
    E=8 top_k=1: 与逐 token 朴素实现最大误差 2.38e-07
    E=6 top_k=3: 与逐 token 朴素实现最大误差 1.79e-07

误差都在 float32 的舍入级别，两者一致。

## 模块四：共享专家 MoE

稀疏路由有个问题：每个路由专家都要重复学一些所有 token 都需要的通用知识。DeepSeekMoE 的做法是额外放几个**共享专家**，它们不经过路由、每个 token 都过；路由专家就可以专心学各自擅长的部分。`MOEConfig` 里的 `shared_experts_number` 就是给它准备的。

```python
class ShareExpertMOE(nn.Module):
    # 共享专家 MoE（DeepSeekMoE 的思路）：
    # 少数几个共享专家处理每一个 token，学通用知识；路由专家按 token 稀疏激活，学专门知识
    def __init__(self, config):
        super().__init__()
        self.routed_experts_moe = SparseMOE(config)
        self.shared_experts = nn.ModuleList(
            [BasicExpert(config.hidden_dim, config.hidden_dim) for _ in range(config.shared_experts_number)]
        )

    def forward(self, x):
        # x: (b, s, hidden_dim)
        sparse_moe_out, router_logits = self.routed_experts_moe(x)

        # 共享专家不经过路由，每个 token 都过
        shared_experts_out = [expert(x) for expert in self.shared_experts]  # 每个 (b, s, hidden_dim)
        shared_experts_out = torch.stack(shared_experts_out, dim=0).sum(dim=0)

        return sparse_moe_out + shared_experts_out, router_logits


def test_share_expert_moe():
    x = torch.rand(2, 4, 16)
    config = MOEConfig(16, 2, 2)
    share_expert_moe = ShareExpertMOE(config)
    out = share_expert_moe(x)
    print(out[0].shape, out[1].shape)


test_share_expert_moe()
```

    torch.Size([2, 4, 16]) torch.Size([8, 2])

## 小结

| | Basic MoE | Sparse MoE | Shared Expert MoE |
|---|---|---|---|
| 每个 token 过几个专家 | 全部 | top_k 个 | top_k 个路由专家 + 全部共享专家 |
| 权重 | 所有专家的 softmax | top_k 个重新归一化 | 路由部分同 Sparse；共享专家直接相加 |
| 计算量随专家数 | 线性增长 | 基本不变 | 基本不变 |
| 代表 | 早期 MoE | Mixtral | DeepSeekMoE |

`SparseMOE` 返回的 `router_logits` 这里没有用上。实际训练时它用来计算**负载均衡损失**：如果不加约束，gate 往往会把大部分 token 都发给少数几个专家，其他专家得不到训练。负载均衡损失鼓励 token 在专家之间分得更均匀。
