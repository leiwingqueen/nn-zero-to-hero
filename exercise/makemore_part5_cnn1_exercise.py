"""
makemore part5：用分层网络预测下一个字符 —— 练习版
==================================================

对应课程：lectures/makemore/makemore_part5_cnn1.ipynb

以前的 MLP 一次看完整个上下文。这次先让相邻两个字符交换信息，再让相邻两组
交换信息。经过三层，最后一个隐藏向量能看到几个字符？每一层有几套权重？

从仓库根目录运行 python3 exercise/makemore_part5_cnn1_exercise.py。
按顺序补全 TODO，每做完一题就重新运行。前三题用小张量自检，无需先训练。
默认训练 2000 步以便观察采样效果。改为 200000 步可对照课程的训练记录。
"""

import random

import torch
from torch import nn
import torch.nn.functional as F

from makemore_part4_backprop_exercise import build_dataset, build_vocab, load_words

BLOCK_SIZE = 8
N_EMBD = 24
N_HIDDEN = 128
MAX_STEPS = 2000


# 1. 把时间轴上连续的 n 个向量拼到通道轴上
class FlattenConsecutive(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, x):
        B, T, C = x.shape
        assert T % self.n == 0, "每组必须有完整的 n 个位置"
        # 保持字符顺序，输出 (B, T//n, C*n)。
        # 只剩一个时间位置时返回二维张量。注意 B=1 时也要保留 batch 轴。
        self.out = x.view(B, T // self.n, C * self.n)
        if self.out.shape[1] == 1:
            self.out = self.out.squeeze(1)
        return self.out


# 2. BatchNorm：同一通道在不同时间位置共享统计量
class BatchNorm1d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))
        self.register_buffer("running_mean", torch.zeros(channels))
        self.register_buffer("running_var", torch.ones(channels))

    def forward(self, x):
        if self.training:
            # 2：对 (B,C) 和 (B,T,C) 分别选哪些轴？求出形状为 (C,) 的
            # mean、var。与 notebook 一致，使用 torch.var 默认的样本方差。
            if x.ndim == 2:
                dim = 0
            elif x.ndim == 3:
                dim = (0, 1)
            mean = x.mean(dim)
            var = x.var(dim)
            # raise NotImplementedError("2：按通道计算均值和方差")
            with torch.no_grad():
                self.running_mean.lerp_(mean, 0.1)
                self.running_var.lerp_(var, 0.1)
        else:
            mean, var = self.running_mean, self.running_var
        return self.gamma * (x - mean) / (var + 1e-5).sqrt() + self.beta


# 3. 搭建分层网络
def build_model(vocab_size):
    layers = [nn.Embedding(vocab_size, N_EMBD)]
    # 3：添加三组 FlattenConsecutive → Linear → BatchNorm1d → Tanh。
    # 这里bias是false是以为我们有batchNorm帮我们做平移的操作，
    layers.extend(
        [FlattenConsecutive(2), nn.Linear(N_EMBD * 2, N_HIDDEN, bias=False), BatchNorm1d(N_HIDDEN), nn.Tanh()])
    layers.extend([FlattenConsecutive(2), nn.Linear(N_HIDDEN * 2, N_HIDDEN, bias=False), BatchNorm1d(N_HIDDEN),
                   nn.Tanh()])
    layers.extend([FlattenConsecutive(2), nn.Linear(N_HIDDEN * 2, N_HIDDEN, bias=False), BatchNorm1d(N_HIDDEN),
                   nn.Tanh()])

    # 时间位置数依次为 8 → 4 → 2 → 1，每组输出 N_HIDDEN 个通道。
    # 计算各 Linear 的输入宽度，并关闭 bias（BN 已有 beta）。
    layers.append(nn.Linear(N_HIDDEN, vocab_size))
    model = nn.Sequential(*layers)
    with torch.no_grad():
        for layer in model:
            if isinstance(layer, nn.Linear):
                layer.weight.normal_(std=layer.in_features ** -0.5)
                if layer.bias is not None:
                    layer.bias.zero_()
        model[-1].weight.mul_(0.1)
    return model


def check_layers():
    x = torch.arange(16).reshape(1, 8, 2)
    group = FlattenConsecutive(2)
    pairs = group(x)
    assert pairs.shape == (1, 4, 4)
    assert pairs.tolist()[0][1] == [4, 5, 6, 7], "第二组应包含原来的位置 2、3"
    torch.testing.assert_close(group(group(pairs)), x.reshape(1, 16))
    print("[1/4] 字符顺序与分组形状 OK")

    for shape in [(4, 3), (4, 2, 3)]:
        x = torch.arange(1, 1 + torch.Size(shape).numel()).float().reshape(shape)
        bn = BatchNorm1d(3)
        flat = x.reshape(-1, 3)
        mean, var = flat.mean(0), flat.var(0)
        torch.testing.assert_close(bn(x), (x - mean) / (var + 1e-5).sqrt())
        bn.eval()
        torch.testing.assert_close(bn(x[:1]), (x[:1] - 0.1 * mean) / (0.9 + 0.1 * var + 1e-5).sqrt())
    print("[2/4] 二维、三维输入与推理统计量 OK")


def check_model(model, vocab_size):
    x = torch.zeros((5, BLOCK_SIZE), dtype=torch.long)
    model.eval()
    with torch.no_grad():
        shapes = []
        for layer in model:
            x = layer(x)
            if isinstance(layer, nn.Tanh):
                shapes.append(tuple(x.shape))
    assert shapes == [(5, 4, N_HIDDEN), (5, 2, N_HIDDEN), (5, N_HIDDEN)]
    assert x.shape == (5, vocab_size)
    print("[3/4] 分层网络 OK，参数量 =", sum(p.numel() for p in model.parameters()))


# 4. 训练、评估与采样
def train(model, X, Y, steps):
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    for i in range(steps):
        if i == 3 * steps // 4:
            optimizer.param_groups[0]["lr"] = 0.01
        ix = torch.randint(len(X), (32,))
        optimizer.zero_grad()
        loss = F.cross_entropy(model(X[ix]), Y[ix])
        loss.backward()
        optimizer.step()
        if i % max(1, steps // 10) == 0:
            print(f"step {i:6d}  loss {loss.item():.4f}")


@torch.no_grad()
def sample(model, itos):
    context = [0] * BLOCK_SIZE
    name = []
    while True:
        logits = model(torch.tensor([context]))
        # 4：把 logits 转成概率并抽取一个字符索引 ix（Python 整数）。
        probs = F.softmax(logits, dim=1)
        ix = torch.multinomial(probs, num_samples=1, replacement=True).item()
        context = context[1:]
        context.append(ix)
        if ix == 0:
            break
        name.append(itos[ix])
        # 遇到结束符返回名字，否则追加字符并将上下文窗口向前移动一格。
    return ''.join(name)


@torch.no_grad()
def split_loss(model, X, Y):
    total = 0.0
    for xb, yb in zip(X.split(512), Y.split(512)):
        total += F.cross_entropy(model(xb), yb, reduction="sum").item()
    return total / len(Y)


def main():
    torch.manual_seed(42)
    check_layers()
    words = load_words()
    stoi, itos = build_vocab(words)
    model = build_model(len(stoi))
    check_model(model, len(stoi))
    # 先试一次生成流程，填空遗漏时无需等待训练。
    sample(model, itos)

    random.Random(42).shuffle(words)
    n1, n2 = int(0.8 * len(words)), int(0.9 * len(words))
    Xtr, Ytr = build_dataset(words[:n1], stoi, BLOCK_SIZE)
    Xdev, Ydev = build_dataset(words[n1:n2], stoi, BLOCK_SIZE)
    train(model, Xtr, Ytr, MAX_STEPS)
    model.eval()
    print(f"train loss {split_loss(model, Xtr, Ytr):.4f}  dev loss {split_loss(model, Xdev, Ydev):.4f}")
    print("[4/4] 采样结果", [sample(model, itos) for _ in range(20)])


# 选做 A：用 FlattenConsecutive(8) 一次拼接全部字符，比较参数量与 dev loss。
# 尝试 notebook 的对照配置：平坦模型取 embedding=10、hidden=300，再与
# embedding=10、hidden=68 的分层模型比较（两者都约 22K 参数）。
# 选做 B：在 eval 模式逐条计算 Xtr[7:15] 的 logits，再用一次批量前向核对。
# 相邻窗口有哪些重复的字符对？若要在整段序列上滑动同一层权重，卷积能复用哪些计算？

if __name__ == "__main__":
    main()
