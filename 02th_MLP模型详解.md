# PyTorch 多层感知机（MLP）模型详解

## 一、MLP 概述

多层感知机（Multi-Layer Perceptron，MLP）是一种前馈人工神经网络模型，由输入层、一个或多个隐藏层和输出层组成。与逻辑回归不同，MLP 通过引入隐藏层和非线性激活函数，能够学习更复杂的非线性关系。

**核心思想**：通过多层线性变换和非线性激活函数的叠加，构建一个能够逼近任意连续函数的万能函数近似器。

**MLP 与逻辑回归的区别**：

| 特性 | 逻辑回归 | MLP |
|------|----------|-----|
| 网络结构 | 单层（输入层+输出层） | 多层（输入层+隐藏层+输出层） |
| 非线性能力 | 仅通过 sigmoid 引入 | 通过激活函数在隐藏层引入 |
| 特征学习 | 直接使用原始特征 | 隐藏层自动学习特征表示 |
| 参数量 | 较少（仅 w 和 b） | 较多（每层都有 w 和 b） |

---

## 二、代码结构解析

### 2.1 数据准备

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

n_item = 1000      # 样本数量
n_features = 2     # 特征维度

torch.manual_seed(42)  # 设置随机种子，确保结果可重复
```

**数据生成**：
```python
data_x = torch.randn(size=(n_item, n_features)).float()
# 决策边界：y = 0.5x1 - 1.5x2 + 0.02 > 0
data_y = torch.where(
    torch.subtract(data_x[:, 0] * 0.5, data_x[:, 1] * 1.5) + 0.02 > 0, 
    0, 1
).long()
```

**数据预处理**——One-Hot 编码：
```python
data_y = F.one_hot(data_y)
```

**为什么使用 One-Hot 编码？**

One-Hot 编码将类别标签转换为向量形式：
- 类别 0 → `[1, 0]`
- 类别 1 → `[0, 1]`

这样输出的维度与网络的输出维度一致，便于计算交叉熵损失。

### 2.2 模型定义

```python
class BinaryClassificationModel(nn.Module):
    def __init__(self, in_features=2, out_features=2):
        super().__init__()
        self.layer_1 = nn.Linear(in_features=in_features, out_features=128, bias=True)
        self.layer_2 = nn.Linear(in_features=128, out_features=256, bias=True)
        self.layer_3 = nn.Linear(in_features=256, out_features=512, bias=True)
        self.layer_4 = nn.Linear(in_features=512, out_features=1024, bias=True)
        self.layer_5 = nn.Linear(in_features=1024, out_features=2048, bias=True)
        self.layer_out = nn.Linear(in_features=2048, out_features=out_features, bias=True) 
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        x = self.layer_1(x)
        x = self.layer_2(x)
        x = self.layer_3(x)
        x = self.layer_4(x)
        x = self.layer_5(x)
        x = self.layer_out(x)
        x = self.sigmoid(x)
        return x
```

**网络结构详解**：

```
输入层 (2) → 隐藏层1 (128) → 隐藏层2 (256) → 隐藏层3 (512) → 隐藏层4 (1024) → 隐藏层5 (2048) → 输出层 (2) → Sigmoid
```

**参数数量计算**：

| 层 | 输入维度 | 输出维度 | 权重参数 | 偏置参数 | 总参数 |
|----|---------|---------|---------|---------|-------|
| layer_1 | 2 | 128 | 2 × 128 = 256 | 128 | 384 |
| layer_2 | 128 | 256 | 128 × 256 = 32768 | 256 | 33024 |
| layer_3 | 256 | 512 | 256 × 512 = 131072 | 512 | 131584 |
| layer_4 | 512 | 1024 | 512 × 1024 = 524288 | 1024 | 525312 |
| layer_5 | 1024 | 2048 | 1024 × 2048 = 2097152 | 2048 | 2099200 |
| layer_out | 2048 | 2 | 2048 × 2 = 4096 | 2 | 4098 |
| **总计** | - | - | - | - | **约 279 万** |

**关键组件说明**：

1. **nn.Linear**：线性变换层，执行 $y = xW^T + b$
2. **nn.Sigmoid**：将输出映射到 $(0, 1)$ 区间，表示概率
3. **nn.Module**：PyTorch 所有网络模块的基类，提供参数管理和前向传播框架

### 2.3 设备配置（GPU 加速）

```python
# 判断是否可以使用GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)  # 输出: cuda 或 cpu
```

**设备配置说明**：
- `torch.cuda.is_available()`：检查系统是否有可用的 NVIDIA GPU
- 如果 GPU 可用，使用 `cuda` 设备；否则使用 `cpu`
- 通过 `.to(device)` 方法将模型和数据移动到指定设备

**模型初始化（移动到 GPU）**：
```python
model = BinaryClassificationModel(n_features, n_features).to(device)
```

### 2.4 训练函数

```python
def train(model, init_lr=0.01, epochs=100):
    # 初始化优化器
    optimizer = torch.optim.SGD(model.parameters(), lr=init_lr)
    # 初始化损失函数
    criterion = nn.BCELoss()

    for epoch in range(epochs):
        for step in range(n_item):
            x = data_x[step].to(device)   # 将数据移动到 GPU
            y = data_y[step].to(device)   # 将标签移动到 GPU

            optimizer.zero_grad()  # 梯度清零

            y_hat = model.forward(x.unsqueeze(0))
            loss = criterion(y_hat, y.unsqueeze(0).float())
            loss.backward()         # 反向传播
            optimizer.step()        # 参数更新

        if epoch % 20 == 0:
            print(f"Epoch: {epoch+1}/{epochs}, Loss: {loss.item():.6f}")
```

**与逻辑回归实现的关键区别**：

| 步骤 | 逻辑回归（手动实现） | MLP（PyTorch 高级 API） |
|------|---------------------|------------------------|
| 梯度清零 | 手动 `self.w.grad.zero_()` | `optimizer.zero_grad()` |
| 参数更新 | 手动 `self.w -= lr * grad` | `optimizer.step()` |
| 损失函数 | 手动实现交叉熵 | `nn.BCELoss()` |
| 参数管理 | 手动定义 w, b | `model.parameters()` 自动收集 |

### 2.5 优化器与损失函数

**SGD 优化器**：
```python
optimizer = torch.optim.SGD(model.parameters(), lr=init_lr)
```

- `model.parameters()`：自动收集模型中所有需要优化的参数
- `lr=0.01`：学习率，控制每次参数更新的步长

**BCELoss（二元交叉熵损失）**：
```python
criterion = nn.BCELoss()
```

$$L = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \cdot \log(\hat{y}_i) + (1-y_i) \cdot \log(1-\hat{y}_i) \right]$$

**注意**：`nn.BCELoss` 要求输入是经过 sigmoid 激活的概率值（本例中已在 forward 中应用）。

### 2.6 模型推理与评估

```python
# 模型推理（测试数据移动到 GPU）
data_y_test_pred = model(data_x_test.unsqueeze(0).to(device))

# 计算准确率（将预测结果移回 CPU）
acc = (data_y_test_pred.cpu().squeeze(0).long() == data_y_test).sum() / 2 / data_y_test.shape[0]
print(acc)
```

**准确率计算说明**：
- `to(device)`：将测试数据移动到 GPU 进行推理
- `cpu()`：将预测结果从 GPU 移回 CPU，以便与 CPU 上的标签进行比较
- `squeeze(0)`：移除 batch 维度
- `long()`：将概率转换为整数类别
- 除以 2：因为每个样本有两个类别输出（one-hot 编码）
- 最终得到正确预测样本占总样本的比例

---

## 三、完整训练流程图

```
┌─────────────────────────────────────────────────────────────────┐
│                     训练循环 (epochs × n_item)                  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  1. 梯度清零                                                   │
│     optimizer.zero_grad()                                       │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  2. 前向传播                                                   │
│     x → layer_1 → layer_2 → layer_3 → layer_4 → layer_5       │
│         → layer_out → sigmoid → ŷ                              │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  3. 计算损失                                                   │
│     loss = BCELoss(ŷ, y)                                       │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  4. 反向传播                                                   │
│     loss.backward() 自动计算所有层梯度                         │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  5. 参数更新                                                   │
│     optimizer.step() 自动更新所有参数                          │
└─────────────────────────────────────────────────────────────────┘
```

---

## 四、运行结果分析

训练过程输出：
```
Epoch: 1/100, Loss: 0.022063
Epoch: 21/100, Loss: 0.000888
Epoch: 41/100, Loss: 0.000490
Epoch: 61/100, Loss: 0.000250
Epoch: 81/100, Loss: 0.000120
```

**结果解读**：
- 初始损失约 0.022，远低于逻辑回归的 0.34，说明 MLP 初始拟合能力更强
- 训练后期损失降至 0.0001 级别，收敛效果优秀
- 测试准确率达到 **92.85%**

**注意**：本例中 MLP 使用了大量参数（约 279 万），对于简单的二维二分类问题存在过拟合风险。实际应用中应根据任务复杂度选择合适的网络规模。

---

## 五、关键要点总结

| 概念 | 说明 |
|------|------|
| **隐藏层** | 介于输入层和输出层之间的层，用于学习特征表示 |
| **nn.Linear** | 全连接层，执行线性变换 $y = xW^T + b$ |
| **nn.Module** | PyTorch 网络基类，提供参数管理和子模块嵌套功能 |
| **nn.BCELoss** | 二元交叉熵损失，适用于二分类问题 |
| **torch.optim.SGD** | 随机梯度下降优化器，自动管理参数更新 |
| **One-Hot 编码** | 将类别标签转换为向量形式，便于多分类计算 |
| **model.parameters()** | 自动收集模型中所有可训练参数 |
| **torch.device** | 指定计算设备（cuda 或 cpu） |
| **.to(device)** | 将张量或模型移动到指定设备 |

---

## 六、与逻辑回归的对比

| 对比项 | 01th 逻辑回归 | 02th MLP |
|--------|-------------|----------|
| **网络深度** | 单层 | 6 层（5 隐藏层 + 1 输出层） |
| **参数量** | 3 个（w1, w2, b） | 约 279 万个 |
| **实现方式** | 手动实现前向/反向传播 | 使用 PyTorch 高级 API |
| **优化器** | 手动梯度下降 | `torch.optim.SGD` |
| **损失函数** | 手动实现 | `nn.BCELoss` |
| **特征处理** | 直接使用原始特征 | 隐藏层自动学习特征表示 |
| **适用场景** | 线性可分问题 | 复杂的非线性问题 |

---

## 七、扩展思考

### 7.1 GPU 加速原理与实践

**GPU 加速的核心优势**：
- **并行计算能力**：GPU 拥有数千个核心，可以同时处理大量数据
- **矩阵运算优化**：深度学习中的矩阵乘法、卷积等操作在 GPU 上效率极高
- **显存带宽**：GPU 显存带宽远高于 CPU，适合处理大规模数据

**PyTorch 中的设备管理**：

```python
# 检查 GPU 可用性
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"可用 GPU 数量: {torch.cuda.device_count()}")
    print(f"当前 GPU: {torch.cuda.get_device_name(0)}")
else:
    device = torch.device("cpu")
    print("未检测到 GPU，使用 CPU")
```

**数据迁移注意事项**：
- 模型和数据必须在**同一设备**上才能进行计算
- 使用 `.to(device)` 方法迁移数据和模型
- 推理完成后，使用 `.cpu()` 将结果移回 CPU 进行后续处理

**GPU vs CPU 性能对比**：
| 指标 | CPU | GPU |
|------|-----|-----|
| 核心数量 | 几十 | 数千 |
| 浮点运算能力 | 几 TFLOPS | 数百 TFLOPS |
| 内存带宽 | 几十 GB/s | 数百 GB/s |
| 适用场景 | 通用计算 | 大规模并行计算 |

### 7.2 为什么隐藏层没有激活函数？

在本代码中，隐藏层之间没有使用 ReLU 等非线性激活函数：
```python
x = self.layer_1(x)
x = self.layer_2(x)  # 直接传递，无激活函数
```

这意味着多层线性变换的叠加仍然等价于单层线性变换（矩阵乘法满足结合律），没有引入额外的非线性表达能力。在实际应用中，隐藏层通常会加入 ReLU、Tanh 等激活函数：

```python
x = F.relu(self.layer_1(x))  # 推荐写法
```

### 7.3 网络宽度和深度的权衡

- **网络宽度**（每层的神经元数量）：增加宽度可以提升模型的表达能力，但参数量会平方级增长
- **网络深度**（层数）：增加深度可以让网络学习更复杂的层次化特征，但可能导致梯度消失/爆炸

### 7.4 优化器的选择

除了 SGD，PyTorch 还提供多种优化器：
- **Adam**：自适应学习率，通常收敛更快
- **RMSprop**：适合处理非平稳目标
- **Adagrad**：适合稀疏梯度场景

### 7.5 防止过拟合的方法

对于本例中大量参数的情况，可以采用：
- **Dropout**：随机丢弃部分神经元
- **正则化（L2）**：限制参数大小
- **早停（Early Stopping）**：验证集损失不再下降时停止训练
- **减少网络规模**：减少层数或每层的神经元数量

---

## 附录：LaTeX 公式渲染说明

本文档使用标准 Markdown LaTeX 格式：
- 行内公式使用单个美元符号包裹：`$公式内容$`
- 独立显示的公式使用两个美元符号并独占一行：

```
$$
公式内容
$$
```

支持的 LaTeX 语法包括：
- 基本数学符号：`+`、`-`、`*`、`/`、`=`
- 下标：`a_i`、`x_{ij}`
- 上标：`x^2`、`e^{-x}`
- 分数：`rac{numerator}{denominator}`
- 求和：`um_{i=1}^{N}`
- 对数：`og`、`n`
- 希腊字母：`lpha`、`eta`、`igma`
- 带帽符号：`at{y}`

> **注意**：LaTeX 公式的正确渲染需要编辑器支持 MathJax 或 KaTeX 渲染引擎。
> 推荐使用支持 LaTeX 的 Markdown 编辑器如：VS Code（配合 Markdown All in One 插件）、Typora、Jupyter Notebook 等。