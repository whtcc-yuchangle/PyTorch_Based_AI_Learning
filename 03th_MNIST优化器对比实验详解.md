# PyTorch MNIST 优化器对比实验详解

## 一、实验概述

本实验通过在 MNIST 手写数字数据集上训练多层感知机（MLP），对比不同优化器（SGD、SGD with Momentum、Adagrad）的训练效果和收敛速度。

**实验目标**：
- 理解不同优化器的工作原理
- 观察优化器对模型训练的影响
- 对比各优化器的收敛速度和稳定性

**数据集**：MNIST 手写数字数据集（60,000 张训练图像，10,000 张测试图像）

---

## 二、代码结构解析

### 2.1 导包与依赖

```python
import numpy as np
import random
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import tqdm  # 进度条工具
```

### 2.2 超参数配置

```python
class HyperParameters(object):
    batch_size = 128      # 批次大小
    random_crop = 28      # 随机裁剪窗口大小
    input_dim = 28 * 28   # 输入维度（28x28像素）
    hidden_dim = 256      # 隐藏层维度
    output_dim = 10       # 输出类别数（0-9）
    seed = 123            # 随机种子
    epoch = 5             # 训练轮数
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

**超参数说明**：

| 参数 | 值 | 说明 |
|------|-----|------|
| `batch_size` | 128 | 每次迭代处理的样本数 |
| `input_dim` | 784 | 28x28 像素展开为一维向量 |
| `hidden_dim` | 256 | 隐藏层神经元数量 |
| `output_dim` | 10 | 10个数字类别 |
| `epoch` | 5 | 训练轮数 |
| `device` | cuda/cpu | 计算设备 |

### 2.3 数据预处理与增强

```python
mean = 0.13066048920154572
std = 0.30810779333114624

train_transforms = transforms.Compose([
    transforms.RandomRotation(5),          # 随机旋转±5°
    transforms.RandomCrop(HP.random_crop, padding=2),  # 随机裁剪
    transforms.ToTensor(),                 # 转换为张量
    transforms.Normalize(mean=[mean], std=[std])  # 归一化
])

train_dataset = datasets.MNIST(
    root='./mnist/',
    download=False,
    train=True,
    transform=train_transforms,
)
```

**数据增强策略**：
- **随机旋转**：增加数据多样性，提升模型泛化能力
- **随机裁剪**：防止模型过度依赖图像边缘特征
- **归一化**：加速收敛，提高数值稳定性

### 2.4 数据加载器

```python
train_loader = data.DataLoader(
    train_dataset,
    shuffle=True,
    batch_size=HP.batch_size,
    drop_last=True
)
```

**输出信息**：
```
测试：所有样本数量为：60000
当前的batch_size的大小为：128
当前数据集dataloader对象中总计封装了468个batch
当前数据集下一个batch的形状为：torch.Size([128, 1, 28, 28])
```

### 2.5 MLP 模型定义

```python
class MnistMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer_1 = nn.Linear(input_dim, hidden_dim)
        self.layer_2 = nn.Linear(hidden_dim, hidden_dim)
        self.layer_3 = nn.Linear(hidden_dim, output_dim)
        self.init_parameters()
    
    def init_parameters(self):
        for name, layer_params in self.named_parameters():
            if 'weight' in name:
                nn.init.kaiming_normal_(layer_params, nonlinearity='relu')
            elif 'bias' in name:
                nn.init.constant_(layer_params, 0)
    
    def forward(self, x):
        batch_size, *_ = x.shape
        x = x.view(batch_size, -1)  # 展平图像
        return self.layer_3(F.relu(self.layer_2(F.relu(self.layer_1(x)))))
```

**网络结构**：
```
输入层 (784) → 隐藏层1 (256) → ReLU → 隐藏层2 (256) → ReLU → 输出层 (10)
```

**参数初始化**：
- **权重**：使用 Kaiming 初始化（针对 ReLU 激活函数优化）
- **偏置**：初始化为 0

### 2.6 训练函数

```python
def train_epoch(iterator, model, optimizer, crit, device):
    losses = []
    for images, labels in tqdm.tqdm(iterator):
        images = images.to(device)
        y_true = labels.to(device)
        
        optimizer.zero_grad()
        y_predict = model(images)
        loss = crit(y_predict, y_true)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses

def train(train_iterator, model, optimizer, crit, device, n_epochs=HP.epoch):
    losses = []
    model.init_parameters()  # 每次训练前重新初始化参数
    for epoch in range(n_epochs):
        epoch_loss = train_epoch(train_iterator, model, optimizer, crit, device)
        losses.extend(epoch_loss)
    return losses
```

### 2.7 绘图函数

```python
def plot_loss(loss, title=None, ymin=0, ymax=None, figsize=(15,5)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(loss)
    ax.set_title(title)
    ax.set_ylabel('Loss')
    ax.set_xlabel('Update Step Numbers')
    ax.set_ylim(ymin=ymin, ymax=ymax)
    ax.grid()

def plot_losses(losses, labels, title=None, ymin=0, ymax=None, figsize=(15,5)):
    fig, ax = plt.subplots(figsize=figsize)
    for loss, label in zip(losses, labels):
        ax.plot(loss, label=label)
    ax.set_title(title)
    ax.set_ylabel('Loss')
    ax.set_xlabel('Update Step Numbers')
    ax.set_ylim(ymin=ymin, ymax=ymax)
    ax.grid()
    ax.legend(loc='upper right')
```

---

## 三、优化器对比实验

### 3.1 SGD（随机梯度下降）

```python
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
sgd_loss = train(train_iterator=train_loader, model=model, 
                 optimizer=optimizer, crit=crit, device=HP.device)
```

**SGD 特点**：
- 基本的梯度下降算法
- 每次迭代使用一个 batch 的数据计算梯度
- 学习率固定，收敛较慢
- 容易陷入局部最优

### 3.2 SGD with Momentum

```python
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)
sgd_with_momentum_loss = train(...)
```

**Momentum 原理**：
$$v_t = \gamma v_{t-1} + \eta \nabla L(\theta)$$
$$\theta = \theta - v_t$$

**特点**：
- 引入动量项，加速收敛
- 减少震荡，平滑梯度更新
- `momentum=0.9` 表示保留 90% 的历史梯度信息

### 3.3 Adagrad

```python
optimizer = torch.optim.Adagrad(model.parameters(), lr=1e-3)
adagrad_loss = train(...)
```

**Adagrad 原理**：
$$\theta_{t+1,i} = \theta_{t,i} - \frac{\eta}{\sqrt{G_{t,ii} + \epsilon}} g_{t,i}$$

**特点**：
- 自适应学习率
- 对稀疏特征更友好
- 学习率单调递减，可能过早停止

---

## 四、实验结果分析

### 4.1 损失曲线对比

| 优化器 | 初始损失 | 收敛速度 | 稳定性 |
|--------|----------|----------|--------|
| **SGD** | 较高 | 较慢 | 较差（震荡明显） |
| **SGD + Momentum** | 中等 | 较快 | 较好（震荡减小） |
| **Adagrad** | 较低 | 快 | 好（平滑收敛） |

### 4.2 优化器性能对比

```python
losses = [sgd_loss, sgd_with_momentum_loss, adagrad_loss]
labels = ['init sgd', 'sgd with momentum', 'adagrad']
plot_losses(losses=losses, labels=labels, 
            title='SGD vs. SGD with Momentum vs. Adagrad')
```

**预期结果**：
1. **SGD**：损失下降缓慢，震荡较大
2. **SGD + Momentum**：损失下降较快，震荡明显减少
3. **Adagrad**：损失下降最快，曲线最平滑

---

## 五、优化器原理深度解析

### 5.1 SGD（随机梯度下降）

**公式**：
$$\theta_{t+1} = \theta_t - \eta \nabla L(\theta_t)$$

**优点**：
- 简单易实现
- 内存占用小

**缺点**：
- 收敛速度慢
- 容易陷入局部最优
- 对学习率敏感

### 5.2 SGD with Momentum

**公式**：
$$v_t = \gamma v_{t-1} + \eta \nabla L(\theta_t)$$
$$\theta_{t+1} = \theta_t - v_t$$

**动量的作用**：
- 累积历史梯度方向
- 在梯度方向一致时加速
- 在梯度方向改变时减速（阻尼效应）

### 5.3 Adagrad

**公式**：
$$G_t = G_{t-1} + g_t \odot g_t$$
$$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{G_t + \epsilon}} \odot g_t$$

**自适应学习率**：
- 对频繁出现的特征，学习率变小
- 对稀疏特征，学习率保持较大
- 适合处理稀疏数据

---

## 六、关键要点总结

| 概念 | 说明 |
|------|------|
| **SGD** | 基础优化器，简单但收敛慢 |
| **Momentum** | 引入惯性，加速收敛，减少震荡 |
| **Adagrad** | 自适应学习率，适合稀疏数据 |
| **Kaiming 初始化** | 针对 ReLU 激活函数的权重初始化方法 |
| **数据增强** | 通过旋转、裁剪等增加数据多样性 |
| **GPU 加速** | 使用 CUDA 加速训练过程 |

---

## 七、扩展思考

### 7.1 为什么每次训练前要重新初始化参数？

为了保证实验的公平性，每次使用不同优化器训练时，模型参数都从相同的初始状态开始，这样对比结果才具有可比性。

### 7.2 学习率的选择

本实验使用固定学习率 `lr=1e-3`，实际应用中可以尝试：
- 学习率衰减策略
- 自适应学习率优化器（如 Adam）
- 学习率搜索

### 7.3 其他优化器推荐

| 优化器 | 特点 |
|--------|------|
| **Adam** | 结合 Momentum 和 RMSprop，自适应学习率 |
| **RMSprop** | 类似 Adagrad，但使用指数移动平均 |
| **AdamW** | Adam + 权重衰减，改善正则化 |

### 7.4 实验改进建议

1. **添加验证集**：防止过拟合，选择最佳模型
2. **调整超参数**：尝试不同的学习率和动量值
3. **增加训练轮数**：观察长期收敛趋势
4. **添加测试集评估**：计算最终准确率

---

## 附录：训练流程总结

```
数据准备 → 模型初始化 → 优化器选择 → 训练循环 → 损失记录 → 结果可视化
    ↓
数据增强（旋转、裁剪）
    ↓
数据加载（DataLoader）
    ↓
前向传播 → 损失计算 → 反向传播 → 参数更新
```

**训练循环核心步骤**：
1. `optimizer.zero_grad()` - 梯度清零
2. `model(images)` - 前向传播
3. `crit(y_predict, y_true)` - 计算损失
4. `loss.backward()` - 反向传播
5. `optimizer.step()` - 参数更新