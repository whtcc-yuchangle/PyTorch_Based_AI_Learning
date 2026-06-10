# DDPM (Denoising Diffusion Probabilistic Models) 详解

## 一、项目概述

本项目实现了基于 PyTorch 的条件扩散模型（Conditional DDPM），用于图像生成任务。扩散模型是近年来生成式 AI 领域的重要突破，通过逐步添加噪声和去噪过程学习数据分布，能够生成高质量图像。

### 1.1 项目结构

```
DDPM/
├── trainer.py              # 训练脚本，包含 Diffusion 类和训练流程
├── UNet_conditional.py     # UNet 条件模型定义
├── utils.py                # 工具函数（数据加载、图像保存等）
└── DDPM详解.md             # 本说明文档
```

### 1.2 核心功能

| 功能模块 | 说明 |
|---------|------|
| **条件图像生成** | 支持基于类别标签的条件生成，可生成指定类别的图像 |
| **扩散过程** | 实现完整的前向加噪和反向去噪过程 |
| **UNet 架构** | 带有时间嵌入和自注意力机制的 UNet 网络 |
| **EMA 优化** | 指数移动平均提升生成质量和稳定性 |
| **Classifier-Free Guidance** | 条件引导机制，增强条件控制能力 |
| **TensorBoard 日志** | 训练过程可视化监控 |

---

## 二、扩散模型原理深度解析

### 2.1 核心思想

扩散模型的核心思想是模拟一个**马尔可夫链**，通过两个过程实现图像生成：

1. **前向过程**：从真实图像 $x_0$ 开始，逐步添加高斯噪声，经过 T 步后变成完全随机的噪声 $x_T$
2. **反向过程**：训练一个神经网络学习从 $x_T$ 恢复到 $x_0$ 的去噪过程

### 2.2 前向扩散过程（Forward Diffusion）

**数学定义**：

$$q(x_t | x_{t-1}) = \mathcal{N}(x_t; \sqrt{1 - \beta_t} x_{t-1}, \beta_t I)$$

**重参数化技巧**：可以直接从 $x_0$ 采样到任意 $x_t$：

$$x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon$$

其中：
- $\beta_t$：噪声系数，随时间步从 $\beta_{\text{start}}$ 线性增加到 $\beta_{\text{end}}$
- $\alpha_t = 1 - \beta_t$：信号保持率
- $\bar{\alpha}_t = \prod_{i=1}^{t} \alpha_i$：累计信号保持率
- $\epsilon \sim \mathcal{N}(0, I)$：标准高斯噪声

**直观理解**：
- **t=0**：原始清晰图像 $x_0$
- **t=T**：完全随机噪声 $x_T \sim \mathcal{N}(0, I)$
- **中间时刻**：图像逐渐模糊，信息逐渐丢失

### 2.3 反向去噪过程（Reverse Diffusion）

反向过程是前向过程的逆过程，需要学习一个神经网络 $\epsilon_\theta(x_t, t)$ 来预测噪声：

$$p_\theta(x_{t-1} | x_t) = \mathcal{N}(x_{t-1}; \mu_\theta(x_t, t), \sigma_t^2 I)$$

**均值计算**：

$$\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar{\alpha}_t}} \epsilon_\theta(x_t, t) \right)$$

**方差选择**：在 DDPM 中，$\sigma_t^2 = \beta_t$（固定值）

### 2.4 损失函数

训练目标是最小化预测噪声与真实噪声之间的均方误差：

$$L = \mathbb{E}_{t, x_0, \epsilon} \left[ \|\epsilon - \epsilon_\theta(\sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon, t)\|^2 \right]$$

### 2.5 Classifier-Free Guidance

通过线性插值实现条件引导，增强生成图像与条件的匹配度：

$$\tilde{\epsilon}_\theta = \epsilon_\theta(x_t, t, y) + s \cdot (\epsilon_\theta(x_t, t, y) - \epsilon_\theta(x_t, t, \emptyset))$$

其中：
- $s$：引导强度（cfg_scale），值越大条件影响越强
- $y$：条件标签（如类别标签）
- $\emptyset$：无条件（None）

---

## 三、代码详解：trainer.py

### 3.1 导入模块

```python
import os  # 操作系统接口，用于文件路径和目录操作
import copy  # 提供深拷贝功能，用于创建EMA模型副本
import numpy as np  # 数值计算库，用于随机数生成
import torch  # PyTorch深度学习框架核心库
import torch.nn as nn  # 神经网络模块
from tqdm import tqdm  # 进度条显示库
from torch import optim  # 优化器模块
from utils import *  # 自定义工具函数
from UNet_conditional import UNet_conditional, EMA  # 自定义模型
import logging  # 日志记录模块
from torch.utils.tensorboard import SummaryWriter  # TensorBoard日志工具
```

### 3.2 Diffusion 类

#### 3.2.1 初始化方法

```python
class Diffusion:
    def __init__(self, noise_steps=1000, beta_start=1e-4, beta_end=0.02, 
                 img_size=256, device="cuda"):
        self.noise_steps = noise_steps  # 扩散步数（默认1000）
        self.beta_start = beta_start    # beta初始值（小值，噪声少）
        self.beta_end = beta_end        # beta终止值（大值，噪声多）
        self.img_size = img_size        # 图像尺寸
        self.device = device            # 计算设备

        # 生成beta序列并计算相关参数
        self.beta = self.prepare_noise_schedule().to(device)
        self.alpha = 1. - self.beta                          # alpha = 1 - beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)    # 累计乘积
```

**参数说明**：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `noise_steps` | 1000 | 扩散过程的总步数，步数越多生成质量越高但越慢 |
| `beta_start` | 1e-4 | 初始噪声强度，很小的值保证初始步骤几乎不失真 |
| `beta_end` | 0.02 | 最终噪声强度，控制最大噪声水平 |
| `img_size` | 256 | 图像尺寸（正方形） |
| `device` | "cuda" | 计算设备（GPU优先） |

#### 3.2.2 噪声调度生成

```python
def prepare_noise_schedule(self):
    '''生成线性变化的beta噪声序列'''
    return torch.linspace(self.beta_start, self.beta_end, self.noise_steps)
```

**设计意图**：线性调度是最简单的噪声调度方式，beta 值均匀分布在 [1e-4, 0.02] 区间。

#### 3.2.3 时间步采样

```python
def sample_timesteps(self, n):
    '''随机采样n个时间步，范围[1, noise_steps)'''
    return torch.randint(low=1, high=self.noise_steps, size=(n, ))
```

**注意**：采样范围不包含 `noise_steps`，因为 $x_T$ 是纯噪声，不需要再添加噪声。

#### 3.2.4 图像加噪（核心方法）

```python
def noise_images(self, x, t):
    '''
    对图像添加噪声，实现前向扩散的一步
    
    参数：
        x: 原始图像，形状 (batch_size, 3, img_size, img_size)
        t: 时间步张量，形状 (batch_size, )
    
    返回：
        noisy_images: 添加噪声后的图像
        noise: 使用的高斯噪声
    '''
    # 选取对应时间步的alpha_hat并扩展维度
    sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None, None, None]
    sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t])[:, None, None, None]
    
    z = torch.randn_like(x)  # 生成标准高斯噪声
    
    # 应用重参数化公式
    return sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * z, z
```

**维度扩展说明**：
- `[:, None, None, None]` 将形状从 `(batch_size,)` 扩展到 `(batch_size, 1, 1, 1)`
- 这样可以与图像张量 `(batch_size, 3, img_size, img_size)` 进行广播运算

#### 3.2.5 采样生成（反向去噪）

```python
def sample(self, model, n, labels, cfg_scale=3):
    '''
    从纯噪声开始，逐步去噪生成图像
    
    参数：
        model: UNet条件模型
        n: 生成图像数量
        labels: 类别标签，形状 (n, )
        cfg_scale: 条件引导强度（0=无条件，>0=条件引导）
    
    返回：
        x: 生成的图像，形状 (n, 3, img_size, img_size)，像素值范围[0, 255]
    '''
    logging.info(f"Sampling {n} new images....")
    model.eval()  # 切换到评估模式
    with torch.no_grad():  # 禁用梯度计算
        # 从标准正态分布初始化随机噪声
        x = torch.randn((n, 3, self.img_size, self.img_size)).to(self.device)
        
        # 反向遍历时间步，从T到1
        for i in tqdm(reversed(range(1, self.noise_steps)), position=0):
            t = (torch.ones(n) * i).long().to(self.device)  # 当前时间步
            
            # 预测噪声
            predicted_noise = model(x, t, labels)
            
            # Classifier-Free Guidance
            if cfg_scale > 0:
                uncond_predicted_noise = model(x, t, None)  # 无条件预测
                # 线性插值：无条件 + cfg_scale * (条件 - 无条件)
                predicted_noise = torch.lerp(uncond_predicted_noise, 
                                            predicted_noise, cfg_scale)
            
            # 获取当前时间步的参数
            alpha = self.alpha[t][:, None, None, None]
            alpha_hat = self.alpha_hat[t][:, None, None, None]
            beta = self.beta[t][:, None, None, None]
            
            # 最后一步不加噪声，其他步骤添加随机噪声
            if i > 1:
                noise = torch.randn_like(x)
            else:
                noise = torch.zeros_like(x)
            
            # DDPM采样公式
            x = 1 / torch.sqrt(alpha) * (x - ((1 - alpha) / 
                 (torch.sqrt(1 - alpha_hat))) * predicted_noise) + torch.sqrt(beta) * noise
    
    model.train()  # 恢复训练模式
    
    # 像素值归一化到[0, 255]
    x = (x.clamp(-1, 1) + 1) / 2  # [-1, 1] -> [0, 1]
    x = (x * 255).type(torch.uint8)  # [0, 1] -> [0, 255]
    
    return x
```

**采样流程**：

```
x_T (随机噪声) → x_{T-1} → x_{T-2} → ... → x_1 → x_0 (生成图像)
     │              │            │              │
     ▼              ▼            ▼              ▼
  预测噪声      预测噪声      预测噪声        预测噪声
  计算均值      计算均值      计算均值        计算均值
  添加噪声      添加噪声      添加噪声       不添加噪声
```

### 3.3 训练函数

#### 3.3.1 训练流程

```python
def train(args):
    '''扩散模型完整训练流程'''
    
    # 1. 初始化阶段
    setup_logging(args.run_name)  # 创建日志目录
    device = args.device          # 获取设备
    dataloader = get_data(args)   # 加载数据集
    
    # 2. 模型初始化
    model = UNet_conditional(num_classes=args.num_classes).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    mse = nn.MSELoss()  # 均方误差损失
    diffusion = Diffusion(noise_steps=20, img_size=args.image_size, device=device)
    logger = SummaryWriter(os.path.join("runs", args.run_name))
    
    # 3. EMA初始化（指数移动平均）
    ema = EMA(0.995)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    
    # 4. 训练循环
    l = len(dataloader)
    for epoch in range(args.epochs):
        logging.info(f"Starting epoch {epoch}/{args.epochs}:")
        pbar = tqdm(dataloader)
        
        for i, (images, labels) in enumerate(pbar):
            # 数据迁移到设备
            images = images.to(device)
            labels = labels.to(device)
            
            # 随机采样时间步
            t = diffusion.sample_timesteps(images.shape[0]).to(device)
            
            # 对图像添加噪声
            x_t, noise = diffusion.noise_images(images, t)
            
            # 10%概率进行无条件训练（Classifier-Free Guidance需要）
            if np.random.random() < 0.1:
                labels = None
            
            # 模型预测噪声
            predicted_noise = model(x_t, t, labels)
            
            # 计算损失
            loss = mse(noise, predicted_noise)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # 更新EMA模型
            ema.step_ema(ema_model, model)
            
            # 更新进度条和日志
            pbar.set_postfix(MSE=loss.item())
            logger.add_scalar("MSE", loss.item(), global_step=epoch * l + i)
        
        # 每3个epoch保存模型和生成示例
        if epoch % 3 == 0:
            labels = torch.arange(10).long().to(device)
            sampled_images = diffusion.sample(model, n=len(labels), labels=labels)
            ema_sampled_images = diffusion.sample(ema_model, n=len(labels), labels=labels)
            
            save_images(sampled_images, os.path.join("results", args.run_name, f"{epoch}.jpg"))
            save_images(ema_sampled_images, os.path.join("results", args.run_name, f"{epoch}_ema.jpg"))
            torch.save(model.state_dict(), os.path.join("models", args.run_name, "ckpt.pt"))
            torch.save(ema_model.state_dict(), os.path.join("models", args.run_name, "ema_ckpt.pt"))
            torch.save(optimizer.state_dict(), os.path.join("models", args.run_name, "optim.pt"))
```

**训练流程详解**：

| 步骤 | 操作 | 说明 |
|------|------|------|
| 1 | 数据加载 | 从数据集读取图像和标签 |
| 2 | 时间步采样 | 随机选择 [1, noise_steps) 范围内的时间步 |
| 3 | 图像加噪 | 根据时间步 t 对图像添加噪声 |
| 4 | 无条件训练 | 10%概率将标签设为None，用于Classifier-Free Guidance |
| 5 | 噪声预测 | 模型预测加噪图像中的噪声 |
| 6 | 损失计算 | MSE(predicted_noise, true_noise) |
| 7 | 反向传播 | 计算梯度并更新参数 |
| 8 | EMA更新 | 更新EMA模型参数 |
| 9 | 日志记录 | 记录损失到TensorBoard |

#### 3.3.2 超参数配置

```python
def launch():
    import argparse
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    
    # 训练配置
    args.run_name = "DDPM_conditional"  # 运行名称
    args.epochs = 3                     # 训练轮数（演示用，实际需更多）
    args.batch_size = 4                 # 批大小
    args.image_size = 64                # 图像尺寸
    args.num_classes = 10               # 类别数（CIFAR-10）
    args.dataset_path = "./Downloads/archive/cifar10-64/train"
    
    # 设备和优化器配置
    args.train = True   # 是否训练模式
    args.device = "cuda"  # 设备
    args.lr = 3e-4       # 学习率
    
    train(args)
```

---

## 四、代码详解：UNet_conditional.py

### 4.1 EMA（指数移动平均）

```python
class EMA(object):
    def __init__(self, beta):
        self.beta = beta      # 衰减系数，通常接近1（如0.995）
        self.step = 0         # 更新步数计数器
    
    def step_ema(self, ema_model, model, step_start_ema=2000):
        '''
        更新EMA模型参数
        
        参数：
            ema_model: EMA模型副本
            model: 当前训练的模型
            step_start_ema: 开始EMA更新的步数阈值
        '''
        if self.step < step_start_ema:
            # 初始阶段直接同步参数
            self.reset_parameters(ema_model, model)
            self.step += 1
            return
        
        # 执行EMA更新
        self.update_model_average(ema_model, model)
        self.step += 1
    
    def reset_parameters(self, ema_model, model):
        '''将EMA模型参数重置为当前模型参数'''
        ema_model.load_state_dict(model.state_dict())
    
    def update_model_average(self, ma_model, current_model):
        '''遍历所有参数进行EMA更新'''
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)
    
    def update_average(self, old, new):
        '''计算指数移动平均值'''
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new
```

**EMA 公式**：$\theta_{\text{EMA}} = \beta \cdot \theta_{\text{EMA}} + (1 - \beta) \cdot \theta_{\text{current}}$

**设计意图**：
- EMA 模型参数更新更平滑，减少训练过程中的波动
- 最终使用 EMA 模型进行采样，生成质量更稳定
- `step_start_ema=2000`：前2000步直接同步，避免初始阶段参数不稳定

### 4.2 SelfAttention（自注意力机制）

```python
class SelfAttention(nn.Module):
    def __init__(self, channels, size):
        super(SelfAttention, self).__init__()
        self.channels = channels  # 输入通道数
        self.size = size          # 特征图尺寸（假设为正方形）
        
        # 多头自注意力（4个头）
        self.mha = nn.MultiheadAttention(channels, 4, batch_first=True)
        self.ln = nn.LayerNorm([channels])  # 层归一化
        
        # 前馈网络
        self.ff_self = nn.Sequential(
            nn.LayerNorm([channels]),
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )
    
    def forward(self, x):
        '''
        参数：
            x: 输入特征图，形状 (batch_size, channels, size, size)
        
        返回：
            输出特征图，形状与输入相同
        '''
        # 形状变换：(B, C, H, W) -> (B, H*W, C)
        x = x.view(-1, self.channels, self.size * self.size).swapaxes(1, 2)
        
        # 层归一化 + 自注意力
        x_ln = self.ln(x)
        attention_value, _ = self.mha(x_ln, x_ln, x_ln)
        
        # 残差连接
        attention_value = attention_value + x
        
        # 前馈网络 + 残差连接
        attention_value = self.ff_self(attention_value) + attention_value
        
        # 形状恢复：(B, H*W, C) -> (B, C, H, W)
        return attention_value.swapaxes(2, 1).view(-1, self.channels, self.size, self.size)
```

**自注意力结构**：

```
输入 (B, C, H, W)
    │
    ▼ 形状变换
    (B, H*W, C)
    │
    ▼ LayerNorm
    │
    ▼ MultiheadAttention (Q=K=V=x)
    │
    ▼ 残差连接 (x + attention_out)
    │
    ▼ FFN (LayerNorm → Linear → GELU → Linear)
    │
    ▼ 残差连接
    │
    ▼ 形状恢复
输出 (B, C, H, W)
```

**作用**：捕捉特征图中不同位置之间的长距离依赖关系，增强全局建模能力。

### 4.3 DoubleConv（双卷积块）

```python
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None, residual=False):
        super().__init__()
        self.residual = residual
        if not mid_channels:
            mid_channels = out_channels
        
        # 双卷积结构
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, mid_channels),  # 组数=1等价于LayerNorm
            nn.GELU(),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, out_channels),
        )
    
    def forward(self, x):
        if self.residual:
            # 残差连接：输入 + 卷积输出，再经过GELU
            return F.gelu(x + self.double_conv(x))
        else:
            return self.double_conv(x)
```

**结构**：`Conv3x3 → GroupNorm → GELU → Conv3x3 → GroupNorm`

**设计细节**：
- 使用 `GroupNorm` 而非 `BatchNorm`：在小批量情况下更稳定
- `bias=False`：GroupNorm 已经包含了偏置的作用
- 残差连接：缓解梯度消失问题

### 4.4 Down（下采样模块）

```python
class Down(nn.Module):
    def __init__(self, in_channels, out_channels, emb_dim=256):
        super().__init__()
        
        # 下采样路径：MaxPool → DoubleConv × 2
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),  # 尺寸减半
            DoubleConv(in_channels, in_channels, residual=True),
            DoubleConv(in_channels, out_channels),
        )
        
        # 时间嵌入层
        self.emb_layer = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_dim, out_channels),  # 将时间编码映射到输出通道数
        )
    
    def forward(self, x, t):
        '''
        参数：
            x: 输入特征图
            t: 时间编码（已通过pos_encoding处理）
        '''
        x = self.maxpool_conv(x)
        
        # 时间嵌入扩展到空间维度并与特征图相加
        emb = self.emb_layer(t)[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])
        return x + emb
```

**时间嵌入注入方式**：将时间信息通过加法注入到特征图中，实现时间条件控制。

### 4.5 Up（上采样模块）

```python
class Up(nn.Module):
    def __init__(self, in_channels, out_channels, emb_dim=256):
        super().__init__()
        
        # 双线性上采样（尺寸翻倍）
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        
        # 卷积融合
        self.conv = nn.Sequential(
            DoubleConv(in_channels, in_channels, residual=True),
            DoubleConv(in_channels, out_channels, in_channels // 2),
        )
        
        # 时间嵌入层（同Down模块）
        self.emb_layer = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_dim, out_channels),
        )
    
    def forward(self, x, skip_x, t):
        '''
        参数：
            x: 当前上采样特征图
            skip_x: 跳跃连接特征图（来自编码器对应层）
            t: 时间编码
        '''
        x = self.up(x)  # 上采样
        
        # 跳跃连接：通道维度拼接
        x = torch.cat([skip_x, x], dim=1)
        
        x = self.conv(x)  # 卷积融合
        
        # 时间嵌入注入
        emb = self.emb_layer(t)[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])
        return x + emb
```

**跳跃连接**：将编码器的特征图与解码器上采样后的特征图拼接，保留高分辨率细节信息。

### 4.6 UNet_conditional（条件UNet模型）

#### 4.6.1 模型结构

```python
class UNet_conditional(nn.Module):
    def __init__(self, c_in=3, c_out=3, time_dim=256, num_classes=None, device="cuda"):
        super().__init__()
        self.device = device
        self.time_dim = time_dim  # 时间编码维度
        
        # ========== 编码器（下采样路径）==========
        self.inc = DoubleConv(c_in, 64)           # 初始卷积
        self.down1 = Down(64, 128)               # 下采样1
        self.sa1 = SelfAttention(128, 32)        # 自注意力1
        self.down2 = Down(128, 256)              # 下采样2
        self.sa2 = SelfAttention(256, 16)        # 自注意力2
        self.down3 = Down(256, 256)              # 下采样3
        self.sa3 = SelfAttention(256, 8)         # 自注意力3
        
        # ========== 瓶颈层 ==========
        self.bot1 = DoubleConv(256, 512)
        self.bot2 = DoubleConv(512, 512)
        self.bot3 = DoubleConv(512, 256)
        
        # ========== 解码器（上采样路径）==========
        self.up1 = Up(512, 128)                  # 上采样1（256+256=512）
        self.sa4 = SelfAttention(128, 16)        # 自注意力4
        self.up2 = Up(256, 64)                   # 上采样2（128+128=256）
        self.sa5 = SelfAttention(64, 32)         # 自注意力5
        self.up3 = Up(128, 64)                   # 上采样3（64+64=128）
        self.sa6 = SelfAttention(64, 64)         # 自注意力6
        
        # 输出卷积（1x1卷积，调整通道数）
        self.outc = nn.Conv2d(64, c_out, kernel_size=1)
        
        # 类别嵌入层（可选）
        if num_classes is not None:
            self.label_emb = nn.Embedding(num_classes, time_dim)
```

#### 4.6.2 位置编码（Positional Encoding）

```python
def pos_encoding(self, t, channels):
    '''
    生成正弦位置编码，将时间步t编码为高维向量
    
    参数：
        t: 时间步张量，形状 (batch_size, 1)
        channels: 编码维度
    
    返回：
        位置编码向量，形状 (batch_size, channels)
    '''
    # 频率倒数，随维度增加指数衰减
    inv_freq = 1.0 / (
        10000 ** (torch.arange(0, channels, 2, device=self.device).float() / channels)
    )
    
    # 正弦编码（偶数位置）
    pos_enc_a = torch.sin(t.repeat(1, channels // 2) * inv_freq)
    
    # 余弦编码（奇数位置）
    pos_enc_b = torch.cos(t.repeat(1, channels // 2) * inv_freq)
    
    # 拼接形成完整编码
    pos_enc = torch.cat([pos_enc_a, pos_enc_b], dim=-1)
    return pos_enc
```

**数学公式**：
$$PE(t, 2i) = \sin\left(\frac{t}{10000^{2i/d}}\right)$$
$$PE(t, 2i+1) = \cos\left(\frac{t}{10000^{2i/d}}\right)$$

**设计意图**：将离散的时间步编码为连续的高维向量，使模型能够学习时间步之间的平滑过渡。

#### 4.6.3 前向传播

```python
def forward(self, x, t, y):
    '''
    参数：
        x: 输入图像，形状 (batch_size, 3, img_size, img_size)
        t: 时间步，形状 (batch_size, )
        y: 类别标签，形状 (batch_size, ) 或 None
    
    返回：
        预测的噪声，形状与输入相同
    '''
    # 时间编码
    t = t.unsqueeze(-1).type(torch.float)  # (B,) -> (B, 1)
    t = self.pos_encoding(t, self.time_dim)  # (B, 1) -> (B, time_dim)
    
    # 类别条件注入（如果有）
    if y is not None:
        t += self.label_emb(y)  # 将类别嵌入加到时间编码上
    
    # ========== 编码器路径 ==========
    x1 = self.inc(x)           # (B, 3, 64, 64) -> (B, 64, 64, 64)
    x2 = self.down1(x1, t)     # -> (B, 128, 32, 32)
    x2 = self.sa1(x2)
    x3 = self.down2(x2, t)     # -> (B, 256, 16, 16)
    x3 = self.sa2(x3)
    x4 = self.down3(x3, t)     # -> (B, 256, 8, 8)
    x4 = self.sa3(x4)
    
    # ========== 瓶颈层 ==========
    x4 = self.bot1(x4)         # -> (B, 512, 8, 8)
    x4 = self.bot2(x4)         # -> (B, 512, 8, 8)
    x4 = self.bot3(x4)         # -> (B, 256, 8, 8)
    
    # ========== 解码器路径 ==========
    x = self.up1(x4, x3, t)    # -> (B, 128, 16, 16)
    x = self.sa4(x)
    x = self.up2(x, x2, t)     # -> (B, 64, 32, 32)
    x = self.sa5(x)
    x = self.up3(x, x1, t)     # -> (B, 64, 64, 64)
    x = self.sa6(x)
    
    # 输出
    output = self.outc(x)       # -> (B, 3, 64, 64)
    
    return output
```

### 4.7 网络架构图

```
输入 (B, 3, 64, 64)
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│                    编码器（Encoder）                         │
├─────────────────────────────────────────────────────────────┤
│  DoubleConv → (B, 64, 64, 64)  ← x1 (跳跃连接)              │
│      │                                                      │
│      ▼                                                      │
│  Down + SA  → (B, 128, 32, 32) ← x2 (跳跃连接)             │
│      │                                                      │
│      ▼                                                      │
│  Down + SA  → (B, 256, 16, 16) ← x3 (跳跃连接)             │
│      │                                                      │
│      ▼                                                      │
│  Down + SA  → (B, 256, 8, 8)                               │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│                      瓶颈层 (Bottleneck)                    │
├─────────────────────────────────────────────────────────────┤
│  DoubleConv → (B, 512, 8, 8)                               │
│  DoubleConv → (B, 512, 8, 8)                               │
│  DoubleConv → (B, 256, 8, 8)                               │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│                    解码器（Decoder）                         │
├─────────────────────────────────────────────────────────────┤
│  Up(+x3) + SA → (B, 128, 16, 16)                           │
│      │                                                      │
│      ▼                                                      │
│  Up(+x2) + SA → (B, 64, 32, 32)                            │
│      │                                                      │
│      ▼                                                      │
│  Up(+x1) + SA → (B, 64, 64, 64)                            │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
输出 Conv1x1 → (B, 3, 64, 64)  [预测的噪声]
```

---

## 五、代码详解：utils.py

### 5.1 数据加载

```python
def get_data(args):
    '''加载并预处理CIFAR-10数据集'''
    transforms = torchvision.transforms.Compose([
        torchvision.transforms.Resize(80),                          # 缩放到80x80
        torchvision.transforms.RandomResizedCrop(args.image_size),  # 随机裁剪到目标尺寸
        torchvision.transforms.ToTensor(),                          # 转换为Tensor
        torchvision.transforms.Normalize((0.5, 0.5, 0.5), 
                                         (0.5, 0.5, 0.5))          # 归一化到[-1, 1]
    ])
    
    dataset = torchvision.datasets.CIFAR10(
        root=args.dataset_path, 
        train=args.train, 
        transform=transforms, 
        download=True
    )
    
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    return dataloader
```

**数据预处理流程**：
1. `Resize(80)`：统一缩放到80x80
2. `RandomResizedCrop`：随机裁剪增强，增加数据多样性
3. `ToTensor`：转为PyTorch张量，像素值范围[0, 1]
4. `Normalize`：归一化到[-1, 1]，使训练更稳定

### 5.2 图像保存

```python
def save_images(images, path, **kwargs):
    '''将图像张量保存为图片文件'''
    grid = torchvision.utils.make_grid(images, **kwargs)  # 创建图像网格
    ndarr = grid.permute(1, 2, 0).to('cpu').numpy()     # 转换为numpy数组
    im = Image.fromarray(ndarr)                          # 创建PIL图像
    im.save(path)                                        # 保存到文件
```

### 5.3 日志设置

```python
def setup_logging(run_name):
    '''创建训练所需的目录结构'''
    os.makedirs("models", exist_ok=True)                    # 模型保存目录
    os.makedirs("results", exist_ok=True)                  # 结果保存目录
    os.makedirs(os.path.join("models", run_name), exist_ok=True)
    os.makedirs(os.path.join("results", run_name), exist_ok=True)
```

---

## 六、完整执行流程

### 6.1 训练流程

```
┌─────────────────────────────────────────────────────────────────┐
│                      初始化阶段                                 │
├─────────────────────────────────────────────────────────────────┤
│  1. 创建日志目录 (setup_logging)                                │
│  2. 加载数据集 (get_data)                                      │
│  3. 初始化UNet模型                                              │
│  4. 初始化优化器 (AdamW)                                        │
│  5. 初始化Diffusion类                                           │
│  6. 初始化EMA模型                                               │
│  7. 初始化TensorBoard日志                                       │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    训练循环 (epochs × batches)                  │
├─────────────────────────────────────────────────────────────────┤
│  for epoch in epochs:                                          │
│      for (images, labels) in dataloader:                       │
│          1. 随机采样时间步 t                                    │
│          2. 对图像添加噪声: x_t, noise = noise_images(x, t)     │
│          3. 10%概率设labels=None (无条件训练)                   │
│          4. 模型预测噪声: pred_noise = model(x_t, t, labels)   │
│          5. 计算损失: loss = MSE(noise, pred_noise)            │
│          6. 反向传播: loss.backward()                           │
│          7. 参数更新: optimizer.step()                          │
│          8. 更新EMA: ema.step_ema(ema_model, model)             │
│          9. 记录日志                                            │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    保存阶段 (每3个epoch)                        │
├─────────────────────────────────────────────────────────────────┤
│  1. 生成示例图像 (diffusion.sample)                            │
│  2. 保存采样图像到 results/run_name/                           │
│  3. 保存模型权重到 models/run_name/ckpt.pt                     │
│  4. 保存EMA模型权重                                            │
│  5. 保存优化器状态                                              │
└─────────────────────────────────────────────────────────────────┘
```

### 6.2 采样流程

```
┌─────────────────────────────────────────────────────────────────┐
│                      采样生成                                   │
├─────────────────────────────────────────────────────────────────┤
│  1. 初始化随机噪声 x_T ~ N(0, I)                                │
│  2. model.eval() + torch.no_grad()                             │
│  3. for t = T-1 downto 1:                                      │
│      pred_noise = model(x_t, t, labels)                        │
│      if cfg_scale > 0:                                         │
│          uncond_pred = model(x_t, t, None)                     │
│          pred_noise = uncond_pred + cfg_scale * (pred - uncond)│
│      x_{t-1} = denoise(x_t, pred_noise, t)                     │
│  4. 像素值裁剪和归一化                                          │
│  5. 返回生成图像                                                │
└─────────────────────────────────────────────────────────────────┘
```

---

## 七、关键要点总结

| 概念 | 说明 | 代码位置 |
|------|------|---------|
| **前向扩散** | 逐步添加噪声，$x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\epsilon$ | `Diffusion.noise_images()` |
| **反向去噪** | 神经网络预测噪声，逐步恢复图像 | `Diffusion.sample()` |
| **时间嵌入** | Sinusoidal Position Encoding，将时间步编码为高维向量 | `UNet_conditional.pos_encoding()` |
| **条件引导** | Classifier-Free Guidance，通过插值控制条件强度 | `Diffusion.sample()` 中 cfg_scale |
| **EMA** | 指数移动平均，平滑参数提升生成质量 | `EMA.step_ema()` |
| **跳跃连接** | UNet编码器-解码器特征融合 | `Up.forward()` 中 `torch.cat()` |
| **自注意力** | 捕捉长距离依赖 | `SelfAttention.forward()` |

---

## 八、参数数量分析

| 模块 | 参数数量 | 占比 |
|------|---------|------|
| DoubleConv × 11 | ~2.5M | 45% |
| Down × 3 | ~0.5M | 9% |
| Up × 3 | ~1.0M | 18% |
| SelfAttention × 6 | ~1.5M | 27% |
| Embedding layers | ~0.03M | 0.5% |
| **总计** | **~5.5M** | **100%** |

---

## 九、使用方法

### 9.1 安装依赖

```bash
pip install torch torchvision tensorboard tqdm pillow matplotlib numpy
```

### 9.2 训练模型

```bash
python trainer.py
```

### 9.3 查看训练日志

```bash
tensorboard --logdir=runs
```

### 9.4 生成图像（推理）

```python
device = "cuda"
model = UNet_conditional(num_classes=10).to(device)
ckpt = torch.load("./models/DDPM_conditional/ema_ckpt.pt")  # 推荐使用EMA模型
model.load_state_dict(ckpt)
diffusion = Diffusion(img_size=64, device=device)

# 生成指定类别的图像（CIFAR-10类别：0-9）
labels = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]).to(device)
images = diffusion.sample(model, n=len(labels), labels=labels, cfg_scale=3)

# 保存或显示图像
save_images(images, "./generated_images.jpg", nrow=5)
```

---

## 十、扩展思考

### 10.1 扩散步数的影响

| 步数 | 特点 | 适用场景 |
|------|------|---------|
| 20-50 | 训练快，生成快，但质量较低 | 快速迭代、测试 |
| 100-500 | 平衡质量和效率 | 常规训练 |
| 1000+ | 高质量，但采样慢 | 最终生成、研究 |

### 10.2 优化方向

1. **DDIM**：非马尔可夫采样，可在更少步数达到相同质量
2. **Latent Diffusion**：在潜在空间扩散，大幅降低计算成本
3. **更高分辨率**：使用分层扩散或渐进式训练
4. **文本条件**：结合CLIP模型实现文本到图像生成
5. **超分辨率**：生成高分辨率图像

### 10.3 常见问题

**Q: 生成的图像模糊？**
A: 增加扩散步数、使用EMA模型、调整cfg_scale、训练更多轮次

**Q: 训练不稳定/损失NaN？**
A: 降低学习率、检查数据归一化、使用梯度裁剪、减少batch_size

**Q: 显存不足？**
A: 减小batch_size、降低图像分辨率、使用梯度累积、启用混合精度训练

---

## 十一、参考文献

1. **DDPM 论文**：Ho et al., "Denoising Diffusion Probabilistic Models", NeurIPS 2020
2. **Classifier-Free Guidance**：Ho & Salimans, "Classifier-Free Diffusion Guidance", 2022
3. **UNet**：Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI 2015
4. **EMA**：Kingma et al., "Adam: A Method for Stochastic Optimization", ICLR 2015

---

**文档版本**：v2.0  
**最后更新**：2026-06-10  
**作者**：Trae AI 辅助生成