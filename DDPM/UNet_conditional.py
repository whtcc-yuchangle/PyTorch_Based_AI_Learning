import torch  # 导入PyTorch库，主要用于张量操作和深度学习计算
import torch.nn as nn  # 导入神经网络模块，包含各种层和网络组件
import torch.nn.functional as F  # 导入函数式接口，常用于激活函数等操作


class EMA(object):
    '''
    指数移动平均（Exponential Moving Average，EMA）是一种用于平滑模型参数更新的技术。
    它通过对过去的参数更新进行加权平均，使得模型参数在训练过程中更加稳定和可靠。
    具体来说，EMA通过对当前模型参数和历史EMA参数进行线性插值来更新EMA参数。
    这种方法可以有效减少模型参数的波动，使得模型在训练过程中更加稳定。
    公式：EMA_t = beta * EMA_{t-1} + (1 - beta) * theta_t
    其中，EMA_t 是第 t 步的EMA参数，EMA_{t-1} 是第 t-1 步的EMA参数，theta_t 是第 t 步的模型参数，beta 是衰减因子。
    衰减因子 beta 控制了EMA参数的更新速度，通常接近1。
    当 beta 接近1时，EMA参数的更新速度较慢，模型参数的变化对EMA参数的影响较小。
    当 beta 接近0时，EMA参数的更新速度较快，模型参数的变化对EMA参数的影响较大。
    '''
    def __init__(self, beta):
        super().__init__()
        self.beta = beta  # 指数移动平均的衰减系数，通常接近1
        self.step = 0  # 记录更新步数，方便控制何时开始EMA更新 


    # 1.
    def step_ema(self, ema_model, model, step_start_ema=2000):
        # 控制EMA更新的起始步数
        if self.step < step_start_ema:
            self.reset_parameters(ema_model, model)  # 起始阶段直接同步参数，避免EMA参数未初始化
            self.step += 1 # 同时步数累加
            return

        # 否则就是超过了起始步数
        self.update_model_average(ema_model, model)  # 超过起始步数后，执行EMA更新
        self.step += 1  # 更新步数计数器

    # 2.
    def reset_parameters(self, ema_model, model):
        # 将EMA模型参数重置为当前模型参数的状态字典，直接同步参数
        ema_model.load_state_dict(model.state_dict())

    # 3.
    def update_model_average(self, ma_model, current_model):
        # 遍历当前模型和EMA模型的参数，逐个进行指数移动平均更新
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data  # 获取旧参数和当前参数的张量数据
            ma_params.data = self.update_average(old_weight, up_weight)  # 更新EMA模型参数

    # 4.
    def update_average(self, old, new):
        # 计算指数移动平均值：old * beta + new * (1 - beta)
        if old is None:
            return new  # 如果旧参数为空，直接返回新参数
        return old * self.beta + (1 - self.beta) * new  # EMA更新公式，对应上述文档解释中的公式


class SelfAttention(nn.Module):
    '''
    自注意力机制的代码实现过程
    自注意力机制是一种用于序列数据处理的神经网络模块，它能够捕捉输入序列中不同位置之间的依赖关系。
    具体来说，自注意力机制通过计算输入序列中每个位置的加权平均值来生成输出序列。
    这个加权平均值是通过对输入序列中的每个位置计算一个注意力分数，然后对这些分数进行归一化和加权得到的。
    注意力分数的计算通常使用一个线性变换和一个softmax函数来实现。
    具体来说，对于输入序列中的每个位置 i，计算一个注意力分数向量 q_i，它是通过对输入序列中的每个位置 j 计算一个注意力分数 q_ij，然后对这些分数进行归一化和加权得到的。
    '''
    def __init__(self, channels, size):
        super(SelfAttention, self).__init__()
        self.channels = channels  # 输入通道数
        self.size = size  # 特征图大小（宽高相同，假设为size x size）
        self.mha = nn.MultiheadAttention(channels, 4, batch_first=True)  # 多头自注意力机制，头数为4，输入以batch为第一维
        # 注意：这里只是借助pytorch的简易实现，实际在应用注意力机制的过程中我们都是自己实现的，而不是直接使用nn.MultiheadAttention
        self.ln = nn.LayerNorm([channels])  # 层归一化，作用于通道维度
        # 前馈神经网络部分，用于进一步变换注意力输出
        self.ff_self = nn.Sequential(
            nn.LayerNorm([channels]),  # 层归一化
            nn.Linear(channels, channels),  # 线性映射
            nn.GELU(),  # 激活函数
            nn.Linear(channels, channels),  # 线性映射回原通道数
        )

    def forward(self, x):
        # 输入x形状为(batch_size, channels, size, size)
        x = x.view(-1, self.channels, self.size * self.size).swapaxes(1, 2) # view方法将(batch_size, channels, size, size)转换为(batch_size, size*size, channels)
        # swapaxes方法将通道维度和特征图大小维度进行交换
        # 调整为(batch_size, size*size, channels)，方便多头注意力计算
        x_ln = self.ln(x)  # 对输入进行层归一化
        # 这里进行的是前置层归一化
        attention_value, _ = self.mha(x_ln, x_ln, x_ln)  # 计算自注意力
        attention_value = attention_value + x  # 残差连接，将注意力输出与输入相加
        attention_value = self.ff_self(attention_value) + attention_value  # 前馈网络+残差连接
        # 恢复为原始形状(batch_size, channels, size, size) - swapaxes方法将通道维度和特征图大小维度进行交换，再进行维度重构
        return attention_value.swapaxes(2, 1).view(-1, self.channels, self.size, self.size)


class DoubleConv(nn.Module):
    '''
    双卷积块，包含两个卷积层、组归一化和激活
    '''
    def __init__(self, in_channels, out_channels, mid_channels=None, residual=False):
        super().__init__()
        self.residual = residual  # 是否启用残差连接
        if not mid_channels:
            mid_channels = out_channels  # 如果中间通道未指定，则与输出通道相同
        # 双卷积块结构，包含两个卷积层、组归一化和激活
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),  # 第一个卷积层，3x3卷积，无偏置，padding=1保持尺寸
            nn.GroupNorm(1, mid_channels),  # 组归一化，组数为1即相当于LayerNorm
            nn.GELU(),  # GELU激活函数
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),  # 第二个卷积层
            nn.GroupNorm(1, out_channels),  # 组归一化
        )

    def forward(self, x):
        if self.residual:
            # 如果启用残差连接，输入和经过双卷积的结果相加后再经过GELU激活
            return F.gelu(x + self.double_conv(x))
        else:
            # 否则直接输出双卷积结果
            return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels, emb_dim=256):
        super().__init__()
        # 下采样模块：先最大池化，再做两次双卷积
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),  # 2x2最大池化，尺寸缩小一半
            DoubleConv(in_channels, in_channels, residual=True),  # 保持通道数，残差双卷积
            DoubleConv(in_channels, out_channels),  # 通道数从in_channels变为out_channels
        )

        # 时间嵌入层，作用是将时间步长信息映射到特征通道维度
        self.emb_layer = nn.Sequential(
            nn.SiLU(),  # SiLU激活函数（Swish的一种）
            nn.Linear(emb_dim, out_channels),  # 线性映射，将时间维度映射到out_channels维度
        )

    def forward(self, x, t):
        x = self.maxpool_conv(x)  # 执行下采样和卷积操作
        # 将时间嵌入扩展到特征图尺寸，方便与特征图相加
        emb = self.emb_layer(t)[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])
        return x + emb  # 时间嵌入与特征图相加，实现条件控制


class Up(nn.Module):
    '''
    上采样模块，包含上采样和双卷积
    上采样模块的作用是将输入的特征图尺寸放大，通常是通过双线性插值或转置卷积实现的。
    然后，将上采样后的特征图与跳跃连接的特征图拼接，再进行双卷积操作。
    这样可以实现特征的跨层信息传递，增强模型的表达能力。
    '''
    def __init__(self, in_channels, out_channels, emb_dim=256):
        super().__init__()

        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)  # 双线性上采样，尺寸扩大2倍
        self.conv = nn.Sequential(
            DoubleConv(in_channels, in_channels, residual=True),  # 残差双卷积，保持输入通道数
            DoubleConv(in_channels, out_channels, in_channels // 2),  # 第二个双卷积，中间通道数为输入通道的一半
        )

        # 时间嵌入层，同Down模块
        self.emb_layer = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_dim, out_channels),
        )

    def forward(self, x, skip_x, t):
        x = self.up(x)  # 对输入进行上采样，放大空间尺寸
        x = torch.cat([skip_x, x], dim=1)  # 与跳跃连接的特征在通道维度拼接
        x = self.conv(x)  # 拼接后进行卷积融合
        # 时间嵌入映射扩展并与特征图相加，实现条件信息注入
        emb = self.emb_layer(t)[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])
        return x + emb


class UNet_conditional(nn.Module):
    def __init__(self, c_in=3, c_out=3, time_dim=256, num_classes=None, device="cuda"):
        super().__init__()
        self.device = device  # 设备信息
        self.time_dim = time_dim  # 时间编码维度

        self.inc = DoubleConv(c_in, 64)  # 初始卷积层
        self.down1 = Down(64, 128)  # 下采样1
        self.sa1 = SelfAttention(128, 32)  # 自注意力1
        self.down2 = Down(128, 256)  # 下采样2
        self.sa2 = SelfAttention(256, 16)  # 自注意力2
        self.down3 = Down(256, 256)  # 下采样3
        self.sa3 = SelfAttention(256, 8)  # 自注意力3

        # 底部卷积块
        self.bot1 = DoubleConv(256, 512)
        self.bot2 = DoubleConv(512, 512)
        self.bot3 = DoubleConv(512, 256)

        # 上采样块和自注意力
        self.up1 = Up(512, 128)
        self.sa4 = SelfAttention(128, 16)
        self.up2 = Up(256, 64)
        self.sa5 = SelfAttention(64, 32)
        self.up3 = Up(128, 64)
        self.sa6 = SelfAttention(64, 64)

        self.outc = nn.Conv2d(64, c_out, kernel_size=1)  # 输出卷积

        if num_classes is not None:
            # 如果有类别条件，定义类别嵌入层，将类别索引映射为时间维度编码
            self.label_emb = nn.Embedding(num_classes, time_dim)

    def pos_encoding(self, t, channels):
        # 计算频率倒数（频率随维度增加指数衰减）
        inv_freq = 1.0 / (
                10000 ** (torch.arange(0, channels, 2, device=self.device).float() / channels)
        )

        # 生成正弦编码部分（偶数位置）
        pos_enc_a = torch.sin(t.repeat(1, channels // 2) * inv_freq)

        # 生成余弦编码部分（奇数位置）
        pos_enc_b = torch.cos(t.repeat(1, channels // 2) * inv_freq)

        # 拼接正弦和余弦部分形成完整的位置编码
        pos_enc = torch.cat([pos_enc_a, pos_enc_b], dim=-1)
        return pos_enc

    def forward(self, x, t, y):
        t = t.unsqueeze(-1).type(torch.float)  # 扩展时间维度并转为float
        t = self.pos_encoding(t, self.time_dim)  # 计算时间编码

        if y is not None:
            t += self.label_emb(y)  # 如果类别标签存在，将类别嵌入加到时间编码上，实现条件控制

        x1 = self.inc(x)  # 初始卷积
        x2 = self.down1(x1, t)  # 下采样1
        x2 = self.sa1(x2)  # 自注意力1
        x3 = self.down2(x2, t)  # 下采样2
        x3 = self.sa2(x3)  # 自注意力2
        x4 = self.down3(x3, t)  # 下采样3
        x4 = self.sa3(x4)  # 自注意力3

        x4 = self.bot1(x4)  # 底部卷积块
        x4 = self.bot2(x4)
        x4 = self.bot3(x4)

        x = self.up1(x4, x3, t)  # 上采样1
        x = self.sa4(x)  # 自注意力4
        x = self.up2(x, x2, t)  # 上采样2
        x = self.sa5(x)  # 自注意力5
        x = self.up3(x, x1, t)  # 上采样3
        x = self.sa6(x)  # 自注意力6
        output = self.outc(x)  # 输出卷积层
        return output


if __name__ == '__main__':
    # 创建UNet条件模型实例，类别数为10，运行设备为CPU
    net = UNet_conditional(num_classes=10, device="cpu")
    print(sum([p.numel() for p in net.parameters()]))  # 打印模型总参数数量
    x = torch.randn(3, 3, 64, 64)  # 随机生成3张3通道64x64的输入张量
    t = x.new_tensor([500] * x.shape[0]).long()  # 创建时间步张量，所有样本时间步均为500
    y = x.new_tensor([1] * x.shape[0]).long()  # 创建类别标签张量，所有样本类别均为1
    print(net(x, t, y).shape)  # 执行模型前向传播，打印输出形状
