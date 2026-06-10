import os  # 操作系统接口，用于文件路径和目录操作
import copy  # 提供复制功能，用于深拷贝模型
import numpy as np  # 数值计算库，主要用于随机数和数组操作
import torch  # PyTorch深度学习框架核心库
import torch.nn as nn  # 神经网络模块，包含各种层和损失函数
from tqdm import tqdm  # 进度条显示库，用于训练过程的进度可视化
from torch import optim  # 优化器模块
from utils import *  # 自定义工具函数（假设包含数据加载、绘图等）
from UNet_conditional import UNet_conditional, EMA  # 自定义模型和EMA类
import logging  # 日志记录模块
from torch.utils.tensorboard import SummaryWriter  # TensorBoard日志写入工具

# 配置日志输出格式，显示时间、日志级别和信息，时间格式为小时:分钟:秒
logging.basicConfig(format="%(asctime)s - %(levelname)s: %(message)s", level=logging.INFO, datefmt="%I:%M:%S")


class Diffusion:
    def __init__(self, noise_steps=1000, beta_start=1e-4, beta_end=0.02, img_size=256, device="cuda"):
        # 初始化扩散模型的超参数和状态
        self.noise_steps = noise_steps  # 扩散过程的时间步数
        self.beta_start = beta_start  # beta噪声的初始值（最小）
        self.beta_end = beta_end  # beta噪声的终止值（最大）
        self.img_size = img_size  # 输入图像的尺寸，假设为正方形
        self.device = device  # 计算设备（CPU或GPU）

        # 生成噪声beta时间序列，并转到指定设备
        self.beta = self.prepare_noise_schedule().to(device)
        self.alpha = 1. - self.beta  # alpha序列，对应扩散过程中的信号保持率
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)  # alpha的累计乘积，表示从1到t的信号保留率
        # cumprod函数计算累乘，例如[1, 2, 3]的cumprod为[1, 2, 6]

    def prepare_noise_schedule(self):
        '''
        生成线性变化的beta噪声序列，长度为noise_steps
        返回张量，形状为 (noise_steps, )
        '''
        return torch.linspace(self.beta_start, self.beta_end, self.noise_steps)

    def sample_timesteps(self, n):
        '''
        随机采样n个时间步，范围从1到noise_steps-1
        输入:
            n: 批量大小，整数
        返回:
            t: 采样的时间步张量，形状 (n, )
        '''
        return torch.randint(low=1, high=self.noise_steps, size=(n, ))

    def noise_images(self, x, t):
        '''
        对输入图像添加噪声，模拟从x_0到x_t的过程
        输入:
            x: 原始图像，形状 (batch_size, 3, img_size, img_size)
            t: 时间步，张量，长度等于batch_size
        返回:
            noisy_images: 添加噪声后的图像，形状与x相同
            noise: 添加的高斯噪声，形状与x相同
        计算公式：
            noisy_images = sqrt(alpha_hat[t]) * x + sqrt(1 - alpha_hat[t]) * noise
        '''
        # 选取对应时间步t的alpha_hat开根号，扩展维度以匹配图像张量
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None, None, None]
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t])[:, None, None, None]
        z = torch.randn_like(x)  # 生成与x形状相同的标准正态噪声
        return sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * z, z  # 返回加噪声的图像和噪声本身

    def sample(self, model, n, labels, cfg_scale=3):
        '''
        根据训练好的模型进行采样，即反向去噪过程
        输入:
            model: UNet条件模型，nn.Module
            n: 采样图像数量，整数
            labels: 类别标签张量，形状 (n, )
            cfg_scale: 控制条件引导强度的系数，float，范围0~1
                       0表示无条件采样，1表示完全条件采样
        返回:
            x_0: 采样的干净图像，形状 (n, 3, img_size, img_size)，像素值范围[0, 255]
        采样公式参考DDPM论文，逐步从x_T反向推断到x_0
        '''
        logging.info(f"Sampling {n} new images....")  # 记录采样开始日志
        model.eval()  # 进入评估模式，关闭dropout和batchnorm训练行为
        with torch.no_grad():  # 禁用梯度计算，节省内存
            x = torch.randn((n, 3, self.img_size, self.img_size)).to(self.device)  # 从标准正态分布初始化随机噪声图像
            for i in tqdm(reversed(range(1, self.noise_steps)), position=0):  # 反向遍历时间步，从T到1
                t = (torch.ones(n) * i).long().to(self.device)  # 当前时间步张量
                predicted_noise = model(x, t, labels)  # 预测当前噪声成分
                # 条件引导机制，通过线性插值调整条件噪声预测强度
                if cfg_scale > 0:
                    uncond_predicted_noise = model(x, t, None)  # 无条件预测
                    predicted_noise = torch.lerp(uncond_predicted_noise, predicted_noise, cfg_scale)  # 插值调整
                alpha = self.alpha[t][:, None, None, None]  # 当前时间步的alpha值
                alpha_hat = self.alpha_hat[t][:, None, None, None]  # 当前时间步累计alpha
                beta = self.beta[t][:, None, None, None]  # 当前时间步beta值
                if i > 1:
                    noise = torch.randn_like(x)  # 非终止步添加随机噪声
                else:
                    noise = torch.zeros_like(x)  # 终止步不添加噪声
                # DDPM采样公式，计算x_{t-1}
                x = 1 / torch.sqrt(alpha) * (x - ((1 - alpha) / (torch.sqrt(1 - alpha_hat))) * predicted_noise) + torch.sqrt(beta) * noise
        model.train()  # 恢复训练模式
        # 将x裁剪到[-1, 1]，并归一化到[0, 1]
        x = (x.clamp(-1, 1) + 1) / 2
        x = (x * 255).type(torch.uint8)  # 转换为0~255的8位无符号整数图像格式
        return x


def train(args):
    '''
    扩散模型训练流程：
    对每个epoch和batch，随机采样时间步，对应添加噪声，
    让模型预测噪声，并计算均方误差损失进行优化
    '''
    setup_logging(args.run_name)  # 创建日志和模型保存文件夹
    device = args.device  # 获取设备信息
    dataloader = get_data(args)  # 加载数据集
    model = UNet_conditional(num_classes=args.num_classes).to(device)  # 初始化UNet条件模型
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)  # AdamW优化器
    mse = nn.MSELoss()  # 均方误差损失
    diffusion = Diffusion(noise_steps=20, img_size=args.image_size, device=device)  # 初始化扩散过程类
    logger = SummaryWriter(os.path.join("runs", args.run_name))  # TensorBoard日志记录器
    l = len(dataloader)  # 数据集批次数
    ema = EMA(0.995)  # 指数移动平均EMA，beta=0.995
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)  # 复制模型做EMA，设为评估模式且不更新梯度

    for epoch in range(args.epochs):
        logging.info(f"Starting epoch {epoch}/{args.epochs}:")  # 记录当前epoch
        pbar = tqdm(dataloader)  # 进度条显示
        for i, (images, labels) in enumerate(pbar):
            images = images.to(device)  # 迁移图像数据到设备
            labels = labels.to(device)  # 迁移标签到设备
            t = diffusion.sample_timesteps(images.shape[0]).to(device)  # 随机采样时间步
            x_t, noise = diffusion.noise_images(images, t)  # 对图像添加噪声，得到x_t和对应噪声
            if np.random.random() < 0.1:  # 10%的概率进行无条件扩散训练，标签置None
                labels = None
            predicted_noise = model(x_t, t, labels)  # 预测噪声
            loss = mse(noise, predicted_noise)  # 计算均方误差损失

            optimizer.zero_grad()  # 清空梯度
            loss.backward()  # 反向传播计算梯度
            optimizer.step()  # 参数更新
            ema.step_ema(ema_model, model)  # 更新EMA模型参数

            pbar.set_postfix(MSE=loss.item())  # 在进度条显示当前损失
            logger.add_scalar("MSE", loss.item(), global_step=epoch * l + i)  # 写入TensorBoard日志

        if epoch % 3 == 0:  # 每3个epoch保存一次模型和生成示例图片
            labels = torch.arange(10).long().to(device)  # 创建0-9的类别标签
            sampled_images = diffusion.sample(model, n=len(labels), labels=labels)  # 使用当前模型采样
            ema_sampled_images = diffusion.sample(ema_model, n=len(labels), labels=labels)  # 使用EMA模型采样
            # plot_images(sampled_images)  # 可选：显示采样图像
            save_images(sampled_images, os.path.join("results", args.run_name, f"{epoch}.jpg"), nrow=len(labels))  # 保存采样图像
            save_images(ema_sampled_images, os.path.join("results", args.run_name, f"{epoch}_ema.jpg"), nrow=len(labels))  # 保存EMA采样图
            torch.save(model.state_dict(), os.path.join("models", args.run_name, f"ckpt.pt"))  # 保存模型权重
            torch.save(ema_model.state_dict(), os.path.join("models", args.run_name, f"ema_ckpt.pt"))  # 保存EMA模型权重
            torch.save(optimizer.state_dict(), os.path.join("models", args.run_name, f"optim.pt"))  # 保存优化器状态


def launch():
    import argparse  # 命令行参数解析模块
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    args.run_name = "DDPM_conditional"  # 运行名称，用于结果和模型保存路径
    args.epochs = 3  # 训练轮数
    args.batch_size = 4  # 批大小
    args.image_size = 64  # 输入图像尺寸
    args.num_classes = 10  # 分类数
    args.dataset_path = "./Downloads/archive/cifar10-64/train"  # 当前数据集路径

    args.train = True  # 是否训练
    args.device = "cuda"  # 设备设置
    args.lr = 3e-4  # 学习率
    train(args)  # 启动训练流程


if __name__ == '__main__':
    # launch()  # 脚本入口，开始训练

    # 以下为测试示例代码，注释掉以避免训练时执行
    device = "cuda"
    model = UNet_conditional(num_classes=10).to(device)
    ckpt = torch.load("./models/DDPM_conditional/ckpt.pt")
    model.load_state_dict(ckpt)
    diffusion = Diffusion(img_size=64, device=device)
    n = 8
    y = torch.Tensor([6] * n).long().to(device)
    x = diffusion.sample(model, n, y, cfg_scale=0)
    plot_images(x)
