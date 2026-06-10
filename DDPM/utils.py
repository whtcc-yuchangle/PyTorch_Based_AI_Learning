import os  # 导入操作系统模块，用于文件和目录操作
import torch  # 导入PyTorch库，支持深度学习张量计算
import torchvision  # 导入Torchvision，包含常用图像数据集和变换工具
from PIL import Image  # 导入PIL库中的Image模块，用于图像处理和保存
from matplotlib import pyplot as plt  # 导入matplotlib库中的pyplot模块，用于绘图显示
from torch.utils.data import DataLoader  # 导入DataLoader，用于数据批量加载和迭代


def plot_images(images):
    # 创建一个绘图窗口，大小为32x32英寸，保证显示清晰
    plt.figure(figsize=(32, 32))
    # 将输入的图像张量在宽度方向拼接成一行，再在高度方向拼接成整体大图
    # 先将images移动到CPU端，防止显存泄漏
    # images是(batch_size, channels, height, width)
    # 通过两次torch.cat实现将所有图片拼成一张大图
    plt.imshow(
        torch.cat([
            torch.cat([i for i in images.cpu()], dim=-1),  # 将所有图片在宽度(dim=-1)方向拼接
        ], dim=-2)  # 再在高度(dim=-2)方向拼接
        .permute(1, 2, 0)  # 调整维度顺序，从(C, H, W)变为(H, W, C)，符合plt.imshow格式
        .cpu()
    )
    plt.show()  # 显示拼接后的大图


def save_images(images, path, **kwargs):
    # 使用torchvision的make_grid函数，将多张图片拼成网格图，kwargs可以传入如nrow、padding等参数
    grid = torchvision.utils.make_grid(images, **kwargs)
    # 将grid的维度从(C, H, W)转换为(H, W, C)，并移动到CPU，再转成numpy数组，方便PIL处理
    ndarr = grid.permute(1, 2, 0).to('cpu').numpy()
    im = Image.fromarray(ndarr)  # 使用PIL将numpy数组转成图片对象
    im.save(path)  # 保存图片到指定路径


def get_data(args):
    # 定义数据预处理变换，包含图像缩放、随机裁剪、转换为Tensor和归一化
    transforms = torchvision.transforms.Compose([
        torchvision.transforms.Resize(80),  # 先缩放图片到80x80，注释中提到大概是image_size加四分之一倍
        torchvision.transforms.RandomResizedCrop(args.image_size, scale=(0.8, 1.0)),  # 随机裁剪，裁剪后大小为args.image_size，裁剪比例在80%到100%之间
        torchvision.transforms.ToTensor(),  # 转换为Tensor，值范围0~1
        torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # 标准化，使数据均值为0，方差为1，三个通道独立归一化
    ])
    # 这里注释掉了自定义数据集ImageFolder的加载方式
    # dataset = torchvision.datasets.ImageFolder(args.dataset_path, transform=transforms)
    # 加载CIFAR10数据集，根据args.train决定加载训练集或测试集，自动下载，应用定义的transform
    dataset = torchvision.datasets.CIFAR10(root=args.dataset_path, train=args.train, transform=transforms, download=True)
    # 使用DataLoader进行批量加载，batch_size来自参数，shuffle设置为True随机打乱数据
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    return dataloader  # 返回加载好的DataLoader对象


def setup_logging(run_name):
    # 创建用于保存模型参数的文件夹models，若已存在则忽略错误
    os.makedirs("models", exist_ok=True)
    # 创建用于保存运行结果的文件夹results，若已存在则忽略错误
    os.makedirs("results", exist_ok=True)
    # 在models文件夹下为本次运行创建一个子文件夹，名字为run_name
    os.makedirs(os.path.join("models", run_name), exist_ok=True)
    # 在results文件夹下为本次运行创建一个子文件夹，名字为run_name
    os.makedirs(os.path.join("results", run_name), exist_ok=True)
