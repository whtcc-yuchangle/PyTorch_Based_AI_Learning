# PyTorch 深度学习学习工程

这是一个基于 PyTorch 深度学习框架的 AI 模型学习工程，包含机器学习和深度学习的基本知识、原理、算法实现及案例分析。

## 📁 项目结构

```
PyTorch_Based_AI_Learning/
├── 01th_basic_logic_regression_model.ipynb  # 逻辑回归模型实现
├── 01th_逻辑回归模型详解.md                   # 逻辑回归详细说明文档
├── 02th_basic_MLP_model.ipynb               # 多层感知机（MLP）模型实现
├── 02th_MLP模型详解.md                       # MLP 详细说明文档
├── 03th_basic_MNIST_with_different_Optimizer.ipynb  # 优化器对比实验
├── 03th_MNIST优化器对比实验详解.md                   # 优化器对比说明文档
└── README.md                                 # 项目说明文档
```

## 🛠️ 环境要求

- Python 3.8+
- PyTorch 2.0+
- NumPy
- Jupyter Notebook

## 📖 学习内容

### 逻辑回归 (Logistic Regression)
- 二分类问题的经典算法
- 手动实现前向传播、损失函数、反向传播
- 梯度下降优化

### 多层感知机 (MLP - Multi-Layer Perceptron)
- 深度神经网络基础架构
- 使用 PyTorch nn.Module 构建模型
- SGD 优化器与 BCELoss 损失函数
- One-Hot 编码与多分类输出
- GPU 加速训练

### 优化器对比实验 (Optimizer Comparison)
- SGD、SGD with Momentum、Adagrad 对比
- MNIST 手写数字数据集
- 数据增强技术（旋转、裁剪）
- 损失曲线可视化

## 🚀 使用方法

### 运行 Jupyter Notebook

```bash
cd PyTorch_Based_AI_Learning
jupyter notebook
```

然后在浏览器中打开对应的 `.ipynb` 文件即可运行。

### 查看说明文档

使用支持 Markdown 的编辑器打开对应的 `.md` 文件查看详细的原理说明。

## 📚 学习路径

| 序号 | 内容 | 实现文件 | 说明文档 |
| :--- | :--- | :--- | :--- |
| 01 | 逻辑回归 | `01th_basic_logic_regression_model.ipynb` | `01th_逻辑回归模型详解.md` |
| 02 | 多层感知机 (MLP) | `02th_basic_MLP_model.ipynb` | `02th_MLP模型详解.md` |
| 03 | 优化器对比实验 | `03th_basic_MNIST_with_different_Optimizer.ipynb` | `03th_MNIST优化器对比实验详解.md` |

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

本项目仅供学习使用。

---

**项目开发说明**

本项目工程由 Trae AI 协助开发完成。