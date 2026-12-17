"""Week 1 Step 3：第一个最小训练循环——让 nn.Linear 学出 y = 3x + 2。

运行方式：
    source .venv/bin/activate
    python week01/step03_linear_regression.py

这个脚本只做一件事：
    给出 100 个带噪声的数据点，让模型反复调整权重 w 和偏置 b，
    使预测值 w*x+b 尽量接近真实值 y。
"""

import torch  # 导入 PyTorch 主库
from torch import nn  # 导入神经网络模块，nn.Linear 和 nn.MSELoss 在这里


def make_data(device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """生成 y = 3x + 2 的带噪数据：x 是 100x1 的输入，y 是 100x1 的标签。"""
    torch.manual_seed(42)  # 固定随机种子，保证每次运行得到相同的数据和初始权重
    x = torch.linspace(-1.0, 1.0, 100, device=device).unsqueeze(1)  # 在 [-1,1] 均匀取 100 个数，并变成 100x1 的列向量
    noise = 0.1 * torch.randn_like(x)  # 生成与 x 同形状的小噪声，让数据更接近真实情况
    y = 3.0 * x + 2.0 + noise  # 真实规律是 y = 3x + 2，再加上噪声
    return x, y  # 返回输入和标签


def main() -> None:
    """搭建模型，跑 500 轮训练，打印 loss 和学到的参数。"""
    device = "mps" if torch.backends.mps.is_available() else "cpu"  # 优先用 Apple GPU（MPS），不可用就退回 CPU
    print("device:", device)  # 打印本次使用的计算设备

    x, y = make_data(device)  # 生成训练数据，放在同一个计算设备上
    print("x shape:", tuple(x.shape), "y shape:", tuple(y.shape))  # 打印形状，应为 (100, 1)

    model = nn.Linear(1, 1).to(device)  # 一个输入、一个输出的线性层：y_pred = w*x + b
    loss_fn = nn.MSELoss()  # 均方误差损失：预测和标签差得越远，loss 越大
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)  # 随机梯度下降，用 0.1 的学习率更新 w 和 b

    print("before training:", round(model.weight.item(), 4), round(model.bias.item(), 4))  # 训练前随机初始化的 w 和 b

    for epoch in range(500):  # 训练 500 轮，每一轮都用全部 100 个样本
        pred = model(x)  # 前向传播：把 x 输入模型，得到预测值
        loss = loss_fn(pred, y)  # 用均方误差比较预测值和真实标签
        optimizer.zero_grad()  # 清空上一轮累积的梯度，防止梯度越加越大
        loss.backward()  # 反向传播：计算 loss 对 model 参数的梯度
        optimizer.step()  # 按梯度更新 w 和 b

        if epoch in (0, 1, 10, 50, 100, 200, 499):  # 只在这些轮次打印，避免输出刷屏
            print(f"epoch {epoch:3d}  loss {loss.item():.4f}")  # 打印轮次和当前 loss

    w = model.weight.item()  # 取出训练后的权重 w，转成 Python 数字
    b = model.bias.item()  # 取出训练后的偏置 b，转成 Python 数字
    print("learned:", "w =", round(w, 4), "b =", round(b, 4))  # 打印学到的参数，应该接近 w=3, b=2
    print("target:  w = 3      b = 2")  # 打印真实规律，方便对照


if __name__ == "__main__":  # 直接运行本文件时才执行；被 import 时不执行
    main()  # 调用入口函数
