"""Week 1 Step 2：PyTorch 张量与自动求导的最小练习。

运行方式：
    source .venv/bin/activate
    python week01/step02_autograd.py

目标：
    1. 看清 Tensor 在 MPS 上的样子；
    2. 看清 requires_grad=True 后，loss.backward() 会把梯度写进 .grad；
    3. 看清梯度会累加，所以训练循环里必须清零。
"""

import torch  # 导入 PyTorch 主库


def main() -> None:
    """依次做三个小实验：张量运算、自动求导、梯度累加。"""
    device = "mps" if torch.backends.mps.is_available() else "cpu"  # MPS 可用就用 Apple GPU，否则退回 CPU
    print("device:", device)  # 打印这次实际使用的计算设备

    x = torch.tensor([1.0, 2.0, 3.0], device=device)  # 在目标设备上创建一维张量 [1,2,3]
    print("x:", x)  # 打印张量的值；输出里也会带设备信息
    print("x shape/dtype:", tuple(x.shape), x.dtype)  # 打印形状 (3,) 和数据类型 float32
    print("x * 2 + 1:", x * 2 + 1)  # 张量逐元素运算，结果应为 [3,5,7]

    # 1) loss = sum(w * x)：先想一想 w.grad 应该是什么，再运行。
    w = torch.tensor([0.5, -1.0, 2.0], device=device, requires_grad=True)  # 创建可求导的权重张量 w
    data = torch.tensor([1.0, 2.0, 3.0], device=device)  # 创建输入数据张量 data
    loss = (w * data).sum()  # 逐元素相乘后求和，得到标量 loss
    print("loss before backward:", loss.item())  # 打印 loss 的 Python 数值（4.5）
    loss.backward()  # 从 loss 反向传播，计算每个可求导张量的梯度
    print("w.grad:", w.grad.cpu().tolist())  # 把 w.grad 从 MPS 拷回 CPU 再转列表打印

    # 2) 链式法则：y = sum(z^2)，所以 dy/dz = 2z。
    z = torch.tensor([1.0, 2.0, 3.0], device=device, requires_grad=True)  # 创建另一个可求导张量 z
    out = (z ** 2).sum()  # 对 z 逐元素平方后求和，得到标量 out
    out.backward()  # 反向传播，计算 out 对 z 的梯度
    print("z.grad:", z.grad.cpu().tolist())  # 打印 z.grad，应该是 [2,4,6]

    # 3) 梯度会累加：同一个 w2 连续 backward 两次，中间不清零。
    w2 = torch.tensor([1.0, 2.0], device=device, requires_grad=True)  # 创建可求导张量 w2
    d2 = torch.tensor([1.0, 1.0], device=device)  # 创建乘数张量 d2
    (w2 * d2).sum().backward()  # 第一次反向传播：w2.grad 变成 [1,1]
    (w2 * d2).sum().backward()  # 第二次反向传播：梯度累加到 [2,2]
    print("after two backwards w2.grad:", w2.grad.cpu().tolist())  # 打印累加后的梯度


if __name__ == "__main__":  # 直接运行本文件时才执行；被 import 时不执行
    main()  # 调用入口函数，运行三个小实验
