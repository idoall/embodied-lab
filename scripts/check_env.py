"""Week 1 Step 1：检查当前 Python 环境、PyTorch 版本和 Apple MPS 是否可用。

这个脚本不训练模型，只回答三个问题：
1. 我现在用的是哪个 Python 环境？
2. PyTorch 能不能导入、版本是多少？
3. Apple GPU（MPS）能不能创建张量并计算？
"""

import platform  # 标准库：读取操作系统和平台信息
import sys  # 标准库：读取当前 Python 解释器的版本和虚拟环境路径


def main() -> None:
    """运行全部环境检查，并在检查失败时以非零状态码退出。"""
    print("Python:", sys.version.split()[0])  # 打印 Python 版本，如 3.12.13
    print("Platform:", platform.platform())  # 打印操作系统和架构，如 macOS-arm64
    print("sys.prefix:", sys.prefix)  # 打印当前虚拟环境路径，确认是 embodied-lab/.venv

    try:  # 尝试导入 PyTorch；没安装时会抛出异常
        import torch  # 导入 PyTorch，后续用它检查版本和 MPS
    except Exception as exc:  # noqa: BLE001  # 捕获导入失败（包括 ModuleNotFoundError）
        print("torch import failed:", repr(exc))  # 打印原始异常，便于排查
        raise SystemExit(1)  # 以状态码 1 退出，表示环境检查失败

    print("PyTorch:", torch.__version__)  # 打印 PyTorch 版本
    print("MPS built:", torch.backends.mps.is_built())  # 这个 PyTorch 构建是否包含 MPS 支持
    print("MPS available:", torch.backends.mps.is_available())  # 当前机器现在能不能用 MPS

    if torch.backends.mps.is_available():  # 只有 MPS 可用时才做 GPU 张量测试
        x = torch.randn(2, 2, device="mps")  # 在 Apple GPU 上创建 2x2 随机张量
        print("MPS tensor:", x.cpu().tolist())  # 把张量拷回 CPU 并转成列表，便于打印


if __name__ == "__main__":  # 直接运行本文件时才执行；被 import 时不执行
    main()  # 调用入口函数，开始检查
