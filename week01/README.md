# Week 1 · Step 1：Python 3.12 环境 + 验证 PyTorch MPS

## 目标

用 `uv` 建一个独立的 Python 3.12 环境，并确认 PyTorch 能使用 Apple GPU（MPS）。不要用系统 Python。

## 运行

先进入本仓库根目录（即包含 `README.md` 的目录），再执行：

```bash
uv python install 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch torchvision
python scripts/check_env.py
```

## 预期输出

```text
Python: 3.12.x
Platform: macOS-...
sys.prefix: .../embodied-lab/.venv
PyTorch: 2.x.x
MPS built: True
MPS available: True
```

## 自测

1. `sys.prefix` 是否以 `embodied-lab/.venv` 结尾？
2. `MPS available` 是否为 `True`？
3. 如果 `MPS available` 是 `False`，你的系统是什么？Linux / Windows 需要按自己的环境选择 CPU 或 CUDA。

## 常见问题

- 如果提示找不到 `uv`：确认 `uv --version` 能运行，或重新安装 uv。
- 如果报错：记录系统、Python 版本、完整报错，再排查。

下一步：[Week 1 · Step 2：张量与自动求导](step02.md) → [Week 1 · Step 3：最小训练循环](step03.md)
