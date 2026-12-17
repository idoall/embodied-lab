# Week 1 · Step 2：张量与自动求导

## 目标

通过三个小实验理解：Tensor 如何计算、`requires_grad=True` 做什么、为什么梯度会累加。

## 运行

```bash
source .venv/bin/activate
python week01/step02_autograd.py
```

## 先预测，再运行

1. `w=[0.5,-1,2]`，`data=[1,2,3]`，`loss=(w*data).sum()`。`w.grad` 应该是多少？
2. `z=[1,2,3]`，`out=(z**2).sum()`。`z.grad` 应该是多少？
3. 同一个 `w2` 连续两次 `backward()`，不清零，`w2.grad` 为什么是 `[2,2]`？

## 自测

1. 不看注释，能解释 `loss.backward()` 做了什么吗？
2. 为什么训练循环里通常要写 `optimizer.zero_grad()`？
3. 如果 `w` 的 `requires_grad=False`，调用 `loss.backward()` 会怎样？

代码里有逐行中文注释，也有预期结果。先写下自己的答案，再对照运行结果。
