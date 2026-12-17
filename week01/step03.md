# Week 1 · Step 3：第一个最小训练循环

## 目标

用 `nn.Linear` 拟合真实规律 `y = 3x + 2` 的带噪数据，理解训练循环里的五个动作。

## 运行

```bash
source .venv/bin/activate
python week01/step03_linear_regression.py
```

## 先看这五个动作

```python
pred = model(x)             # 前向传播
loss = loss_fn(pred, y)    # 计算损失
optimizer.zero_grad()      # 清空旧梯度
loss.backward()            # 反向传播，算出梯度
optimizer.step()           # 按梯度更新参数
```

## 预期

- `loss` 随训练轮次下降
- 训练后的 `w` 接近 3，`b` 接近 2
- `epoch` 是训练轮次；每一轮都把 100 个样本用一遍

## 自测题

1. 为什么训练循环里一定要调用 `optimizer.zero_grad()`？
2. 如果去掉 `loss.backward()`，`optimizer.step()` 还能更新参数吗？
3. 为什么训练后学到的 `w`、`b` 不会刚好等于 3 和 2？

代码里有逐行中文注释。先读代码，再运行并观察输出。
