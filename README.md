# embodied-lab

**从 PyTorch 基础到具身智能工程：一条可以一步一步跟着做的中文开源学习路线。**

这是一个正在建设中的学习仓库，只用于学习与练习。我们把学习过程拆成一个个可以运行、可以验证的小步骤：每一步给出目标、代码、逐行中文注释、预期输出和自测问题；完成后再进入下一步。

> 状态：早期建设（Week 1 进行中）。当前示例先在 macOS / Apple Silicon 上验证。

## 为什么做这个仓库

- 不只列资料，而是给出可以照着做的步骤。
- 每段代码都有中文注释，能读懂“这一行在做什么”。
- 每个阶段都有可展示的产出：脚本、实验报告、仿真视频或评测结果。
- 希望其他有编程基础的新手，也能按同样的顺序走一遍。

## 你会学到什么

- PyTorch 基础：张量、自动求导、训练循环与评估
- 机器人基础与仿真：坐标变换、运动学、MuJoCo、ManiSkill
- 具身学习入门：LeRobot、ACT、VLA 概念
- 工程落地：ROS 2、机器人云平台、具身数据与评测
- 可选进阶：SmolVLA / OpenVLA 微调、Isaac Lab、sim2real

完整路线见 [ROADMAP.md](ROADMAP.md)。

## 适合谁

- 有 Python / 后端基础，想补 AI 和具身智能工程经验的开发者
- 想跟着做项目，而不是只收藏资料的人
- 愿意动手运行代码、记录实验结果的人

**前提**：会基本的 Python 和命令行操作。本仓库不教 Python 入门。

**说明**：这里提供的是学习路线、可运行示例和练习，不是一份完整课程。

## 怎么学

1. 从 [week01/README.md](week01/README.md) 开始，按顺序完成每个 Step。
2. 先读步骤，再运行代码，并记录自己的输出。
3. 先回答“先预测”的问题，再看运行结果。
4. 能解释每一步为什么这样做，再进入下一步。
5. 想记录自己的进度，可以复制 `progress.md` 为 `progress.local.md`（已加入 `.gitignore`）。

## 目录

- [ROADMAP.md](ROADMAP.md) — 24 周学习路线
- [week01/](week01/) — Week 1：环境、张量、自动求导、最小训练循环（进行中）
- [progress.md](progress.md) — 示例学习进度
- [scripts/check_env.py](scripts/check_env.py) — 环境检查
- [week01/step02_autograd.py](week01/step02_autograd.py) — 张量与自动求导练习
- [week01/step03_linear_regression.py](week01/step03_linear_regression.py) — 第一个最小训练循环

## 环境与平台

当前示例在 **macOS 26.3.2 + Apple Silicon + Python 3.12 + PyTorch 2.15** 上验证。Linux / Windows 也可以学习，但设备选择部分需要按自己的环境调整（CPU / CUDA）。所有命令默认在仓库根目录执行。

## 写作约定

- 示例代码要有模块说明、函数说明和逐行中文注释。
- 每个 Step 有目标、运行命令、预期输出和自测问题。
- 用可复现的命令和版本说明；不写无法验证的结论。
- 本仓库只保留通用的学习内容，不包含个人资料、账号或密钥。

## 贡献与反馈

欢迎提 Issue 或 PR：报错、补充练习、改清楚解释都可以。提交前请说明你用的系统和版本，并附上可复现的步骤。

## 参考资料

- [PyTorch 入门教程](https://pytorch.org/tutorials/beginner/basics/intro.html)
- [Datawhale：Dive into Embodied AI](https://datawhalechina.github.io/dive-into-embodied-ai/docs/overview/learning-path)
- [LeRobot 文档](https://huggingface.co/docs/lerobot/installation)
- [MuJoCo 文档](https://mujoco.readthedocs.io/en/stable/overview.html)
- [ROS 2 Jazzy 教程](https://docs.ros.org/en/jazzy/Tutorials.html)

## License

除非另有说明，本仓库的代码和文档均采用 [MIT License](LICENSE) 开源。