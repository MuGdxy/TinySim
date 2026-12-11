# TinySim — 面向 Agent 时代的抽象层次物理仿真教程

> **在 Agent 时代，繁琐的符号展开、叉积化简和样板代码推导已经可以交给 AI；人类真正该掌握的，是物理仿真的高层次抽象结构、建模边界与系统架构选择。**
>
> **TinySim** 不走传统理论力学“先背十几个假想力与推导技巧、再堆砌上百页公式”的老路。
> 我们只用**最基础的微积分与线性代数**，把所有刚体、铰链体、MinCoo/MaxCoo、闭环约束乃至柔体与多物理耦合，统一收束到同一个极简抽象接口：

```math
\mathcal{S} = \big(\Omega_0,\quad x = x(q; X),\quad c(q) = 0\big), \qquad q^{n+1} = \arg\min_{q} \frac{1}{2\tilde{h}^2}\int_{\Omega_0}\|x(q; X) - \tilde{x}(X)\|^2 dm(X) + U(x)
```

---

## 🎯 核心理念

1. **抽象优先，细节下沉**：主教程只讲高层次结构与核心概念，跳过令人劝退的内部叉积与惯量展开；需要拆解黑盒时，再点击进入独立的**细节子页面**。
2. **纯 3D、零多余概念**：不从 2D 绕弯，不引入“科氏力 / 离心力”等噪声名词，一切从 $x = x(q; X)$ 的前推（Pushforward）与拉回（Pullback）自然生长。
3. **浏览器即实验室（100% 离线可用）**：全部交互式 3D 物理仿真均直接运行在浏览器本地，内置本地 KaTeX 渲染，零外网依赖。

---

## 🗺️ 学习路线（持续迭代中）

| 模块 | 主题 | 核心抽象与解决的问题 | 在线交互教程 | 状态 |
|---|---|---|---|---|
| **Step 01** | **以 $x = x(q; X)$ 为核心的统一力学抽象** | Rest Shape $\Omega_0$、两层抽象边界、单刚体原子块、铰链体映射复合、$M(q)=J^T W J$ 耦合热力图、**MinCoo vs MaxCoo** 实时同屏实测、闭环混合范式与大一统全景表 | [在线阅读](https://mugdxy.github.io/TinySim/01-q-to-x-mechanics/)（[`docs/01-q-to-x-mechanics/`](docs/01-q-to-x-mechanics/index.html)） | ✅ 已上线 |
| ↳ **子页 1.1** | **Rest Shape 与双射假设的物理边界** | 机械臂初始重合能否找到唯一 $X$（不交并平移摊开）？$X \leftrightarrow x$ 双射为何是经典介质力学假设？穿透困境与量子世界边界 | [在线阅读](https://mugdxy.github.io/TinySim/01-q-to-x-mechanics/rest-shape/)（[`rest-shape/`](docs/01-q-to-x-mechanics/rest-shape/index.html)） | ✅ 已上线 |
| ↳ **子页 1.2** | **拆开单刚体黑盒：$x(q; X) = p + R X$** | 第一性视角（目标→缺什么→怎么做），跳过手推：定义 $6$ 维编码与局部保距更新，内置在线 **SymPy** 自动生成 $J$、$\dot{J}\dot{q}$、$I_w$ 与离散 Projected Newton 精确 $H_{\text{geo}}$，配 RK4 vs BDF2 太空翻转 | [在线阅读](https://mugdxy.github.io/TinySim/01-q-to-x-mechanics/single-rigid-body/)（[`single-rigid-body/`](docs/01-q-to-x-mechanics/single-rigid-body/index.html)） | ✅ 已上线 |
| ↳ **子页 1.3** | **铰链体：4 种基本副与积木组合** | 自由副 / 固定副 / 转动副 / 移动副串联出复杂关节；**移动副 + 转动副**只写 2 行 $x(q)$ 并用内置在线 **SymPy** 自动生成动力学；4 种 3D 机器人积木工坊与 8 维浮基太空机器人 | [在线阅读](https://mugdxy.github.io/TinySim/01-q-to-x-mechanics/articulated-body/)（[`articulated-body/`](docs/01-q-to-x-mechanics/articulated-body/index.html)） | ✅ 已上线 |
| **Step 02** | **时间积分与优化视角：RK4 vs BDF1 / BDF2 vs MuJoCo** | 连续时间 ODE 与离散时间欧式优化对比、冻结 $M(q^n)$ 凸 QP 与全非线性隐式牛顿、大步长稳定性与能量阻尼 | — | 🔜 规划中 |
| **Step 03** | **接触、摩擦与双射维护（惩罚/EPA vs IPC Barrier + CCD）** | 如何在不破坏 $X \leftrightarrow x$ 双射的前提下求解刚性碰撞与库仑摩擦锥 | — | 🔜 规划中 |
| **Step 04** | **从刚体到柔体与多物理统一耦合** | 令 $x(q; X) = \sum_a N_a(X) q_a$（FEM/布料）与神经降维映射 $x_\theta(q; X)$，在同一个欧式空间里自动耦合 | — | 🔜 规划中 |

---

## 🚀 快速开始

### 1. 直接在线阅读（GitHub Pages）

- 🌐 **TinySim 总入口**：[https://mugdxy.github.io/TinySim/](https://mugdxy.github.io/TinySim/)
- 🧭 **Step 01 · 统一力学抽象主教程**：[https://mugdxy.github.io/TinySim/01-q-to-x-mechanics/](https://mugdxy.github.io/TinySim/01-q-to-x-mechanics/)
  - 🔎 [子页 1.1 · Rest Shape 与双射假设](https://mugdxy.github.io/TinySim/01-q-to-x-mechanics/rest-shape/)
  - 🧊 [子页 1.2 · 纯单刚体 $x(q; X)$ 内部细节](https://mugdxy.github.io/TinySim/01-q-to-x-mechanics/single-rigid-body/)
  - 🦾 [子页 1.3 · 铰链体 4 种基本副与组合剖析](https://mugdxy.github.io/TinySim/01-q-to-x-mechanics/articulated-body/)

### 2. 本地离线启动

```bash
python -m http.server 8000 --directory docs
```

然后在浏览器打开 `http://127.0.0.1:8000/` 即可完整离线浏览与交互。

---

## 📁 仓库结构

```text
TinySim/
├── README.md
├── scripts/
│   └── derive_with_sympy.py              # 本地可运行的 SymPy 全量自动求导验证脚本
└── docs/                                 # GitHub Pages 静态站点目录
    ├── .nojekyll
    ├── index.html                        # TinySim 首页与学习路线图
    ├── vendor/
    │   ├── katex/                        # 本地 KaTeX 0.16.11（离线公式渲染）
    │   └── prism/                        # 本地 Prism.js 1.29.0（离线 Python 语法高亮）
    └── 01-q-to-x-mechanics/              # Step 01：x = x(q; X) 统一力学抽象
        ├── index.html                    # 主教程（纯抽象，7 章 + 6 个 3D 交互）
        ├── style.css                     # 统一视觉样式
        ├── app.js                        # 主教程 3D 交互引擎
        ├── sympy-runner.js               # 懒加载浏览器 SymPy (Pyodide) 交互运行器
        ├── rest-shape/                   # 子页 1.1：Rest Shape 与双射假设
        ├── single-rigid-body/            # 子页 1.2：单刚体编码、离散 Hessian 与在线 SymPy
        └── articulated-body/             # 子页 1.3：铰链体 4 副组合与在线 SymPy
```

---

## 🔗 姊妹项目

- [MuGdxy/TinyLM](https://github.com/MuGdxy/TinyLM) — 从具体到抽象的大语言模型（LLM）最直观入门路径
