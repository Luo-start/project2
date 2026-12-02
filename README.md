# Iris 分类器可视化

本项目使用 scikit-learn 自带的 Iris 数据集和 Matplotlib，完成逻辑回归、随机森林的二维决策区域比较，以及二分类逻辑回归的三维决策平面、概率点云和训练状态回放。全部图像采用 STIXGeneral 字体、240 dpi、统一浅色面板，并用颜色和标记形状同时编码类别。

## 原始任务索引

| 任务 | 原始页面 | 核心要求 | 本项目输出 |
| --- | --- | --- | --- |
| Task #1 | 43--49 | 比较至少两种分类器的二维决策区域和三类概率 | 4 张单模型图、`task1_comparison.png` |
| Task #2 | 50--52 | 绘制 \(P(\mathrm{virginica})=0.5\) 三维决策平面 | `boundary_3d.png` |
| Task #3 | 53 | 绘制固定 0--1 色标的三维概率视图 | `probability_3d.png` |
| Task #4 | 54--57 | 实现并解释一个有明确问题的扩展 | `learning_replay.png`、`learning_history.png` |

原始任务说明保存在 [Task-1.pdf](task-sources/Task-1.pdf)、[Task-2.pdf](task-sources/Task-2.pdf)、[Task-3.pdf](task-sources/Task-3.pdf) 和 [Task-4.pdf](task-sources/Task-4.pdf)。

## 处理流程

本项目不是神经网络，因此不应虚构“输入层、隐藏层、输出层”的架构图。下面的处理流程更符合实际代码结构：

```mermaid
flowchart LR
    A[Iris 150 个样本] --> B[Task 1: 分层 70/30 划分]
    B --> C[训练集 105 / 验证集 45]
    C --> D[StandardScaler]
    D --> E[逻辑回归]
    D --> F[随机森林]
    E --> G[二维区域与三类概率]
    F --> G
    A --> H[Task 2/3: 100 个非 setosa 样本]
    H --> I[三维二分类逻辑回归]
    I --> J[0.5 决策平面]
    I --> K[11×15×11 三维概率点云]
    A --> L[Task 4: 保存的 301 个训练状态]
    L --> M[Epoch 0/15/300 决策区域]
    L --> N[训练与验证准确率曲线]
```

## 快速运行

```bash
python -m pip install -r requirements.txt
python main.py --completed
```

`--completed` 会在仍有绘图函数抛出 `NotImplementedError` 时以非零状态退出。当前实现运行完成后应输出：

```text
logistic validation accuracy 0.9111111111111111
forest validation accuracy 0.9555555555555556
...
Unfinished plotting calls: 0
```

如果当前 PowerShell 找不到 `python`，可直接调用已安装的解释器。路径应按本机实际安装位置修改：

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe" main.py --completed
```

## 输出文件

| 文件 | 内容 |
| --- | --- |
| `outputs/logistic_regions.png` | 逻辑回归二维决策区域 |
| `outputs/logistic_probabilities.png` | 逻辑回归三类概率图 |
| `outputs/forest_regions.png` | 随机森林二维决策区域 |
| `outputs/forest_probabilities.png` | 随机森林三类概率图 |
| `outputs/task1_comparison.png` | 两种分类器的并列对比 |
| `outputs/boundary_3d.png` | \(P(\mathrm{virginica})=0.5\) 三维决策平面 |
| `outputs/probability_3d.png` | \(11\times15\times11\) 三维探针点云上的 \(P(\mathrm{virginica})\) |
| `outputs/learning_replay.png` | Epoch 0、15、300 的决策区域回放 |
| `outputs/learning_history.png` | 301 个 epoch 的训练与验证准确率 |

## 结果预览

### Task 1：二维分类器比较

![逻辑回归与随机森林的二维决策区域](outputs/task1_comparison.png)

### Task 2/3：三维决策平面与概率点云

<p align="center">
  <img src="outputs/boundary_3d.png" width="49%" alt="P(virginica)=0.5 三维决策平面">
  <img src="outputs/probability_3d.png" width="49%" alt="11×15×11 三维探针点云上的 P(virginica)">
</p>

### Task 4：训练过程回放

![Epoch 0、15、300 的决策区域回放](outputs/learning_replay.png)

![训练与验证准确率曲线](outputs/learning_history.png)

<details>
<summary>展开查看 Task 1 的 4 张单模型输出</summary>

### 逻辑回归

<p align="center">
  <img src="outputs/logistic_regions.png" width="49%" alt="逻辑回归二维决策区域">
  <img src="outputs/logistic_probabilities.png" width="49%" alt="逻辑回归三类概率图">
</p>

### 随机森林

<p align="center">
  <img src="outputs/forest_regions.png" width="49%" alt="随机森林二维决策区域">
  <img src="outputs/forest_probabilities.png" width="49%" alt="随机森林三类概率图">
</p>

</details>

## 实现说明

### Task 1：二维分类器比较

输入特征为花瓣长度 \(x_3\) 和花瓣宽度 \(x_4\)。`main.py` 使用固定随机种子 `42` 做分层 70/30 划分，得到 105 个训练样本和 45 个验证样本。`StandardScaler` 只在训练集上拟合，再用于验证集和二维探针网格。

逻辑回归和随机森林使用相同的数据划分、坐标范围和配色。背景颜色表示模型预测类别，圆点、三角和方框分别表示 setosa、versicolor 和 virginica。三物种概率图使用同一 `0--1` 颜色条。

### Task 2：三维决策平面

Task 2 和 Task 3 只保留 100 个非 setosa 样本，特征顺序为：

```text
[sepal width x2, petal length x3, petal width x4]
```

二分类逻辑回归使用原始厘米单位。拟合系数为 `[-0.60688849, 2.79496216, 2.43741470]`，截距为 `-15.98035819`。\(P(\mathrm{virginica})=0.5\) 的平面由

```text
-0.60688849*x2 + 2.79496216*x3 + 2.43741470*x4 - 15.98035819 = 0
```

解出 `x4` 后绘制为半透明灰色平面，并在同一三维坐标系中保留 versicolor 三角和 virginica 方框。

### Task 3：三维概率点云

Task 3 在三个特征的有效范围内构造 `11 × 15 × 11` 的规则网格，共 1815 个合成探针。模型对每个探针输出类别概率，图中颜色统一表示 \(P(\mathrm{virginica})\)，色标固定为 `0--1`。

全部探针以小尺寸、低透明度显示，用于保留三维空间中的整体概率结构。满足 `0.42 <= P(virginica) <= 0.58` 的探针单独加深并加上浅色描边，以突出决策边界附近的过渡带。真实 versicolor 和 virginica 样本使用更大的绿色三角与橙色方框，避免与合成探针混淆。

### Task 4：训练状态回放

`data/learning_states.npz` 中有 301 组权重和偏置，每组权重形状为 `(2, 3)`。状态接收标准化后的花瓣长度和花瓣宽度，`draw_frame()` 使用保存的 `(W, b)` 直接计算类别分数，不重新训练模型。

报告保留三个回放节点：

| Epoch | 训练准确率 | 验证准确率 |
| --- | ---: | ---: |
| 0 | 26.7% | 26.7% |
| 15 | 70.5% | 68.9% |
| 300 | 97.1% | 91.1% |

`learning_history.png` 标出验证准确率的 26.7%、68.9% 和 91.1%，用于说明决策区域变化与训练过程的关系。

## 验证结果

固定划分下两个二维分类器的验证结果如下。混淆矩阵的列为预测类别，行为真实类别，类别顺序均为 setosa、versicolor、virginica。

| 模型 | 正确/45 | 验证准确率 | 混淆矩阵 |
| --- | ---: | ---: | --- |
| 逻辑回归 | 41 | 91.1% | `[[15, 0, 0], [0, 14, 1], [0, 3, 12]]` |
| 随机森林 | 43 | 95.6% | `[[15, 0, 0], [0, 14, 1], [0, 1, 14]]` |

两种模型都正确分类全部 15 个 setosa。误差集中在 versicolor 与 virginica 的重叠区域；随机森林的折线边界更贴近局部训练样本，验证错误由 4 个降到 2 个。

## 文件结构

```text
.
├── main.py                 # 数据划分、模型训练、统一绘图和保存流程
├── tasks.py                # Task 1--4 的绘图函数
├── data/
│   ├── learning_states.npz
│   └── learning_history.csv
├── outputs/                # 9 张最终图片
├── task-sources/           # 原始任务说明
├── requirements.txt
├── report_complete.tex     # 可直接复制到 Overleaf 的完整报告
└── README.md
```

## 复现检查

1. 安装 `requirements.txt` 中的依赖。
2. 在项目根目录运行 `python main.py --completed`。
3. 确认终端最后一行是 `Unfinished plotting calls: 0`。
4. 检查 `outputs/` 中 9 张 PNG 的坐标轴、图例、色标和类别标记。

本仓库于 2026-12-02 使用 Python 3.13 完成一次完整运行，9 张图均成功生成。

## 提交说明

实验报告正文应少于 5 页，不包含封面；关键代码和结论需要突出显示，并保留清晰的主图。提交前将报告末尾的 GitHub 地址替换为实际仓库链接。当前项目已经完成全部绘图函数，原先 starter 中“有 6 个未实现调用”的说明不再适用。
