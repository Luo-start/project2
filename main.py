"""运行 Iris 数据与模型管线，并生成 Task 1–4 的全部可视化结果。"""

from pathlib import Path
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from tasks import (
    draw_frame,
    plot_boundary_3d,
    plot_probabilities,
    plot_probability_3d,
    plot_regions,
    plot_regions_comparison,
)


def _create_plot(kind):
    """根据任务类型创建尺寸一致、留白合理的画布。"""
    if kind == "panels":
        fig, ax = plt.subplots(
            1,
            3,
            figsize=(13.4, 4.45),
            layout="constrained",
        )
    elif kind == "3d":
        fig = plt.figure(figsize=(9.2, 6.6), facecolor="white")
        ax = fig.add_subplot(projection="3d")
    else:
        fig, ax = plt.subplots(
            figsize=(7.6, 5.4),
            layout="constrained",
        )
    return fig, ax


def _save_figure(fig, path):
    # tight bbox 会完整包含 suptitle、颜色条标签和旋转后的三维轴标题。
    fig.savefig(
        path,
        dpi=240,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.20,
    )
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--completed", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    # 论文风格：统一字体、字号、背景和保存颜色。
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )

    data_dir = Path(__file__).resolve().parent / "data"
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target

    # 固定分层划分，保证两个分类器使用完全相同的训练集和验证集。
    train, val = train_test_split(
        np.arange(len(y)),
        test_size=0.3,
        stratify=y,
        random_state=42,
    )
    scaler = StandardScaler().fit(X[train])

    xx, yy = np.meshgrid(
        np.linspace(0.6, 7.3, 160),
        np.linspace(-0.1, 2.8, 120),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]

    todo = 0
    jobs = []
    classifier_panels = []

    for name, model in [
        ("logistic", LogisticRegression(max_iter=500)),
        ("forest", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]:
        model.fit(scaler.transform(X[train]), y[train])
        probabilities = model.predict_proba(scaler.transform(grid))
        region = model.classes_[probabilities.argmax(axis=1)].reshape(xx.shape)
        accuracy = model.score(scaler.transform(X[val]), y[val])
        display_name = name.replace("_", " ").title()

        print(name, "validation accuracy", accuracy)
        classifier_panels.append((display_name, accuracy, region))

        jobs.extend(
            [
                (
                    name + "_regions",
                    lambda ax, r=region, label=display_name, score=accuracy: plot_regions(
                        ax,
                        xx,
                        yy,
                        r,
                        X,
                        y,
                        title=f"{label} | validation accuracy {score:.1%}",
                    ),
                    "2d",
                ),
                (
                    name + "_probabilities",
                    lambda axes, p=probabilities, label=display_name: plot_probabilities(
                        axes,
                        xx,
                        yy,
                        p.reshape(*xx.shape, -1),
                        iris.target_names,
                        title=f"{label} class probabilities",
                    ),
                    "panels",
                ),
            ]
        )

    # 额外生成一张并列对比图，报告比单独放两张图更易读。
    comparison_fig, comparison_axes = plt.subplots(
        1,
        2,
        figsize=(13.2, 5.2),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    plot_regions_comparison(
        comparison_fig,
        comparison_axes,
        xx,
        yy,
        classifier_panels,
        X,
        y,
    )
    _save_figure(comparison_fig, args.out / "task1_comparison.png")
    print("SAVED task1_comparison")

    # Task 2 和 Task 3 使用全部 100 个非 setosa 样本，原始厘米单位。
    mask = y > 0
    X3 = iris.data[mask][:, [1, 2, 3]]
    y3 = y[mask]
    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)

    jobs.extend(
        [
            (
                "boundary_3d",
                lambda ax: plot_boundary_3d(ax, model3, X3, y3),
                "3d",
            ),
            (
                "probability_3d",
                lambda ax: plot_probability_3d(ax, model3, X3, y3),
                "3d",
            ),
        ]
    )

    for name, draw, kind in jobs:
        fig, ax = _create_plot(kind)
        try:
            draw(ax)
            _save_figure(fig, args.out / (name + ".png"))
            print("SAVED", name)
        except NotImplementedError as exc:
            todo += 1
            plt.close(fig)
            print("TODO", exc)

    # Task 4：回放保存的模型参数，展示训练过程如何改变决策区域。
    states = np.load(data_dir / "learning_states.npz")
    history = np.genfromtxt(
        data_dir / "learning_history.csv",
        delimiter=",",
        names=True,
    )
    weights = states["weights"]
    biases = states["biases"]

    replay_epochs = [0, 15, 300]
    replay_grid = (grid, scaler.transform(grid))
    replay_fig, replay_axes = plt.subplots(
        1,
        3,
        figsize=(15.0, 5.0),
        layout="constrained",
    )

    for panel_label, ax, epoch in zip(("a", "b", "c"), replay_axes, replay_epochs):
        draw_frame(
            ax,
            (weights[epoch], biases[epoch]),
            replay_grid,
            xx.shape,
            X,
            y,
        )
        ax.set_title(
            f"({panel_label}) Epoch {epoch} | validation accuracy "
            f"{history['val_accuracy'][epoch]:.1%}",
            fontsize=10.5,
        )

    replay_fig.suptitle(
        "Classifier decision regions during training",
        fontsize=15,
        fontweight="semibold",
    )
    _save_figure(replay_fig, args.out / "learning_replay.png")
    print("SAVED learning_replay")

    # 附带准确率曲线，使 Task 4 的三帧有可量化的训练背景。
    history_fig, history_ax = plt.subplots(
        figsize=(8.4, 5.1),
        layout="constrained",
    )
    history_ax.plot(
        history["epoch"],
        history["train_accuracy"] * 100,
        color="#0072B2",
        linewidth=2,
        label="Training",
    )
    history_ax.plot(
        history["epoch"],
        history["val_accuracy"] * 100,
        color="#E69F00",
        linewidth=2,
        label="Validation",
    )

    for annotation_index, epoch in enumerate(replay_epochs):
        history_ax.axvline(
            epoch,
            color="#607d8b",
            linestyle="--",
            linewidth=0.9,
            alpha=0.65,
        )
        history_ax.scatter(
            epoch,
            history["val_accuracy"][epoch] * 100,
            s=35,
            color="#E69F00",
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )
        value = history["val_accuracy"][epoch] * 100
        offset = (5, 7) if annotation_index != 1 else (5, -15)
        history_ax.annotate(
            f"{value:.1f}%",
            (epoch, value),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.5,
            color="#8a5a00",
        )

    history_ax.set_xlabel("Epoch")
    history_ax.set_ylabel("Accuracy (%)")
    history_ax.set_title(
        "Training and validation accuracy",
        fontsize=13,
        pad=10,
    )
    history_ax.set_ylim(20, 102)
    history_ax.set_facecolor("#fbfbfc")
    history_ax.set_axisbelow(True)
    history_ax.grid(color="white", alpha=0.34, linewidth=0.55)
    history_ax.spines["top"].set_visible(False)
    history_ax.spines["right"].set_visible(False)
    history_ax.legend(frameon=False, loc="lower right")

    _save_figure(history_fig, args.out / "learning_history.png")
    print("SAVED learning_history")

    print("Unfinished plotting calls:", todo)
    raise SystemExit(1 if args.completed and todo else 0)


if __name__ == "__main__":
    main()
