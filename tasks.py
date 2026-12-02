"""Iris 分类器可视化：二维决策区域、概率图、三维边界和训练回放。"""

import numpy as np
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# 固定类别配色，保证 Task 1 和 Task 4 的区域图完全一致。
CLASS_COLORS = ("#0072B2", "#009E73", "#E69F00")
CLASS_NAMES = ("setosa", "versicolor", "virginica")
CLASS_MARKERS = ("o", "^", "s")
BINARY_COLORS = {1: "#009E73", 2: "#E69F00"}
BINARY_NAMES = {1: "versicolor", 2: "virginica"}
BINARY_MARKERS = {1: "^", 2: "s"}
INK = "#17212b"


def _padded_limits(values, fraction=0.05, minimum=0.01):
    """返回带少量边距的坐标范围，避免数据贴住坐标轴。"""
    values = np.asarray(values, dtype=float)
    low, high = float(values.min()), float(values.max())
    pad = max((high - low) * fraction, minimum)
    return low - pad, high + pad


def _style_2d_axis(ax):
    """统一二维图的网格、字体和边框风格。"""
    ax.set_facecolor("#fbfbfc")
    ax.set_axisbelow(True)
    ax.grid(color="white", alpha=0.34, linewidth=0.55)
    ax.tick_params(labelsize=9, colors="#30363a")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9aa0a6")
    ax.spines["bottom"].set_color("#9aa0a6")


def _style_3d_axis(ax):
    """统一三维图的坐标面板、网格和刻度风格。"""
    ax.grid(alpha=0.11, linewidth=0.48)
    ax.tick_params(labelsize=8.5, pad=1)

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("#fbfbfc")
        axis.pane.set_edgecolor("#d5d8dc")
        axis.pane.set_alpha(0.78)


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y, title=None, show_legend=True):
    if region.shape != xx.shape:
        raise ValueError("region 和 xx 的形状必须一致")

    class_map = ListedColormap(CLASS_COLORS)
    levels = [-0.5, 0.5, 1.5, 2.5]

    # 浅色区域表示模型预测，深色线强调类别切换位置。
    ax.contourf(
        xx,
        yy,
        region,
        levels=levels,
        cmap=class_map,
        alpha=0.30,
    )
    ax.contour(
        xx,
        yy,
        region,
        levels=[0.5, 1.5],
        colors=["#37474f"],
        linewidths=0.9,
        alpha=0.62,
        zorder=2,
    )

    # 同一类别使用相同填充色，便于和背景预测区域对照。
    for class_id, (name, color, marker) in enumerate(
        zip(CLASS_NAMES, CLASS_COLORS, CLASS_MARKERS)
    ):
        selected = y == class_id
        ax.scatter(
            X[selected, 0],
            X[selected, 1],
            s=38,
            c=color,
            marker=marker,
            edgecolors=INK,
            linewidths=0.55,
            alpha=0.96,
            label=name,
            zorder=3,
        )

    ax.set_xlabel("Petal length $x_3$ (cm)")
    ax.set_ylabel("Petal width $x_4$ (cm)")
    ax.set_xlim(float(xx.min()), float(xx.max()))
    ax.set_ylim(float(yy.min()), float(yy.max()))
    _style_2d_axis(ax)

    if title:
        ax.set_title(title, fontsize=12.5, pad=10)

    if show_legend:
        legend = ax.legend(
            title="Observed species",
            frameon=True,
            framealpha=0.94,
            edgecolor="#c9ced3",
            fontsize=9,
            title_fontsize=9.5,
            loc="upper left",
        )
        legend.get_frame().set_linewidth(0.7)


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names, title=None):
    axes = np.asarray(axes).ravel()
    expected_shape = xx.shape + (len(class_names),)

    if probabilities.shape != expected_shape:
        raise ValueError(
            f"probabilities 应为 {expected_shape}，实际为 {probabilities.shape}"
        )

    # 使用更细的等值层，逻辑回归的概率过渡会更平滑。
    levels = np.linspace(0.0, 1.0, 51)
    images = []

    for class_id, (ax, class_name) in enumerate(zip(axes, class_names)):
        probability_map = probabilities[..., class_id]
        image = ax.contourf(
            xx,
            yy,
            probability_map,
            levels=levels,
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )
        image.set_clim(0.0, 1.0)
        images.append(image)

        ax.set_title(f"$P(\\mathrm{{{class_name}}})$", fontsize=12, pad=8)
        ax.set_xlabel("Petal length $x_3$ (cm)")
        ax.set_ylabel("Petal width $x_4$ (cm)" if class_id == 0 else "")
        ax.set_xlim(float(xx.min()), float(xx.max()))
        ax.set_ylim(float(yy.min()), float(yy.max()))
        _style_2d_axis(ax)

    # 三个面板共用一条颜色条，避免重复元素挤压绘图区。
    colorbar = axes[0].figure.colorbar(
        images[-1],
        ax=axes.tolist(),
        ticks=[0.0, 0.25, 0.5, 0.75, 1.0],
        shrink=0.92,
        pad=0.025,
        aspect=30,
    )
    colorbar.set_label("Probability")
    colorbar.ax.tick_params(labelsize=8.5)
    colorbar.outline.set_linewidth(0.6)

    if title:
        axes[0].figure.suptitle(title, fontsize=15)


def plot_regions_comparison(fig, axes, xx, yy, panels, X, y):
    """并排绘制两个分类器，并保持完全一致的坐标和配色。"""
    axes = np.asarray(axes).ravel()
    if len(panels) != len(axes):
        raise ValueError("panels 和 axes 的数量必须一致")

    for panel_id, (ax, (name, accuracy, region)) in enumerate(zip(axes, panels)):
        panel_label = chr(ord("a") + panel_id)
        plot_regions(
            ax,
            xx,
            yy,
            region,
            X,
            y,
            title=f"({panel_label}) {name} | validation accuracy {accuracy:.1%}",
            show_legend=panel_id == 0,
        )
        if panel_id > 0:
            ax.set_ylabel("")

    fig.suptitle(
        "Task 1: classifier decision regions",
        fontsize=15,
        fontweight="semibold",
    )


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError("X 必须是形状为 (n_samples, 3) 的数组")
    if y.shape != (len(X),):
        raise ValueError("y 的长度必须与 X 的样本数一致")

    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]
    if np.isclose(w4, 0.0):
        raise ValueError("w4 不能为 0，否则无法解出 x4")

    x2_low, x2_high = _padded_limits(X[:, 0])
    x3_low, x3_high = _padded_limits(X[:, 1])
    x4_low, x4_high = _padded_limits(X[:, 2])

    x2_values = np.linspace(x2_low, x2_high, 45)
    x3_values = np.linspace(x3_low, x3_high, 45)
    x2_grid, x3_grid = np.meshgrid(x2_values, x3_values)

    # 由 w2*x2 + w3*x3 + w4*x4 + b = 0 解出 x4。
    x4_grid = -(w2 * x2_grid + w3 * x3_grid + b) / w4
    x4_surface = np.ma.masked_outside(x4_grid, x4_low, x4_high)

    # 平面保持半透明且不用密集网格线，避免遮住观测点。
    ax.plot_surface(
        x2_grid,
        x3_grid,
        x4_surface,
        color="#607d8b",
        alpha=0.24,
        linewidth=0,
        antialiased=True,
        shade=True,
    )

    point_handles = []
    for class_id in model.classes_:
        class_id = int(class_id)
        selected = y == class_id
        ax.scatter(
            X[selected, 0],
            X[selected, 1],
            X[selected, 2],
            s=36,
            c=BINARY_COLORS[class_id],
            marker=BINARY_MARKERS[class_id],
            edgecolors=INK,
            linewidths=0.48,
            alpha=0.94,
            depthshade=False,
        )
        point_handles.append(
            Line2D(
                [0],
                [0],
                marker=BINARY_MARKERS[class_id],
                linestyle="",
                markerfacecolor=BINARY_COLORS[class_id],
                markeredgecolor=INK,
                markersize=7,
                label=BINARY_NAMES[class_id],
            )
        )

    plane_handle = Patch(
        facecolor="#607d8b",
        edgecolor="#546e7a",
        alpha=0.24,
        label="$P(\\mathrm{virginica})=0.5$",
    )

    ax.set_xlabel("Sepal width $x_2$ (cm)", labelpad=8)
    ax.set_ylabel("Petal length $x_3$ (cm)", labelpad=8)
    ax.set_zlabel("Petal width $x_4$ (cm)", labelpad=8)
    ax.set_xlim(x2_low, x2_high)
    ax.set_ylim(x3_low, x3_high)
    ax.set_zlim(x4_low, x4_high)
    ax.set_title(
        "Decision boundary for $P(\\mathrm{virginica})=0.5$",
        fontsize=13,
        pad=10,
        fontweight="semibold",
    )
    ax.view_init(elev=23, azim=-55)
    ax.set_box_aspect((1.0, 1.0, 0.78))
    _style_3d_axis(ax)

    ax.legend(
        handles=[*point_handles, plane_handle],
        loc="upper left",
        frameon=True,
        framealpha=0.94,
        edgecolor="#c9ced3",
        fontsize=8.5,
    )


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError("X 必须是形状为 (n_samples, 3) 的数组")
    if y.shape != (len(X),):
        raise ValueError("y 的长度必须与 X 的样本数一致")

    x2_low, x2_high = _padded_limits(X[:, 0], fraction=0.04)
    x3_low, x3_high = _padded_limits(X[:, 1], fraction=0.04)
    x4_low, x4_high = _padded_limits(X[:, 2], fraction=0.04)

    # 与讲义一致的 11 × 15 × 11 三维探测网格。
    x2_values = np.linspace(x2_low, x2_high, 11)
    x3_values = np.linspace(x3_low, x3_high, 15)
    x4_values = np.linspace(x4_low, x4_high, 11)
    x2_grid, x3_grid, x4_grid = np.meshgrid(
        x2_values,
        x3_values,
        x4_values,
        indexing="ij",
    )

    probes = np.column_stack(
        [
            x2_grid.ravel(),
            x3_grid.ravel(),
            x4_grid.ravel(),
        ]
    )

    probabilities = model.predict_proba(probes)
    virginica_column = int(np.where(model.classes_ == 2)[0][0])
    p_virginica = probabilities[:, virginica_column]
    probability_norm = Normalize(vmin=0.0, vmax=1.0)

    # 全部探测点用低透明度显示，保留三维网格的整体结构。
    probe_scatter = ax.scatter(
        probes[:, 0],
        probes[:, 1],
        probes[:, 2],
        c=p_virginica,
        cmap="viridis",
        norm=probability_norm,
        s=8,
        alpha=0.20,
        linewidths=0,
        depthshade=False,
    )

    # 接近决策边界的点单独加深，突出概率从 0 过渡到 1 的区域。
    near_boundary = (p_virginica >= 0.42) & (p_virginica <= 0.58)
    ax.scatter(
        probes[near_boundary, 0],
        probes[near_boundary, 1],
        probes[near_boundary, 2],
        c=p_virginica[near_boundary],
        cmap="viridis",
        norm=probability_norm,
        s=14,
        alpha=0.82,
        edgecolors="#f7f7f7",
        linewidths=0.28,
        depthshade=False,
    )

    # 真实观测样本使用较大的实心点，和合成探测点区分。
    point_handles = []
    for class_id in model.classes_:
        class_id = int(class_id)
        selected = y == class_id
        ax.scatter(
            X[selected, 0],
            X[selected, 1],
            X[selected, 2],
            s=48,
            c=BINARY_COLORS[class_id],
            marker=BINARY_MARKERS[class_id],
            edgecolors="white",
            linewidths=0.8,
            alpha=0.98,
            depthshade=False,
        )
        point_handles.append(
            Line2D(
                [0],
                [0],
                marker=BINARY_MARKERS[class_id],
                linestyle="",
                markerfacecolor=BINARY_COLORS[class_id],
                markeredgecolor="white",
                markersize=7,
                label=BINARY_NAMES[class_id],
            )
        )

    ax.set_xlabel("Sepal width $x_2$ (cm)", labelpad=8)
    ax.set_ylabel("Petal length $x_3$ (cm)", labelpad=8)
    ax.set_zlabel("Petal width $x_4$ (cm)", labelpad=8)
    ax.set_xlim(x2_low, x2_high)
    ax.set_ylim(x3_low, x3_high)
    ax.set_zlim(x4_low, x4_high)
    synthetic_handle = Line2D(
        [0],
        [0],
        marker="o",
        linestyle="",
        markerfacecolor="#7f8c8d",
        markeredgecolor="none",
        markersize=3.5,
        alpha=0.65,
        label="synthetic probes",
    )
    boundary_handle = Line2D(
        [0],
        [0],
        marker="o",
        linestyle="",
        markerfacecolor="#21918c",
        markeredgecolor="#f7f7f7",
        markersize=4.5,
        label="$P(\\mathrm{virginica})\\approx 0.5$",
    )

    ax.set_title(
        "$P(\\mathrm{virginica})$ over a $11\\times15\\times11$ 3D probe grid",
        fontsize=13,
        pad=10,
        fontweight="semibold",
    )
    ax.view_init(elev=24, azim=-55)
    ax.set_box_aspect((1.0, 1.0, 0.78))
    _style_3d_axis(ax)

    colorbar = ax.figure.colorbar(
        probe_scatter,
        ax=ax,
        shrink=0.72,
        pad=0.08,
        ticks=[0.0, 0.25, 0.5, 0.75, 1.0],
    )
    colorbar.set_label("$P(\\mathrm{virginica})$")
    colorbar.ax.tick_params(labelsize=8.5)
    colorbar.outline.set_linewidth(0.6)

    ax.legend(
        handles=[*point_handles, synthetic_handle, boundary_handle],
        loc="upper left",
        frameon=True,
        framealpha=0.94,
        edgecolor="#c9ced3",
        fontsize=8.5,
    )


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    W, b = state
    grid_raw, grid_scaled = grid

    # 保存状态使用标准化输入；原始网格只用于恢复厘米坐标。
    scores = grid_scaled @ W + b
    region = scores.argmax(axis=1).reshape(shape)

    grid_raw = np.asarray(grid_raw)
    xx = grid_raw[:, 0].reshape(shape)
    yy = grid_raw[:, 1].reshape(shape)

    plot_regions(ax, xx, yy, region, X, y)
    return ax
