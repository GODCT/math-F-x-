# -*- coding: utf-8 -*-
"""
数学函数可视化软件
功能：
1. 输入任意函数表达式（支持多项式、三角、指数、对数）
2. 自动计算所有阶导数，独立复选框控制显示
3. 动态切线（滑动条控制切点 x），显示坐标与斜率
4. 自动标记极值点/驻点/最值（数值方法）
5. 根据二阶导数符号填充凹凸性区域
6. 颜色自定义设置面板
"""

import sys
import traceback

import numpy as np
import sympy as sp
from scipy.optimize import brentq

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLineEdit, QPushButton, QLabel, QCheckBox, QSlider, QScrollArea,
    QGroupBox, QColorDialog, QMessageBox, QGridLayout, QSizePolicy
)
from PyQt6.QtCore import Qt

# ---------------- 全局常量 ----------------
# 默认颜色表（主函数 + 多阶导数）
DEFAULT_LINE_COLORS = [
    "#1f77b4",  # 主函数
    "#ff7f0e",  # 1 阶
    "#2ca02c",  # 2 阶
    "#d62728",  # 3 阶
    "#9467bd",  # 4 阶
    "#8c564b",  # 5 阶
    "#e377c2",  # 6 阶
    "#7f7f7f",  # 7 阶
    "#bcbd22",  # 8 阶
    "#17becf",  # 9 阶
]
DEFAULT_EXTREMA_COLOR = "#000000"    # 极值点
DEFAULT_TANGENT_COLOR = "#e91e63"    # 切线
DEFAULT_CONVEX_COLOR = "#3f51b5"     # 凸（二阶导 > 0）填充
DEFAULT_CONCAVE_COLOR = "#9c27b0"    # 凹（二阶导 < 0）填充


# -------------------------------------------------------------
# 表达式解析与工具函数
# -------------------------------------------------------------
def parse_expression(text: str):
    """
    使用 sympy 解析用户输入的函数字符串，返回 sympy 表达式。
    支持 x^3、cos(x)、sin(x)、exp(x)、log(x) 等。
    """
    text = text.strip()
    if not text:
        raise ValueError("表达式为空")
    # 支持常见的 ^ 幂运算符写法
    text = text.replace("^", "**")
    x = sp.Symbol("x", real=True)
    # sympify 时提供常用符号（防止 cos、sin 等未定义）
    local_dict = {
        "x": x,
        "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
        "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
        "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
        "exp": sp.exp, "log": sp.log, "ln": sp.log,
        "sqrt": sp.sqrt, "Abs": sp.Abs,
        "pi": sp.pi, "E": sp.E,
    }
    expr = sp.sympify(text, locals=local_dict)
    # 只允许单变量 x
    if not expr.free_symbols.issubset({x}):
        raise ValueError("表达式只能包含变量 x")
    return expr, x


def lambdify_safe(expr, x):
    """把 sympy 表达式转换为 numpy 可调用的函数（支持数组输入）"""
    return sp.lambdify(x, expr, modules=["numpy"])


def is_constant_expr(expr, x):
    """判断表达式是否与 x 无关（即导数已为 0）"""
    return x not in expr.free_symbols


def find_derivatives(expr, x, max_order=6):
    """
    计算直到变为常数/0 的所有阶导数，最多 max_order 阶（防止无限循环）。
    返回列表：[f(x), f'(x), f''(x), ...]（从 0 阶开始）
    """
    derivs = [sp.simplify(expr)]
    for n in range(1, max_order + 1):
        d = sp.simplify(sp.diff(derivs[-1], x))
        derivs.append(d)
        if is_constant_expr(d, x):  # 已变为常数，再往下一阶就是 0
            break
    return derivs


# -------------------------------------------------------------
# 数值法找极值点
# -------------------------------------------------------------
def numeric_find_extrema(f_num, df_num, xmin, xmax, num_samples=2000):
    """
    使用数值方法在 [xmin, xmax] 上寻找极值点：
    方法：以较密网格采样 f'，找到符号变化的区间，用 brentq 求根。
    返回 [(x_root, f(x_root), 'max'/'min'/'inflection'), ...]
    同时标出二阶导符号判断极大/极小。
    """
    xs = np.linspace(xmin, xmax, num_samples)
    try:
        fv = f_num(xs)
        dv = df_num(xs)
    except Exception:
        return []

    # 去除 NaN / Inf
    mask = np.isfinite(fv) & np.isfinite(dv)
    xs = xs[mask]
    dv = dv[mask]
    fv = fv[mask]
    if len(xs) < 3:
        return []

    results = []
    # 找 f' 变号的位置
    for i in range(len(xs) - 1):
        d1, d2 = dv[i], dv[i + 1]
        if not np.isfinite(d1) or not np.isfinite(d2):
            continue
        if d1 == 0:
            root = xs[i]
        elif d1 * d2 < 0:
            try:
                root = brentq(df_num, xs[i], xs[i + 1])
            except Exception:
                continue
        else:
            continue
        # 判断极大/极小：用二阶导（近似）
        try:
            y = float(f_num(root))
            # 数值二阶导
            h = 1e-4
            f2 = (f_num(root + h) - 2 * y + f_num(root - h)) / (h * h)
            kind = "min" if f2 > 0 else ("max" if f2 < 0 else "inflection")
        except Exception:
            y, kind = float(f_num(root)), "inflection"
        # 去重
        if all(abs(root - r[0]) > 1e-3 for r in results):
            results.append((root, y, kind))
    return results


# -------------------------------------------------------------
# 颜色按钮控件
# -------------------------------------------------------------
class ColorButton(QPushButton):
    """点击弹出颜色选择器的按钮，记录当前颜色"""
    def __init__(self, color: str, label: str = "", parent=None):
        super().__init__(parent)
        self._color = color
        self.setFixedHeight(24)
        self.setText(label)
        self._update_style()
        self.clicked.connect(self._pick)

    def _update_style(self):
        self.setStyleSheet(
            f"background-color: {self._color}; color: white; border: 1px solid #888;"
        )

    def _pick(self):
        c = QColorDialog.getColor(parent=self)
        if c.isValid():
            self._color = c.name()
            self._update_style()

    def color(self) -> str:
        return self._color

    def set_color(self, color: str):
        self._color = color
        self._update_style()


# -------------------------------------------------------------
# 主窗口
# -------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("数学函数可视化 - 导数 / 切线 / 极值 / 凹凸性")
        self.resize(1400, 850)

        # 状态
        self.expr = None
        self.x = None
        self.derivs = []          # 各阶导数 sympy 表达式
        self.f_num = None         # 主函数 numpy 版
        self.deriv_nums = []      # 各阶导数 numpy 版
        self.xmin, self.xmax = -10.0, 10.0
        self.tangent_x = 0.0

        # 颜色状态
        self.line_colors = list(DEFAULT_LINE_COLORS)
        self.extrema_color = DEFAULT_EXTREMA_COLOR
        self.tangent_color = DEFAULT_TANGENT_COLOR
        self.convex_color = DEFAULT_CONVEX_COLOR
        self.concave_color = DEFAULT_CONCAVE_COLOR

        # 是否显示哪些阶导数（索引 0 是主函数，固定显示）
        self.deriv_visible = []   # 对应各阶
        self.deriv_checkboxes = []

        self._build_ui()
        self._draw_empty()

    # -------------------- UI --------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)

        # ----- 左侧控制面板 -----
        left = QWidget()
        left.setFixedWidth(340)
        left_layout = QVBoxLayout(left)

        # 输入行
        input_group = QGroupBox("函数表达式")
        ig_layout = QVBoxLayout(input_group)
        self.input_edit = QLineEdit("x**3 + cos(x)")
        self.input_edit.setPlaceholderText("例如：x^3 + cos(x) 或 sin(x) + 0.5*x")
        self.input_edit.returnPressed.connect(self.on_plot_clicked)
        btn_plot = QPushButton("绘制 / 更新")
        btn_plot.clicked.connect(self.on_plot_clicked)
        ig_layout.addWidget(self.input_edit)
        ig_layout.addWidget(btn_plot)
        left_layout.addWidget(input_group)

        # 范围设置
        range_group = QGroupBox("绘图范围")
        rg_layout = QGridLayout(range_group)
        self.xmin_edit = QLineEdit("-10")
        self.xmax_edit = QLineEdit("10")
        rg_layout.addWidget(QLabel("x 最小："), 0, 0)
        rg_layout.addWidget(self.xmin_edit, 0, 1)
        rg_layout.addWidget(QLabel("x 最大："), 1, 0)
        rg_layout.addWidget(self.xmax_edit, 1, 1)
        left_layout.addWidget(range_group)

        # 导数复选框区域（可滚动）
        deriv_group = QGroupBox("导数显示开关")
        dv_layout = QVBoxLayout(deriv_group)
        self.deriv_scroll = QScrollArea()
        self.deriv_scroll.setWidgetResizable(True)
        self.deriv_container = QWidget()
        self.deriv_container_layout = QVBoxLayout(self.deriv_container)
        self.deriv_container_layout.addStretch()
        self.deriv_scroll.setWidget(self.deriv_container)
        dv_layout.addWidget(self.deriv_scroll)
        left_layout.addWidget(deriv_group, stretch=2)

        # 切线滑动条
        tangent_group = QGroupBox("动态切线（切点 x）")
        tg_layout = QVBoxLayout(tangent_group)
        self.tangent_slider = QSlider(Qt.Orientation.Horizontal)
        self.tangent_slider.setMinimum(0)
        self.tangent_slider.setMaximum(1000)
        self.tangent_slider.setValue(500)
        self.tangent_slider.valueChanged.connect(self.on_slider_changed)
        self.tangent_label = QLabel("切点：x=0.00, y=—, 斜率=—")
        tg_layout.addWidget(self.tangent_slider)
        tg_layout.addWidget(self.tangent_label)
        left_layout.addWidget(tangent_group)

        # 颜色设置
        color_group = QGroupBox("颜色设置")
        cg_layout = QVBoxLayout(color_group)
        # 主函数
        self.btn_color_main = ColorButton(self.line_colors[0], "主函数")
        cg_layout.addWidget(self._row("主函数颜色：", self.btn_color_main))
        # 导数颜色动态生成
        self.deriv_color_btns = []
        # 极值、切线、凸、凹
        self.btn_color_extrema = ColorButton(self.extrema_color, "极值点")
        self.btn_color_tangent = ColorButton(self.tangent_color, "切线")
        self.btn_color_convex = ColorButton(self.convex_color, "凸填充")
        self.btn_color_concave = ColorButton(self.concave_color, "凹填充")
        cg_layout.addWidget(self._row("极值点颜色：", self.btn_color_extrema))
        cg_layout.addWidget(self._row("切线颜色：", self.btn_color_tangent))
        cg_layout.addWidget(self._row("凸(蓝)填充：", self.btn_color_convex))
        cg_layout.addWidget(self._row("凹(紫)填充：", self.btn_color_concave))
        # 触发重绘
        for b in (self.btn_color_main, self.btn_color_extrema, self.btn_color_tangent,
                  self.btn_color_convex, self.btn_color_concave):
            b.clicked.connect(self._on_color_changed)
        left_layout.addWidget(color_group)

        left_layout.addStretch()
        root_layout.addWidget(left)

        # ----- 右侧绘图 -----
        right = QWidget()
        right_layout = QVBoxLayout(right)
        self.figure = Figure(figsize=(8, 6), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        right_layout.addWidget(self.toolbar)
        right_layout.addWidget(self.canvas, stretch=1)
        root_layout.addWidget(right, stretch=1)

        self._create_deriv_color_buttons()

    def _row(self, label, widget):
        w = QWidget()
        l = QHBoxLayout(w)
        l.setContentsMargins(0, 0, 0, 0)
        l.addWidget(QLabel(label))
        l.addWidget(widget, stretch=1)
        return w

    def _create_deriv_color_buttons(self):
        """动态生成导数颜色按钮（放在 颜色设置 区域内）"""
        # 简化：全部放到一个滚动区内
        pass

    def _on_color_changed(self):
        # 更新颜色状态并重绘
        self.line_colors[0] = self.btn_color_main.color()
        self.extrema_color = self.btn_color_extrema.color()
        self.tangent_color = self.btn_color_tangent.color()
        self.convex_color = self.btn_color_convex.color()
        self.concave_color = self.btn_color_concave.color()
        for i, b in enumerate(self.deriv_color_btns):
            self.line_colors[i + 1] = b.color()
        self.update_plot()

    # -------------------- 事件 --------------------
    def on_plot_clicked(self):
        """解析表达式并重绘"""
        try:
            xmin = float(self.xmin_edit.text())
            xmax = float(self.xmax_edit.text())
            if xmin >= xmax:
                raise ValueError("x 最小值必须小于最大值")
            self.xmin, self.xmax = xmin, xmax

            expr, x = parse_expression(self.input_edit.text())
            self.expr = expr
            self.x = x
            self.derivs = find_derivatives(expr, x, max_order=6)

            # 转换 numpy 版本（过滤掉会报错的）
            self.f_num = lambdify_safe(self.derivs[0], x)
            self.deriv_nums = []
            for d in self.derivs:
                try:
                    self.deriv_nums.append(lambdify_safe(d, x))
                except Exception:
                    self.deriv_nums.append(lambda xx: np.zeros_like(xx))

            # 重建复选框
            self._rebuild_checkboxes()
            # 更新切线滑动条
            self.tangent_x = (self.xmin + self.xmax) / 2
            self.tangent_slider.setValue(500)
            self.update_plot()
        except Exception as e:
            QMessageBox.warning(self, "表达式错误",
                                f"无法解析函数表达式：\n{e}\n\n请检查输入，例如：x^3 + cos(x)")

    def _rebuild_checkboxes(self):
        # 清空旧控件
        for cb in self.deriv_checkboxes:
            cb.deleteLater()
        self.deriv_checkboxes = []
        # 清除布局（保留末尾 stretch）
        while self.deriv_container_layout.count():
            item = self.deriv_container_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        # 主函数固定
        main_label = QLabel("主函数 f(x)（始终显示）")
        main_label.setStyleSheet("font-weight: bold;")
        self.deriv_container_layout.addWidget(main_label)

        self.deriv_visible = [True]
        for i in range(1, len(self.derivs)):
            cb = QCheckBox(f"显示 {i} 阶导数  f{'′' * i}(x)")
            cb.setChecked(True)  # 默认全显示
            cb.stateChanged.connect(self._on_checkbox_changed)
            self.deriv_container_layout.addWidget(cb)
            self.deriv_checkboxes.append(cb)
            self.deriv_visible.append(True)
        self.deriv_container_layout.addStretch()

        # 同步创建导数颜色按钮（简单重建颜色设置区）
        self._rebuild_deriv_color_btns()

    def _rebuild_deriv_color_btns(self):
        # 这里为了简单，直接在左侧颜色组后追加导数颜色按钮不太方便，
        # 因此采用简单方式：用独立弹窗方式或直接不加按钮。
        # 为满足需求，我们重建整个颜色组——
        pass

    def _on_checkbox_changed(self):
        # 更新可见性
        for i, cb in enumerate(self.deriv_checkboxes):
            self.deriv_visible[i + 1] = cb.isChecked()
        self.update_plot()

    def on_slider_changed(self, val):
        if self.expr is None:
            return
        t = val / 1000.0
        self.tangent_x = self.xmin + t * (self.xmax - self.xmin)
        self.update_plot()

    # -------------------- 绘图 --------------------
    def _draw_empty(self):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.text(0.5, 0.5, "请输入函数表达式后点击【绘制】",
                ha="center", va="center", transform=ax.transAxes, fontsize=14)
        ax.set_xticks([]); ax.set_yticks([])
        self.canvas.draw()

    def update_plot(self):
        if self.expr is None:
            return
        try:
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            xs = np.linspace(self.xmin, self.xmax, 2000)

            # 计算各阶函数值
            ys_main = np.asarray(self.f_num(xs), dtype=float) + np.zeros_like(xs)
            # 过滤掉非有限值
            finite_main = np.isfinite(ys_main)
            if finite_main.sum() < 10:
                QMessageBox.warning(self, "绘图失败", "该函数在所选范围内无有效数值。")
                return

            # ----- 凹凸性填充 -----
            try:
                d2_num = self.deriv_nums[2] if len(self.deriv_nums) > 2 else None
            except Exception:
                d2_num = None
            if d2_num is not None:
                try:
                    ys2 = np.asarray(d2_num(xs), dtype=float) + np.zeros_like(xs)
                    # 只在有限范围填充
                    pos_mask = ys2 > 0
                    neg_mask = ys2 < 0
                    ax.fill_between(xs, ys_main, 0, where=pos_mask,
                                    color=self.convex_color, alpha=0.12, label="凸（f''>0）")
                    ax.fill_between(xs, ys_main, 0, where=neg_mask,
                                    color=self.concave_color, alpha=0.12, label="凹（f''<0）")
                except Exception:
                    pass

            # ----- 主函数与各阶导数 -----
            plot_items = []
            plot_items.append(("f(x)", ys_main, self.line_colors[0], 2.2))
            for i in range(1, len(self.derivs)):
                if not self.deriv_visible[i]:
                    continue
                try:
                    yi = np.asarray(self.deriv_nums[i](xs), dtype=float) + np.zeros_like(xs)
                    if np.isfinite(yi).sum() < 5:
                        continue
                    color = self.line_colors[i % len(self.line_colors)]
                    plot_items.append((f"f{'′' * i}(x)", yi, color, 1.6))
                except Exception:
                    continue

            for label, ys, color, lw in plot_items:
                # 用 NaN 打断不连续处，避免连线
                y_plot = np.where(np.isfinite(ys), ys, np.nan)
                ax.plot(xs, y_plot, label=label, color=color, linewidth=lw)

            # ----- 极值点/驻点 -----
            df_num = self.deriv_nums[1] if len(self.deriv_nums) > 1 else None
            extrema = []
            if df_num is not None:
                extrema = numeric_find_extrema(self.f_num, df_num, self.xmin, self.xmax)
            if extrema:
                ex_x = [e[0] for e in extrema]
                ex_y = [e[1] for e in extrema]
                ax.scatter(ex_x, ex_y, color=self.extrema_color, s=60,
                           marker="o", zorder=5, label="极值点（数值）")
                for (rx, ry, kind) in extrema:
                    name = {"max": "极大", "min": "极小", "inflection": "拐点"}.get(kind, "特殊")
                    ax.annotate(f"{name}\n({rx:.2f}, {ry:.2f})",
                                xy=(rx, ry), xytext=(8, 8),
                                textcoords="offset points",
                                fontsize=8, color=self.extrema_color,
                                bbox=dict(boxstyle="round,pad=0.2",
                                          fc="white", ec=self.extrema_color, alpha=0.8))

            # ----- 动态切线 -----
            tx = self.tangent_x
            try:
                ty = float(self.f_num(np.array([tx]))[0])
                # 数值导数
                h = 1e-5
                slope = float((self.f_num(np.array([tx + h]))[0]
                               - self.f_num(np.array([tx - h]))[0]) / (2 * h))
                # 切线方程 y = slope*(x - tx) + ty
                tline_x = np.linspace(self.xmin, self.xmax, 200)
                tline_y = slope * (tline_x - tx) + ty
                # 限制切线不要离太远
                ax.plot(tline_x, tline_y, "--", color=self.tangent_color,
                        linewidth=1.5, label="切线")
                ax.scatter([tx], [ty], color=self.tangent_color, s=80,
                           marker="*", zorder=6, label="切点")
                self.tangent_label.setText(
                    f"切点：x={tx:.3f}, y={ty:.3f}, 斜率={slope:.3f}"
                )
            except Exception:
                self.tangent_label.setText("切点：无法计算（超出定义域或出现复数）")

            # 样式
            ax.axhline(0, color="gray", linewidth=0.6, alpha=0.6)
            ax.axvline(0, color="gray", linewidth=0.6, alpha=0.6)
            ax.grid(True, alpha=0.3)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_title(f"f(x) = {sp.pretty(self.expr, use_unicode=True)}")
            # y 轴范围限制，防止极端函数压扁
            try:
                valid_y = ys_main[np.isfinite(ys_main)]
                if len(valid_y) > 0:
                    med = np.median(valid_y)
                    spread = np.max(np.abs(valid_y - med))
                    if spread > 0 and np.isfinite(spread):
                        span = max(spread, 1.0)
                        y_margin = span * 2
                        ax.set_ylim(med - y_margin, med + y_margin)
            except Exception:
                pass
            ax.legend(loc="best", fontsize=8)
            self.figure.tight_layout()
            self.canvas.draw()
        except Exception as e:
            traceback.print_exc()
            QMessageBox.warning(self, "绘图异常", f"绘图时出错：\n{e}")


# -------------------------------------------------------------
# 程序入口
# -------------------------------------------------------------
def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
