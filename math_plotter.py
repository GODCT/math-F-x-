# -*- coding: utf-8 -*-
"""
数学函数可视化软件 - 终极完美版（带图标）
"""

import sys
import traceback
import re

import numpy as np
import sympy as sp
from scipy.optimize import brentq

# ================= 解决中文字体变方块的问题 =================
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False
# =========================================================

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLineEdit, QPushButton, QLabel, QCheckBox, QSlider, QScrollArea,
    QGroupBox, QColorDialog, QMessageBox, QGridLayout, QDialog, QSplitter
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QIcon, QPixmap, QPainter, QColor, QFont

# ---------------- 全局常量 ----------------
DEFAULT_LINE_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]
DEFAULT_EXTREMA_COLOR = "#000000"
DEFAULT_TANGENT_COLOR = "#e91e63"
DEFAULT_CONVEX_COLOR = "#3f51b5"
DEFAULT_CONCAVE_COLOR = "#9c27b0"

def parse_expression(text: str):
    text = text.strip()
    if not text: raise ValueError("表达式为空")
    
    text = text.replace("²", "**2").replace("³", "**3").replace("⁴", "**4")
    text = text.replace("^", "**").replace("π", "pi").replace("√", "sqrt")
    text = re.sub(r'sqrt\(?([a-zA-Z0-9\.]+)\)?', r'sqrt(\1)', text)

    x = sp.Symbol("x", real=True)
    local_dict = {
        "x": x, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
        "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
        "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
        "exp": sp.exp, "log": sp.log, "ln": sp.log,
        "sqrt": sp.sqrt, "Abs": sp.Abs, "abs": sp.Abs,
        "pi": sp.pi, "E": sp.E,
    }
    expr = sp.sympify(text, locals=local_dict)
    if not expr.free_symbols.issubset({x}):
        raise ValueError("表达式只能包含变量 x")
    return expr, x

def lambdify_safe(expr, x):
    return sp.lambdify(x, expr, modules=["numpy"])

def is_constant_expr(expr, x):
    return x not in expr.free_symbols

def find_derivatives(expr, x, max_order=6):
    derivs = [sp.simplify(expr)]
    for n in range(1, max_order + 1):
        d = sp.simplify(sp.diff(derivs[-1], x))
        derivs.append(d)
        if is_constant_expr(d, x): break
    return derivs

def numeric_find_extrema(f_num, df_num, xmin, xmax, num_samples=2000):
    xs = np.linspace(xmin, xmax, num_samples)
    try:
        fv = f_num(xs)
        dv = df_num(xs)
    except Exception: return []
    mask = np.isfinite(fv) & np.isfinite(dv)
    xs, dv, fv = xs[mask], dv[mask], fv[mask]
    if len(xs) < 3: return []
    results = []
    for i in range(len(xs) - 1):
        d1, d2 = dv[i], dv[i + 1]
        if not np.isfinite(d1) or not np.isfinite(d2): continue
        if d1 == 0: root = xs[i]
        elif d1 * d2 < 0:
            try: root = brentq(df_num, xs[i], xs[i + 1])
            except Exception: continue
        else: continue
        try:
            y = float(f_num(root))
            h = 1e-4
            f2 = (f_num(root + h) - 2 * y + f_num(root - h)) / (h * h)
            kind = "min" if f2 > 0 else ("max" if f2 < 0 else "inflection")
        except Exception:
            y, kind = float(f_num(root)), "inflection"
        if all(abs(root - r[0]) > 1e-3 for r in results):
            results.append((root, y, kind))
    return results

class ColorButton(QPushButton):
    def __init__(self, color: str, label: str = "", parent=None):
        super().__init__(parent)
        self._color = color
        self.setFixedHeight(24)
        self.setText(label)
        self._update_style()
        self.clicked.connect(self._pick)
    def _update_style(self):
        self.setStyleSheet(f"background-color: {self._color}; color: {'white' if self._color.startswith('#0') else 'black'}; border: 1px solid #888;")
    def _pick(self):
        c = QColorDialog.getColor(parent=self)
        if c.isValid():
            self._color = c.name()
            self._update_style()
    def color(self) -> str:
        return self._color

# ---------------- 设置面板弹窗 ----------------
class SettingsDialog(QDialog):
    def __init__(self, main_win, parent=None):
        super().__init__(parent)
        self.main_win = main_win
        self.setWindowTitle("⚙️ 颜色与样式设置")
        self.resize(350, 400)
        
        layout = QVBoxLayout(self)
        grid = QGridLayout()
        
        self.btn_main = ColorButton(main_win.line_colors[0], "主函数")
        self.btn_extrema = ColorButton(main_win.extrema_color, "极值点")
        self.btn_tangent = ColorButton(main_win.tangent_color, "切线")
        self.btn_convex = ColorButton(main_win.convex_color, "凸填充")
        self.btn_concave = ColorButton(main_win.concave_color, "凹填充")
        
        grid.addWidget(QLabel("主函数颜色："), 0, 0); grid.addWidget(self.btn_main, 0, 1)
        grid.addWidget(QLabel("极值点颜色："), 1, 0); grid.addWidget(self.btn_extrema, 1, 1)
        grid.addWidget(QLabel("切线颜色："), 2, 0); grid.addWidget(self.btn_tangent, 2, 1)
        grid.addWidget(QLabel("凸(f''>0)填充："), 3, 0); grid.addWidget(self.btn_convex, 3, 1)
        grid.addWidget(QLabel("凹(f''<0)填充："), 4, 0); grid.addWidget(self.btn_concave, 4, 1)
        
        layout.addLayout(grid)
        
        btn_box = QHBoxLayout()
        btn_apply = QPushButton("应用")
        btn_apply.clicked.connect(self.apply_settings)
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.close)
        btn_box.addStretch()
        btn_box.addWidget(btn_apply)
        btn_box.addWidget(btn_close)
        layout.addLayout(btn_box)
        
        self.finished.connect(self.apply_settings)
        
        self.setStyleSheet("""
            QDialog { background-color: #f0f0f0; color: black; }
            QLabel { color: black; }
            QPushButton { background-color: #e0e0e0; color: black; border: 1px solid #ccc; padding: 5px; border-radius: 3px; }
            QPushButton:hover { background-color: #d0d0d0; }
        """)

    def apply_settings(self):
        self.main_win.line_colors[0] = self.btn_main.color()
        self.main_win.extrema_color = self.btn_extrema.color()
        self.main_win.tangent_color = self.btn_tangent.color()
        self.main_win.convex_color = self.btn_convex.color()
        self.main_win.concave_color = self.btn_concave.color()
        self.main_win.update_plot()

# ---------------- 主窗口 ----------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("数学函数可视化 - 导数 / 切线 / 极值 / 凹凸性")
        self.resize(1400, 850)
        
        # 强制设置窗口和任务栏图标
        self.setWindowIcon(self.create_icon())

        self.expr = None
        self.x = None
        self.derivs = []
        self.f_num = None
        self.deriv_nums = []
        self.xmin, self.xmax = -10.0, 10.0
        self.tangent_x = 0.0
        self.is_dark_mode = False

        self.line_colors = list(DEFAULT_LINE_COLORS)
        self.extrema_color = DEFAULT_EXTREMA_COLOR
        self.tangent_color = DEFAULT_TANGENT_COLOR
        self.convex_color = DEFAULT_CONVEX_COLOR
        self.concave_color = DEFAULT_CONCAVE_COLOR

        self.deriv_visible = []
        self.deriv_checkboxes = []

        self._build_ui()
        self._draw_empty()

    def create_icon(self):
        """动态生成一个好看的图标，不依赖任何外部图片文件"""
        pixmap = QPixmap(64, 64)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        # 绘制圆角蓝底
        painter.setBrush(QColor("#1f77b4"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(0, 0, 64, 64, 12, 12)
        
        # 绘制白色 f(x) 字母
        painter.setPen(QColor("white"))
        font = QFont("Arial", 28, QFont.Weight.Bold)
        painter.setFont(font)
        painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "f(x)")
        
        painter.end()
        return QIcon(pixmap)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(5, 5, 5, 5)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        root_layout.addWidget(self.splitter)

        # ----- 左侧控制面板 -----
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        
        top_btn_layout = QHBoxLayout()
        btn_theme = QPushButton("🌓 切换主题")
        btn_theme.clicked.connect(self.toggle_theme)
        btn_settings = QPushButton("⚙️ 设置")
        btn_settings.clicked.connect(self.open_settings)
        top_btn_layout.addWidget(btn_theme)
        top_btn_layout.addWidget(btn_settings)
        left_layout.addLayout(top_btn_layout)

        input_group = QGroupBox("函数表达式")
        ig_layout = QVBoxLayout(input_group)
        self.input_edit = QLineEdit("x^3 + cos(x)")
        self.input_edit.returnPressed.connect(self.on_plot_clicked)
        
        quick_layout = QHBoxLayout()
        for text, insert_text in [("x²", "²"), ("√x", "√(x)"), ("|x|", "Abs(x)"), ("π", "π")]:
            btn = QPushButton(text)
            btn.clicked.connect(lambda checked, t=insert_text: self.input_edit.insert(t))
            quick_layout.addWidget(btn)
            
        btn_plot = QPushButton("绘制 / 更新")
        btn_plot.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; padding: 6px;")
        btn_plot.clicked.connect(self.on_plot_clicked)
        
        ig_layout.addWidget(self.input_edit)
        ig_layout.addLayout(quick_layout)
        ig_layout.addWidget(btn_plot)
        left_layout.addWidget(input_group)

        range_group = QGroupBox("绘图范围")
        rg_layout = QGridLayout(range_group)
        self.xmin_edit = QLineEdit("-10")
        self.xmax_edit = QLineEdit("10")
        rg_layout.addWidget(QLabel("x 最小："), 0, 0)
        rg_layout.addWidget(self.xmin_edit, 0, 1)
        rg_layout.addWidget(QLabel("x 最大："), 1, 0)
        rg_layout.addWidget(self.xmax_edit, 1, 1)
        left_layout.addWidget(range_group)

        self.props_group = QGroupBox("📊 函数属性")
        pg_layout = QVBoxLayout(self.props_group)
        self.props_text = QLabel("尚未计算。\n请点击【绘制 / 更新】。")
        self.props_text.setStyleSheet("font-size: 13px; color: #333; line-height: 1.5;")
        self.props_text.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        pg_layout.addWidget(self.props_text)
        left_layout.addWidget(self.props_group)

        deriv_group = QGroupBox("导数显示开关")
        dv_layout = QVBoxLayout(deriv_group)
        self.deriv_scroll = QScrollArea()
        self.deriv_scroll.setWidgetResizable(True)
        self.deriv_container = QWidget()
        self.deriv_container_layout = QVBoxLayout(self.deriv_container)
        self.deriv_container_layout.addStretch()
        self.deriv_scroll.setWidget(self.deriv_container)
        dv_layout.addWidget(self.deriv_scroll)
        left_layout.addWidget(deriv_group, stretch=1)

        tangent_group = QGroupBox("动态切线（切点 x）")
        tg_layout = QVBoxLayout(tangent_group)
        self.tangent_slider = QSlider(Qt.Orientation.Horizontal)
        self.tangent_slider.setMinimum(0)
        self.tangent_slider.setMaximum(1000)
        self.tangent_slider.setValue(500)
        self.tangent_slider.valueChanged.connect(self.on_slider_changed)
        self.tangent_label = QLabel("切点：x=0.00, y=—, 斜率=—")
        self.tangent_label.setStyleSheet("font-size: 13px; font-weight: bold;")
        tg_layout.addWidget(self.tangent_slider)
        tg_layout.addWidget(self.tangent_label)
        left_layout.addWidget(tangent_group)

        self.splitter.addWidget(left_widget)

        # ----- 右侧绘图 -----
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)
        
        self.figure = Figure(figsize=(8, 6), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.mpl_connect('scroll_event', self.on_scroll)
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        
        self.toolbar = NavigationToolbar(self.canvas, self)
        self._localize_toolbar()
        
        right_layout.addWidget(self.toolbar)
        right_layout.addWidget(self.canvas, stretch=1)
        
        self.coord_label = QLabel("鼠标坐标：")
        self.coord_label.setStyleSheet("color: gray; font-size: 12px; padding: 2px;")
        right_layout.addWidget(self.coord_label)
        
        self.splitter.addWidget(right_widget)
        self.splitter.setSizes([340, 1000])

    def toggle_theme(self):
        self.is_dark_mode = not self.is_dark_mode
        if self.is_dark_mode:
            self.setStyleSheet("""
                QMainWindow, QWidget, QDialog { background-color: #2b2b2b; color: #ffffff; }
                QGroupBox { border: 1px solid #555; margin-top: 1ex; font-weight: bold; }
                QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; padding: 0 3px; color: #4CAF50; }
                QLineEdit { background-color: #3c3c3c; color: white; border: 1px solid #555; padding: 3px; }
                QPushButton { background-color: #444; color: white; border: 1px solid #666; padding: 4px; border-radius: 3px; }
                QPushButton:hover { background-color: #555; }
                QLabel { color: white; }
                QSlider::groove:horizontal { height: 5px; background: #444; }
                QSlider::handle:horizontal { background: #4CAF50; width: 15px; margin: -5px 0; border-radius: 7px; }
                QScrollArea { border: none; }
                QCheckBox { color: white; }
                QSplitter::handle { background-color: #444; }
            """)
            self.figure.patch.set_facecolor('#2b2b2b')
            self.props_text.setStyleSheet("font-size: 13px; color: #ccc; line-height: 1.5;")
        else:
            self.setStyleSheet("""
                QMainWindow { background-color: #f5f5f5; }
                QGroupBox { font-weight: bold; margin-top: 1ex; }
                QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; padding: 0 3px; color: #333; }
                QPushButton { background-color: #e0e0e0; border: 1px solid #ccc; padding: 4px; border-radius: 3px; }
                QPushButton:hover { background-color: #d0d0d0; }
                QSplitter::handle { background-color: #ccc; }
            """)
            self.figure.patch.set_facecolor('white')
            self.props_text.setStyleSheet("font-size: 13px; color: #333; line-height: 1.5;")
            
        self.update_plot()

    def open_settings(self):
        dlg = SettingsDialog(self, self)
        dlg.exec()

    def on_mouse_move(self, event):
        if event.inaxes:
            self.coord_label.setText(f"鼠标坐标：x = {event.xdata:.3f}, y = {event.ydata:.3f}")
        else:
            self.coord_label.setText("鼠标坐标：")

    def on_scroll(self, event):
        if event.inaxes is None: return
        ax = event.inaxes
        base_scale = 1.2
        if event.button == 'up': scale_factor = 1 / base_scale
        elif event.button == 'down': scale_factor = base_scale
        else: return
            
        xlim = ax.get_xlim(); ylim = ax.get_ylim()
        xdata = event.xdata; ydata = event.ydata
        
        new_width = (xlim[1] - xlim[0]) * scale_factor
        new_height = (ylim[1] - ylim[0]) * scale_factor
        
        relx = (xlim[1] - xdata) / (xlim[1] - xlim[0])
        rely = (ylim[1] - ydata) / (ylim[1] - ylim[0])
        
        ax.set_xlim([xdata - new_width * (1 - relx), xdata + new_width * relx])
        ax.set_ylim([ydata - new_height * (1 - rely), ydata + new_height * rely])
        self.canvas.draw_idle()

    def _localize_toolbar(self):
        for action in self.toolbar.actions():
            text = action.text().strip()
            if text == "Home": action.setToolTip("主页（重置视图）")
            elif text == "Back": action.setToolTip("后退")
            elif text == "Forward": action.setToolTip("前进")
            elif text == "Pan": action.setToolTip("平移（按住左键拖拽图表）")
            elif text == "Zoom": action.setToolTip("框选放大（按住左键框选）")
            elif text == "Subplots": action.setToolTip("调整边距")
            elif text == "Save": action.setToolTip("保存图片到电脑")
            if text == "Subplots": self.toolbar.removeAction(action)

    def on_plot_clicked(self):
        try:
            xmin = float(self.xmin_edit.text())
            xmax = float(self.xmax_edit.text())
            if xmin >= xmax: raise ValueError("x 最小值必须小于最大值")
            self.xmin, self.xmax = xmin, xmax

            expr, x = parse_expression(self.input_edit.text())
            self.expr = expr
            self.x = x
            self.derivs = find_derivatives(expr, x, max_order=6)

            self.f_num = lambdify_safe(self.derivs[0], x)
            self.deriv_nums = []
            for d in self.derivs:
                try: self.deriv_nums.append(lambdify_safe(d, x))
                except Exception: self.deriv_nums.append(lambda xx: np.zeros_like(xx))

            self._rebuild_checkboxes()
            self.tangent_x = (self.xmin + self.xmax) / 2
            self.tangent_slider.setValue(500)
            self.update_plot()
        except Exception as e:
            QMessageBox.warning(self, "表达式错误", f"无法解析函数表达式：\n{e}")

    def _rebuild_checkboxes(self):
        for cb in self.deriv_checkboxes: cb.deleteLater()
        self.deriv_checkboxes = []
        while self.deriv_container_layout.count():
            item = self.deriv_container_layout.takeAt(0)
            w = item.widget()
            if w is not None: w.deleteLater()

        main_label = QLabel("主函数 f(x)（始终显示）")
        main_label.setStyleSheet("font-weight: bold;")
        self.deriv_container_layout.addWidget(main_label)

        self.deriv_visible = [True]
        for i in range(1, len(self.derivs)):
            cb = QCheckBox(f"显示 {i} 阶导数  f{'′' * i}(x)")
            cb.setChecked(True)
            cb.stateChanged.connect(self._on_checkbox_changed)
            self.deriv_container_layout.addWidget(cb)
            self.deriv_checkboxes.append(cb)
            self.deriv_visible.append(True)
        self.deriv_container_layout.addStretch()

    def _on_checkbox_changed(self):
        for i, cb in enumerate(self.deriv_checkboxes):
            self.deriv_visible[i + 1] = cb.isChecked()
        self.update_plot()

    def on_slider_changed(self, val):
        if self.expr is None: return
        t = val / 1000.0
        self.tangent_x = self.xmin + t * (self.xmax - self.xmin)
        self.update_plot()

    def _draw_empty(self):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.text(0.5, 0.5, "请输入函数表达式后点击【绘制 / 更新】",
                ha="center", va="center", transform=ax.transAxes, fontsize=14)
        ax.set_xticks([]); ax.set_yticks([])
        self.canvas.draw()

    def update_plot(self):
        if self.expr is None: return
        try:
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            
            if self.is_dark_mode:
                ax.set_facecolor('#2b2b2b')
                ax.tick_params(colors='white')
                ax.xaxis.label.set_color('white'); ax.yaxis.label.set_color('white'); ax.title.set_color('white')
                ax.grid(True, alpha=0.2, color='gray')
                for spine in ax.spines.values(): spine.set_color('white')
            else:
                ax.set_facecolor('white')
                ax.tick_params(colors='black')
                ax.xaxis.label.set_color('black'); ax.yaxis.label.set_color('black'); ax.title.set_color('black')
                ax.grid(True, alpha=0.3, color='gray')
                for spine in ax.spines.values(): spine.set_color('black')

            xs = np.linspace(self.xmin, self.xmax, 2000)
            ys_main = np.asarray(self.f_num(xs), dtype=float) + np.zeros_like(xs)
            if np.isfinite(ys_main).sum() < 10:
                QMessageBox.warning(self, "绘图失败", "该函数在所选范围内无有效数值。")
                return

            try: d2_num = self.deriv_nums[2] if len(self.deriv_nums) > 2 else None
            except Exception: d2_num = None
            if d2_num is not None:
                try:
                    ys2 = np.asarray(d2_num(xs), dtype=float) + np.zeros_like(xs)
                    ax.fill_between(xs, ys_main, 0, where=ys2 > 0, color=self.convex_color, alpha=0.15, label="凸（f''>0）")
                    ax.fill_between(xs, ys_main, 0, where=ys2 < 0, color=self.concave_color, alpha=0.15, label="凹（f''<0）")
                except Exception: pass

            plot_items = [("f(x)", ys_main, self.line_colors[0], 2.2)]
            for i in range(1, len(self.derivs)):
                if not self.deriv_visible[i]: continue
                try:
                    yi = np.asarray(self.deriv_nums[i](xs), dtype=float) + np.zeros_like(xs)
                    if np.isfinite(yi).sum() < 5: continue
                    color = self.line_colors[i % len(self.line_colors)]
                    plot_items.append((f"f{'′' * i}(x)", yi, color, 1.6))
                except Exception: continue

            for label, ys, color, lw in plot_items:
                ax.plot(xs, np.where(np.isfinite(ys), ys, np.nan), label=label, color=color, linewidth=lw)

            df_num = self.deriv_nums[1] if len(self.deriv_nums) > 1 else None
            extrema = []
            if df_num is not None:
                extrema = numeric_find_extrema(self.f_num, df_num, self.xmin, self.xmax)

            props_str = "<b>【最值点（范围内近似）】</b><br>"
            try:
                valid_y = ys_main[np.isfinite(ys_main)]
                if len(valid_y) > 0:
                    max_y = np.max(valid_y); min_y = np.min(valid_y)
                    max_x = xs[np.argmax(ys_main)]; min_x = xs[np.argmin(ys_main)]
                    props_str += f"极大值：({max_x:.2f}, {max_y:.2f})<br>"
                    props_str += f"极小值：({min_x:.2f}, {min_y:.2f})<br><br>"
            except Exception:
                props_str += "计算失败<br><br>"
                
            props_str += "<b>【驻点/极值点】</b><br>"
            if not extrema:
                props_str += "该范围内无驻点<br>"
            else:
                for rx, ry, kind in extrema:
                    name = {"max": "极大值", "min": "极小值", "inflection": "拐点"}.get(kind, "特殊")
                    props_str += f"{name}：x = {rx:.3f}, y = {ry:.3f}<br>"
            
            self.props_text.setText(props_str)

            if extrema:
                ex_x = [e[0] for e in extrema]
                ex_y = [e[1] for e in extrema]
                ax.scatter(ex_x, ex_y, color=self.extrema_color, s=60, marker="o", zorder=5, label="极值点（数值）")
                for (rx, ry, kind) in extrema:
                    name = {"max": "极大值", "min": "极小值", "inflection": "拐点"}.get(kind, "特殊")
                    ax.annotate(f"{name}\n({rx:.2f}, {ry:.2f})", xy=(rx, ry), xytext=(8, 8),
                                textcoords="offset points", fontsize=9, color=self.extrema_color,
                                bbox=dict(boxstyle="round,pad=0.2", fc="white" if not self.is_dark_mode else "#444", ec=self.extrema_color, alpha=0.8))

            tx = self.tangent_x
            try:
                ty = float(self.f_num(np.array([tx]))[0])
                h = 1e-5
                slope = float((self.f_num(np.array([tx + h]))[0] - self.f_num(np.array([tx - h]))[0]) / (2 * h))
                tline_x = np.linspace(self.xmin, self.xmax, 200)
                tline_y = slope * (tline_x - tx) + ty
                ax.plot(tline_x, tline_y, "--", color=self.tangent_color, linewidth=1.5, label="切线")
                ax.scatter([tx], [ty], color=self.tangent_color, s=80, marker="*", zorder=6, label="切点")
                self.tangent_label.setText(f"切点：x={tx:.3f}, y={ty:.3f}, 斜率={slope:.3f}")
            except Exception:
                self.tangent_label.setText("切点：无法计算")

            ax.axhline(0, color="gray" if not self.is_dark_mode else "white", linewidth=0.6, alpha=0.6)
            ax.axvline(0, color="gray" if not self.is_dark_mode else "white", linewidth=0.6, alpha=0.6)
            ax.set_xlabel("x"); ax.set_ylabel("y")
            ax.set_title(f"f(x) = {sp.sstr(self.expr)}")
            
            try:
                if len(valid_y) > 0:
                    med = np.median(valid_y)
                    spread = np.max(np.abs(valid_y - med))
                    if spread > 0 and np.isfinite(spread):
                        ax.set_ylim(med - max(spread, 1.0) * 2, med + max(spread, 1.0) * 2)
            except Exception: pass
            
            legend = ax.legend(loc="upper left", fontsize=8)
            if self.is_dark_mode and legend:
                legend.get_frame().set_facecolor('#2b2b2b')
                legend.get_frame().set_edgecolor('white')
                for text in legend.get_texts(): text.set_color("white")

            self.figure.tight_layout()
            self.canvas.draw()
        except Exception as e:
            traceback.print_exc()
            QMessageBox.warning(self, "绘图异常", f"绘图时出错：\n{e}")

def main():
    app = QApplication(sys.argv)
    # 给整个应用程序设置图标（任务栏显示的关键）
    app.setWindowIcon(MainWindow.create_icon(None))
    
    win = MainWindow()
    win.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
