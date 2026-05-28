"""时间线图表组件 — 基于 Matplotlib 嵌入 PyQt5。"""

import numpy as np
import pandas as pd

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


class TimelineChart(FigureCanvas):
    """异常检测时间线图表。"""

    DOWNSAMPLE_THRESHOLD = 50000
    SCATTER_LIMIT = 5000

    def __init__(self, parent=None, figsize=(10, 3)):
        self.fig = Figure(figsize=figsize, dpi=100)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)

    def update_data(self, df: pd.DataFrame):
        """更新图表。"""
        self.ax.clear()

        if df is None or len(df) == 0:
            self.draw()
            return

        # 组级数据无行号，按组索引作为 x 轴
        if 'LineId' not in df.columns:
            line_ids = np.arange(len(df))
        else:
            line_ids = df['LineId'].values
        scores = df['Score'].values
        if 'ContextType' in df.columns:
            context_types = df['ContextType'].values
        else:
            context_types = np.array([''] * len(df))

        # 灰色折线背景
        if len(line_ids) > self.DOWNSAMPLE_THRESHOLD:
            step = len(line_ids) // self.DOWNSAMPLE_THRESHOLD
            plot_ids = line_ids[::step]
            plot_scores = scores[::step]
        else:
            plot_ids = line_ids
            plot_scores = scores

        self.ax.plot(plot_ids, plot_scores, color='gray', alpha=0.3, linewidth=0.5)

        # 散点（降采样，避免海量点拖垮 matplotlib）
        core_mask = context_types == 'core'
        ctx_mask = context_types == 'context'

        def _downsample(arr, mask, limit):
            n = mask.sum()
            if n <= limit:
                return arr[mask]
            step = n // limit
            return arr[mask][::step]

        if core_mask.any():
            core_ids = _downsample(line_ids, core_mask, self.SCATTER_LIMIT)
            core_scores = _downsample(scores, core_mask, self.SCATTER_LIMIT)
            self.ax.scatter(
                core_ids, core_scores,
                c='red', s=30, zorder=5, label='核心异常',
                edgecolors='darkred', linewidths=0.5,
            )
        if ctx_mask.any():
            ctx_ids = _downsample(line_ids, ctx_mask, self.SCATTER_LIMIT)
            ctx_scores = _downsample(scores, ctx_mask, self.SCATTER_LIMIT)
            self.ax.scatter(
                ctx_ids, ctx_scores,
                c='#FFD700', s=15, zorder=4, label='上下文',
                edgecolors='darkgoldenrod', linewidths=0.3,
            )

        self.ax.set_xlabel('Group Index' if 'LineId' not in df.columns else 'LineId')
        self.ax.set_ylabel('Score')
        self.ax.set_ylim(-0.05, 1.05)
        self.ax.legend(loc='upper right', fontsize=8)
        self.fig.tight_layout()
        self.draw()

    def clear(self):
        self.ax.clear()
        self.draw()
