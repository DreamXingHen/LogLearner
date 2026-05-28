"""结果表格组件。"""

from PyQt5.QtWidgets import QTableWidget, QTableWidgetItem, QHeaderView
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor

import pandas as pd


class ResultTable(QTableWidget):
    """高性能检测结果表格。"""

    COLUMNS = ['LineId', 'ContextType', 'Prediction', 'Score', 'RawContent']
    HEADERS = ['行号', '类型', '预测', '分数', '原始内容']
    MAX_ROWS = 1000
    TRUNCATE_LEN = 100

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setColumnCount(len(self.COLUMNS))
        self.setHorizontalHeaderLabels(self.HEADERS)
        self.setEditTriggers(QTableWidget.NoEditTriggers)
        self.setSelectionBehavior(QTableWidget.SelectRows)
        self.setAlternatingRowColors(True)
        self.verticalHeader().setVisible(False)
        header = self.horizontalHeader()
        header.setStretchLastSection(True)
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self._df = None

    def update_data(self, df: pd.DataFrame):
        """更新表格数据。core 行置顶，按分数降序。"""
        if df is None or len(df) == 0:
            self.setRowCount(0)
            return

        self._df = df.copy()

        # 排序: core 行优先，按 Score 降序
        core = df[df['ContextType'] == 'core'].sort_values('Score', ascending=False)
        context = df[df['ContextType'] == 'context'].sort_values('Score', ascending=False)
        normal = df[df['ContextType'] == '']

        # 截断：core 行不限，context+normal 限 1000
        n_core = len(core)
        n_other = self.MAX_ROWS - n_core if n_core < self.MAX_ROWS else 0
        if n_core >= self.MAX_ROWS:
            other = pd.concat([context, normal]).head(0)
        else:
            other = pd.concat([context, normal]).head(n_other)

        display_df = pd.concat([core, other])
        total_rows = len(display_df)

        self.setRowCount(total_rows)
        self.setSortingEnabled(False)
        self.setUpdatesEnabled(False)

        try:
            for row_idx in range(total_rows):
                row_data = display_df.iloc[row_idx]
                is_anomaly = row_data.get('Prediction', 0) == 1

                for col_idx, col_name in enumerate(self.COLUMNS):
                    val = row_data.get(col_name, '')
                    if col_name == 'RawContent':
                        text = str(val)
                        if len(text) > self.TRUNCATE_LEN:
                            text = text[:self.TRUNCATE_LEN] + '...'
                    elif col_name == 'Score':
                        text = f"{val:.4f}" if pd.notna(val) else ''
                    elif col_name == 'Prediction':
                        text = '异常' if val == 1 else '正常'
                    else:
                        text = str(val) if pd.notna(val) else ''

                    item = QTableWidgetItem(text)
                    if is_anomaly:
                        item.setBackground(QColor(255, 230, 230))
                    self.setItem(row_idx, col_idx, item)
        finally:
            self.setUpdatesEnabled(True)

        self.setSortingEnabled(True)

    def get_displayed_data(self) -> pd.DataFrame | None:
        return self._df
