"""虚拟滚动结果表格 — QTableView + QAbstractTableModel 按需渲染。"""

from PyQt5.QtWidgets import QTableView, QHeaderView, QAbstractItemView
from PyQt5.QtCore import Qt, QAbstractTableModel, QModelIndex
from PyQt5.QtGui import QColor

import pandas as pd


class _LogTableModel(QAbstractTableModel):
    """日志检测结果的只读模型，按需向视图提供数据。"""

    COLUMNS = ['LineId', 'GroupId', 'ContextType', 'Prediction', 'Score', 'RawContent']
    COLUMNS_GROUP = ['GroupId', 'GroupSize', 'Prediction', 'Score', 'Label']
    HEADERS_GROUP = ['分组ID', '组行数', '预测', '分数', '标签']

    def __init__(self, parent=None):
        super().__init__(parent)
        self._df = pd.DataFrame()
        self._is_group = False

    def set_data(self, df: pd.DataFrame):
        """替换模型数据并通知视图刷新。"""
        self.beginResetModel()
        self._df = df
        self._is_group = False
        self.endResetModel()

    def set_data_group(self, df: pd.DataFrame):
        """替换为组级数据。"""
        self.beginResetModel()
        self._df = df
        self._is_group = True
        self.endResetModel()

    def _columns(self):
        return self.COLUMNS_GROUP if self._is_group else self.COLUMNS

    # ---- QAbstractTableModel 接口 ----

    def rowCount(self, parent=QModelIndex()):
        return len(self._df) if not parent.isValid() else 0

    def columnCount(self, parent=QModelIndex()):
        return len(self._columns()) if not parent.isValid() else 0

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None

        row = index.row()
        col = index.column()
        col_name = self._columns()[col]

        if role == Qt.DisplayRole:
            val = self._df.iloc[row].get(col_name, '')
            if col_name == 'Score':
                return f"{val:.4f}" if pd.notna(val) else ''
            if col_name == 'Prediction':
                return '异常' if val == 1 else '正常'
            if col_name == 'Label':
                return '异常' if val == 1 else ('正常' if val == 0 else str(val))
            if col_name == 'GroupId':
                s = str(val) if pd.notna(val) else '-'
                return s[:30] + '...' if len(s) > 30 else s
            if col_name == 'GroupSize':
                return str(int(val)) if pd.notna(val) else ''
            if col_name == 'RawContent':
                text = str(val)
                return text[:100] + '...' if len(text) > 100 else text
            return str(val) if pd.notna(val) else ''

        if role == Qt.BackgroundRole:
            is_anomaly = self._df.iloc[row].get('Prediction', 0) == 1
            if is_anomaly:
                return QColor(255, 230, 230)

        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            if self._is_group:
                return self.HEADERS_GROUP[section] if section < len(self.HEADERS_GROUP) else ''
            headers = ['行号', '分组ID', '类型', '预测', '分数', '原始内容']
            return headers[section] if section < len(headers) else ''
        return str(section + 1)


class VirtualResultTable(QTableView):
    """按需渲染的高性能检测结果表格。"""

    COLUMNS = _LogTableModel.COLUMNS
    HEADERS = ['行号', '分组ID', '类型', '预测', '分数', '原始内容']
    TRUNCATE_LEN = 100

    def __init__(self, parent=None):
        super().__init__(parent)
        self._model = _LogTableModel(self)
        self.setModel(self._model)

        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setAlternatingRowColors(True)
        self.verticalHeader().setVisible(False)
        self.setSortingEnabled(False)

        header = self.horizontalHeader()
        header.setStretchLastSection(True)
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeToContents)

        self._df = None

    def update_data(self, df: pd.DataFrame):
        """更新表格数据。core 行置顶按分数降序，其余行随后。"""
        if df is None or len(df) == 0:
            self._model.set_data(pd.DataFrame())
            return

        self._df = df.copy()

        # 排序: core → context → normal，同类按 Score 降序
        core = df[df['ContextType'] == 'core'].sort_values('Score', ascending=False)
        context = df[df['ContextType'] == 'context'].sort_values('Score', ascending=False)
        normal = df[df['ContextType'] == '']
        display_df = pd.concat([core, context, normal], ignore_index=True)

        self._model.set_data(display_df)
        self._setup_header_stretch(row_mode=True)

    def update_data_group(self, df: pd.DataFrame):
        """更新组级表格数据。异常组置顶按 Score 降序。"""
        if df is None or len(df) == 0:
            self._model.set_data_group(pd.DataFrame())
            return

        self._df = df.copy()

        anomaly = df[df['Prediction'] == 1].sort_values('Score', ascending=False)
        normal = df[df['Prediction'] == 0]
        display_df = pd.concat([anomaly, normal], ignore_index=True)

        self._model.set_data_group(display_df)
        self._setup_header_stretch(row_mode=False)

    def _setup_header_stretch(self, row_mode=True):
        """根据模式设置列宽策略。"""
        header = self.horizontalHeader()
        if row_mode:
            header.setStretchLastSection(True)
            header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
            header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
            header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
            header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
            header.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        else:
            header.setStretchLastSection(True)
            for i in range(len(_LogTableModel.COLUMNS_GROUP)):
                header.setSectionResizeMode(i, QHeaderView.ResizeToContents)

    def get_displayed_data(self) -> pd.DataFrame | None:
        return self._df
