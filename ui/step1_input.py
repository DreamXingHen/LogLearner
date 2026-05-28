"""步骤一：日志输入面板。"""

import os
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QPushButton, QLabel, QRadioButton, QButtonGroup,
    QLineEdit, QTextEdit, QFileDialog, QMessageBox,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QComboBox, QCheckBox,
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor

from core.data_manager import DataManager
from core.log_reader import read_log_files, read_text_input


class Step1Input(QWidget):
    """日志输入面板。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dm = DataManager()
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # --- 文件输入区 ---
        file_group = QGroupBox('日志文件')
        file_layout = QVBoxLayout(file_group)

        btn_layout = QHBoxLayout()
        self.btn_file = QPushButton('选择文件')
        self.btn_file.clicked.connect(self._select_files)
        btn_layout.addWidget(self.btn_file)

        self.btn_paste = QPushButton('粘贴文本')
        self.btn_paste.clicked.connect(self._toggle_paste)
        btn_layout.addWidget(self.btn_paste)

        self.btn_parsed_csv = QPushButton('加载预处理数据(csv)')
        self.btn_parsed_csv.clicked.connect(self._load_parsed_csv)
        btn_layout.addWidget(self.btn_parsed_csv)

        btn_layout.addStretch()
        file_layout.addLayout(btn_layout)

        self.file_label = QLabel('未选择文件')
        file_layout.addWidget(self.file_label)

        # 粘贴区域（默认隐藏）
        self.paste_edit = QTextEdit()
        self.paste_edit.setPlaceholderText('在此粘贴日志文本...')
        self.paste_edit.setMaximumHeight(150)
        self.paste_edit.setVisible(False)
        file_layout.addWidget(self.paste_edit)

        self.btn_read_paste = QPushButton('读取粘贴文本')
        self.btn_read_paste.clicked.connect(self._read_paste)
        self.btn_read_paste.setVisible(False)
        file_layout.addWidget(self.btn_read_paste)

        layout.addWidget(file_group)

        # --- 标签配置区 ---
        label_group = QGroupBox('标签配置')
        label_layout = QVBoxLayout(label_group)

        self.label_radio_group = QButtonGroup(self)
        radios = [
            ('无标签', 'none'),
            ('标签文件（按行）', 'file_line'),
            ('标签文件（按块）', 'file_blockid'),
            ('内嵌规则', 'embedded'),
            ('CSV列', 'csv_col'),
        ]
        for i, (text, mode) in enumerate(radios):
            rb = QRadioButton(text)
            self.label_radio_group.addButton(rb, i)
            rb.setProperty('mode', mode)
            label_layout.addWidget(rb)
            if i == 0:
                rb.setChecked(True)

        self.label_radio_group.buttonClicked.connect(self._on_label_mode_changed)

        # 标签参数区
        self.label_params_widget = QWidget()
        self.label_params_layout = QVBoxLayout(self.label_params_widget)
        self.label_params_layout.setContentsMargins(0, 0, 0, 0)
        label_layout.addWidget(self.label_params_widget)

        layout.addWidget(label_group)

        # --- 预览表格 ---
        preview_group = QGroupBox('数据预览')
        preview_layout = QVBoxLayout(preview_group)
        self.status_label = QLabel('状态: 未加载')
        self.status_label.setStyleSheet('color: gray; font-weight: bold;')
        preview_layout.addWidget(self.status_label)

        self.preview_table = QTableWidget()
        self.preview_table.setColumnCount(3)
        self.preview_table.setHorizontalHeaderLabels(['行号', '原始内容', '标签'])
        self.preview_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.preview_table.setAlternatingRowColors(True)
        self.preview_table.verticalHeader().setVisible(False)
        header = self.preview_table.horizontalHeader()
        header.setStretchLastSection(True)
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        preview_layout.addWidget(self.preview_table)

        layout.addWidget(preview_group)

    def _clear_label_params(self):
        while self.label_params_layout.count():
            item = self.label_params_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()

    def _on_label_mode_changed(self):
        self._clear_label_params()
        mode = self.label_radio_group.checkedButton().property('mode')
        if mode == 'file_line' or mode == 'file_blockid':
            row = QHBoxLayout()
            self.label_file_edit = QLineEdit()
            self.label_file_edit.setPlaceholderText('标签文件路径...')
            row.addWidget(self.label_file_edit)
            btn = QPushButton('浏览')
            btn.clicked.connect(self._browse_label_file)
            row.addWidget(btn)
            self.label_params_layout.addLayout(row)
        elif mode == 'embedded':
            self.label_pattern_edit = QLineEdit()
            self.label_pattern_edit.setPlaceholderText('正则表达式 (匹配为异常)')
            self.label_params_layout.addWidget(self.label_pattern_edit)
        elif mode == 'csv_col':
            if self.dm.raw_logs is None:
                hint = QLabel('请先加载CSV文件，再选择标签列')
                hint.setStyleSheet('color: gray; font-size: 11px;')
                self.label_params_layout.addWidget(hint)
            else:
                self.label_col_combo = QComboBox()
                self.label_col_combo.addItems(self.dm.raw_logs.columns.tolist())
                self.label_params_layout.addWidget(self.label_col_combo)

    def _browse_label_file(self):
        fp, _ = QFileDialog.getOpenFileName(self, '选择标签文件', '', 'CSV (*.csv);;所有文件 (*)')
        if fp:
            self.label_file_edit.setText(fp)

    def _select_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, '选择日志文件', '',
            '日志文件 (*.txt *.log *.csv *.json *.jsonl);;所有文件 (*)'
        )
        if not files:
            return

        # 大文件确认
        total_size = sum(os.path.getsize(f) for f in files)
        if total_size > 50 * 1024 * 1024:
            reply = QMessageBox.question(
                self, '大文件确认',
                f'文件总大小 {total_size / 1024 / 1024:.1f} MB，可能需要较长时间加载。继续？',
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

        self._load_files(files)

    def _load_files(self, files: list[str]):
        self.status_label.setText('状态: 正在加载...')
        self.status_label.setStyleSheet('color: orange; font-weight: bold;')

        label_config = self._get_label_config()

        try:
            df = read_log_files(files, label_config)
        except Exception as e:
            QMessageBox.critical(self, '加载失败', str(e))
            self.status_label.setText('状态: 加载失败')
            self.status_label.setStyleSheet('color: red; font-weight: bold;')
            return

        self.dm.clear_all()
        self.dm.raw_logs = df

        logger.info("=" * 60)
        logger.info("数据加载完成")
        logger.info(f"数据形状: {df.shape}")
        logger.info(f"数据列名: {df.columns.tolist()}")
        logger.info(f"数据类型:\n{df.dtypes}")
        logger.info(f"数据前3行预览:\n{df.head(3)}")
        logger.info("=" * 60)

        # 判断 has_labels：数据中已有Label列时自动识别
        self.dm.label_mode = label_config['mode'] if label_config else 'none'
        if 'Label' in df.columns and df['Label'].notna().any():
            self.dm.has_labels = True
            logger.info(f"检测到Label列，异常样本数: {len(df[df['Label'] == 1])}")
        # 判断 has_timestamp
        if 'Timestamp' in df.columns and df['Timestamp'].notna().any():
            self.dm.has_timestamp = True
            logger.info("检测到Timestamp列")

        # 自动检测分组模式：如果数据已有 GroupId 列，推断分组模式
        if 'GroupId' in df.columns:
            sample_ids = df['GroupId'].dropna().head(10)
            is_hdfs = any(str(gid).startswith('blk_') for gid in sample_ids if isinstance(gid, str))
            if is_hdfs:
                self.dm.grouping_mode = 'hdfs'
                logger.info("检测到GroupId列(HDFS block_id格式)，自动设置分组模式为 HDFS")

        # 若当前为 csv_col 模式，文件已加载，刷新 ComboBox
        if self.label_radio_group.checkedButton().property('mode') == 'csv_col':
            self._clear_label_params()
            if hasattr(self, 'label_col_combo'):
                del self.label_col_combo
            self.label_col_combo = QComboBox()
            self.label_col_combo.addItems(df.columns.tolist())
            self.label_params_layout.addWidget(self.label_col_combo)

        # 判断预解析 CSV
        if 'TemplateId' in df.columns:
            self.dm.parsed_logs = df
            self.dm.is_parsed = True
            logger.info("检测到预解析数据（Drain模式）")
            if 'Parameters' in df.columns:
                logger.info("检测到Parameters列，前3个参数示例:")
                for i, params in enumerate(df['Parameters'].head(3).tolist()):
                    logger.info(f"  第{i+1}行: {params}")

        self.file_label.setText(f'已加载: {", ".join(os.path.basename(f) for f in files)}')
        self._update_preview(df)
        self.status_label.setText(f'状态: 已加载 {len(df)} 条数据')
        self.status_label.setStyleSheet('color: green; font-weight: bold;')

    def _load_parsed_csv(self):
        fp, _ = QFileDialog.getOpenFileName(
            self,
            '选择已解析数据',
            '',
            'CSV文件 (*.csv);;所有文件 (*)'
        )
        if not fp:
            return

        # 加载 CSV
        self._load_files([fp])

    def _toggle_paste(self):
        visible = not self.paste_edit.isVisible()
        self.paste_edit.setVisible(visible)
        self.btn_read_paste.setVisible(visible)

    def _read_paste(self):
        text = self.paste_edit.toPlainText().strip()
        if not text:
            QMessageBox.warning(self, '提示', '请先粘贴日志文本')
            return
        df = read_text_input(text)
        self.dm.clear_all()
        self.dm.raw_logs = df
        if 'Timestamp' in df.columns and df['Timestamp'].notna().any():
            self.dm.has_timestamp = True
        self.file_label.setText(f'已加载粘贴文本 ({len(df)} 行)')
        self._update_preview(df)
        self.status_label.setText(f'状态: 已加载 {len(df)} 条数据')
        self.status_label.setStyleSheet('color: green; font-weight: bold;')

    def _get_label_config(self) -> dict:
        mode = self.label_radio_group.checkedButton().property('mode')
        config = {'mode': mode}
        if mode == 'file_line' or mode == 'file_blockid':
            config['file_path'] = self.label_file_edit.text()
        elif mode == 'embedded':
            config['pattern'] = self.label_pattern_edit.text()
        elif mode == 'csv_col':
            if self.label_col_combo.currentText():
                config['column'] = self.label_col_combo.currentText()
        return config

    def _update_preview(self, df):
        preview = df.head(50)
        self.preview_table.setRowCount(len(preview))
        cols = ['LineId', 'RawContent']
        has_label = 'Label' in preview.columns

        for row_idx in range(len(preview)):
            row_data = preview.iloc[row_idx]
            self.preview_table.setItem(row_idx, 0, QTableWidgetItem(str(row_data.get('LineId', ''))))

            content = str(row_data.get('RawContent', ''))
            if len(content) > 150:
                content = content[:150] + '...'
            self.preview_table.setItem(row_idx, 1, QTableWidgetItem(content))

            if has_label:
                label_val = row_data.get('Label', '')
                item = QTableWidgetItem(str(label_val) if str(label_val) != 'nan' else '')
                if label_val == 1:
                    item.setBackground(QColor(255, 200, 200))
                self.preview_table.setItem(row_idx, 2, item)

    def check_prerequisites(self) -> bool:
        if self.dm.raw_logs is None:
            return True  # step1 无前置条件
        return True
