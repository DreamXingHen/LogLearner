"""步骤二：数据解析面板 — Drain 解析。"""

import gc
import os
import logging
import datetime

logger = logging.getLogger(__name__)

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QPushButton, QLabel, QDoubleSpinBox, QSpinBox,
    QFileDialog, QMessageBox, QTableWidget, QTableWidgetItem,
    QHeaderView, QRadioButton, QButtonGroup,
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor

import pandas as pd
import numpy as np

from core.data_manager import DataManager
from core.drain_parser import DrainParser

from ui.components.progress import ProgressDialog


class Step2Drain(QWidget):
    """数据解析面板。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dm = DataManager()
        self.parser = None
        self._grouping_manually_set = False
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # 状态
        self.status_label = QLabel('未加载数据')
        self.status_label.setStyleSheet('font-weight: bold;')
        layout.addWidget(self.status_label)

        # Drain 参数配置
        self.drain_group = QGroupBox('Drain 参数')
        drain_layout = QVBoxLayout(self.drain_group)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel('相似度阈值:'))
        self.sim_th_spin = QDoubleSpinBox()
        self.sim_th_spin.setRange(0.01, 1.0)
        self.sim_th_spin.setSingleStep(0.05)
        self.sim_th_spin.setValue(0.4)
        row1.addWidget(self.sim_th_spin)

        row1.addWidget(QLabel('深度:'))
        self.depth_spin = QSpinBox()
        self.depth_spin.setRange(1, 10)
        self.depth_spin.setValue(4)
        row1.addWidget(self.depth_spin)

        row1.addWidget(QLabel('最大子节点:'))
        self.max_children_spin = QSpinBox()
        self.max_children_spin.setRange(10, 1000)
        self.max_children_spin.setValue(100)
        row1.addWidget(self.max_children_spin)
        drain_layout.addLayout(row1)

        layout.addWidget(self.drain_group)

        # 数据分组设置
        self.grouping_group = QGroupBox('数据分组设置')
        grouping_layout = QVBoxLayout(self.grouping_group)

        self.grouping_radio_group = QButtonGroup(self)

        fixed_row = QHBoxLayout()
        rb_fixed = QRadioButton('自行分组 每组')
        rb_fixed.setChecked(True)
        self.grouping_radio_group.addButton(rb_fixed, 1)
        fixed_row.addWidget(rb_fixed)
        self.group_size_spin = QSpinBox()
        self.group_size_spin.setRange(1, 100000)
        self.group_size_spin.setValue(100)
        self.group_size_spin.setEnabled(True)
        fixed_row.addWidget(self.group_size_spin)
        fixed_row.addWidget(QLabel('行'))
        fixed_row.addStretch()
        grouping_layout.addLayout(fixed_row)

        rb_hdfs = QRadioButton('已有分组 (HDFS) 自动提取 block_id')
        self.grouping_radio_group.addButton(rb_hdfs, 2)
        grouping_layout.addWidget(rb_hdfs)

        self.grouping_radio_group.buttonClicked.connect(self._on_grouping_changed)

        self.grouping_hint_label = QLabel('')
        self.grouping_hint_label.setStyleSheet('color: orange; font-size: 11px;')
        self.grouping_hint_label.setWordWrap(True)
        grouping_layout.addWidget(self.grouping_hint_label)

        layout.addWidget(self.grouping_group)

        # 按钮区
        btn_layout = QHBoxLayout()

        self.btn_precheck = QPushButton('预解析验证')
        self.btn_precheck.clicked.connect(self._precheck)
        btn_layout.addWidget(self.btn_precheck)

        self.btn_parse = QPushButton('开始解析')
        self.btn_parse.clicked.connect(self._parse)
        btn_layout.addWidget(self.btn_parse)

        self.btn_save = QPushButton('保存模型')
        self.btn_save.clicked.connect(self._save_model)
        self.btn_save.setEnabled(False)
        btn_layout.addWidget(self.btn_save)

        self.btn_save_csv = QPushButton('导出CSV')
        self.btn_save_csv.clicked.connect(self._save_csv)
        self.btn_save_csv.setEnabled(False)
        btn_layout.addWidget(self.btn_save_csv)

        self.btn_load = QPushButton('加载模型')
        self.btn_load.clicked.connect(self._load_model)
        btn_layout.addWidget(self.btn_load)

        btn_layout.addStretch()
        layout.addLayout(btn_layout)

        # 预览表格
        preview_group = QGroupBox('解析结果预览')
        preview_layout = QVBoxLayout(preview_group)
        self.result_table = QTableWidget()
        self.result_table.setColumnCount(4)
        self.result_table.setHorizontalHeaderLabels(['行号', '模板ID', '模板内容', '参数'])
        self.result_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.result_table.setAlternatingRowColors(True)
        self.result_table.verticalHeader().setVisible(False)
        header = self.result_table.horizontalHeader()
        header.setStretchLastSection(True)
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        preview_layout.addWidget(self.result_table)
        layout.addWidget(preview_group)

    def _on_grouping_changed(self):
        """分组模式切换时更新UI"""
        mode = self.grouping_radio_group.checkedId()
        self.group_size_spin.setEnabled(mode == 1)  # 仅自行分组时可编辑
        self._grouping_manually_set = True
        # 切换分组模式后需重新解析
        if self.dm.is_parsed:
            self.status_label.setText('已切换分组模式，请重新解析数据')
            self.status_label.setStyleSheet('color: orange; font-weight: bold;')

    def _get_grouping_mode(self):
        """返回当前选择的分组模式"""
        mode_id = self.grouping_radio_group.checkedId()
        if mode_id == 1:
            return 'fixed'
        else:
            return 'hdfs'

    def _inject_group_id(self, df):
        """根据分组模式给 DataFrame 添加 GroupId 列"""
        mode = self._get_grouping_mode()
        if mode is None:
            self.dm.grouping_mode = None
            return df
        elif mode == 'fixed':
            group_size = self.group_size_spin.value()
            df['GroupId'] = np.arange(len(df)) // group_size
            self.dm.grouping_mode = 'fixed'
            logger.info(f"自行分组完成 | 每组 {group_size} 行, 共 {df['GroupId'].nunique()} 组")
        elif mode == 'hdfs':
            from core.log_reader import extract_block_id
            df['GroupId'] = df['RawContent'].apply(extract_block_id)
            n_with = df['GroupId'].notna().sum()
            n_without = df['GroupId'].isna().sum()
            self.dm.grouping_mode = 'hdfs'
            logger.info(f"HDFS分组完成 | 有block_id: {n_with} 行, 无block_id: {n_without} 行")
        return df

    def check_prerequisites(self) -> bool:
        if self.dm.raw_logs is None and self.dm.parsed_logs is None:
            self.status_label.setText('⚠ 请先在步骤一加载日志数据')
            self.status_label.setStyleSheet('color: red; font-weight: bold;')
            return False

        # 步骤一使用了按块标签 → 提示使用已有分组
        if self.dm.label_mode == 'file_blockid':
            self.grouping_hint_label.setText('⚠ 步骤一使用了"按块标签"，建议选择"已有分组 (HDFS)"以保持分组逻辑与标签逻辑一致')
            if not self._grouping_manually_set:
                self.grouping_radio_group.button(2).setChecked(True)
        else:
            self.grouping_hint_label.setText('')
        if self.dm.is_parsed:
            self.status_label.setText(f'✓ 数据已解析 ({len(self.dm.parsed_logs)} 行, Drain)')
            self.status_label.setStyleSheet('color: green; font-weight: bold;')
        else:
            self.status_label.setText(f'✓ 已加载 {len(self.dm.raw_logs)} 条原始数据，等待解析')
            self.status_label.setStyleSheet('color: orange; font-weight: bold;')
        return True

    def _get_lines(self):
        if self.dm.raw_logs is not None:
            return self.dm.raw_logs['RawContent'].tolist()
        if self.dm.parsed_logs is not None and 'RawContent' in self.dm.parsed_logs.columns:
            return self.dm.parsed_logs['RawContent'].tolist()
        return []

    def _create_parser(self):
        self.parser = DrainParser(
            sim_th=self.sim_th_spin.value(),
            depth=self.depth_spin.value(),
            max_children=self.max_children_spin.value(),
        )

    def _precheck(self):
        self._precheck_drain()

    def _precheck_drain(self):
        lines = self._get_lines()
        if not lines:
            QMessageBox.warning(self, '提示', '没有日志数据')
            return

        self._create_parser()
        result = self.parser.pre_check(lines, sample_size=100)

        msg = (
            f"采样行数: {result['sample_size']}\n"
            f"含变量模板占比: {result['variable_ratio']:.1%}\n"
            f"模板簇数量: {result['cluster_count']}\n"
            f"错误数量: {result.get('error_count', 0)}\n"
        )
        if result['is_good']:
            QMessageBox.information(self, '预解析验证', msg + '\n✓ 模板质量良好')
        else:
            QMessageBox.warning(self, '预解析验证', msg + '\n⚠ 模板质量较差，建议调整参数')

    def _parse(self):
        self._parse_drain()

    def _parse_drain(self):
        lines = self._get_lines()
        if not lines:
            QMessageBox.warning(self, '提示', '没有日志数据')
            return

        if len(lines) > 10000:
            reply = QMessageBox.question(
                self, '确认',
                f'共 {len(lines)} 行，解析可能需要较长时间。继续？',
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

        logger.info(f"Drain解析参数 | sim_th={self.sim_th_spin.value()}, depth={self.depth_spin.value()}, max_children={self.max_children_spin.value()}")

        self._create_parser()
        logger.info(f"解析器实例化完成 | sim_th={self.parser.sim_th}")
        progress = ProgressDialog('Drain 解析中...', len(lines), self)
        progress.show()

        result = self.parser.parse(lines, progress_callback=progress.callback)

        progress.close()

        if result is None:
            QMessageBox.information(self, '已取消', '解析操作已取消')
            return

        source = self.dm.raw_logs if self.dm.raw_logs is not None else self.dm.parsed_logs
        parsed = source.reset_index(drop=True)
        parsed['TemplateId'] = result['TemplateId'].values
        parsed['Template'] = result['Template'].values
        parsed['Parameters'] = result['Parameters'].values

        parsed = self._inject_group_id(parsed)

        self.dm.parsed_logs = parsed
        self.dm.raw_logs = None
        gc.collect()
        self.dm.is_parsed = True

        logger.info("=" * 60)
        logger.info("Drain解析完成")
        logger.info(f"解析结果形状: {parsed.shape}")
        logger.info(f"列名: {parsed.columns.tolist()}")
        logger.info(f"模板数量: {result['TemplateId'].nunique()}")
        logger.info(f"前5个模板示例:")
        for i, tid in enumerate(parsed['TemplateId'].unique()[:5]):
            template = parsed[parsed['TemplateId'] == tid]['Template'].iloc[0]
            logger.info(f"  模板{tid}: {template}")
        logger.info(f"前3行Parameters示例:")
        for i, params in enumerate(parsed['Parameters'].head(3).tolist()):
            logger.info(f"  第{i+1}行: {params}")
        logger.info("=" * 60)

        self.btn_save.setEnabled(True)
        self.btn_save_csv.setEnabled(True)

        self._update_preview_drain(result)
        self.status_label.setText(f'✓ Drain 解析完成: {len(result)} 行, {result["TemplateId"].nunique()} 个模板')
        self.status_label.setStyleSheet('color: green; font-weight: bold;')

    def _update_preview_drain(self, df: pd.DataFrame):
        preview = df.head(100)
        self.result_table.clearContents()
        self.result_table.setColumnCount(4)
        self.result_table.setHorizontalHeaderLabels(['行号', '模板ID', '模板内容', '参数'])
        self.result_table.setRowCount(len(preview))
        for row_idx in range(len(preview)):
            row_data = preview.iloc[row_idx]
            self.result_table.setItem(row_idx, 0, QTableWidgetItem(str(row_idx + 1)))
            self.result_table.setItem(row_idx, 1, QTableWidgetItem(str(row_data.get('TemplateId', ''))))

            template = str(row_data.get('Template', ''))
            if len(template) > 100:
                template = template[:100] + '...'
            self.result_table.setItem(row_idx, 2, QTableWidgetItem(template))

            params = row_data.get('Parameters', [])
            param_str = ', '.join(str(p) for p in params) if isinstance(params, list) else str(params)
            if len(param_str) > 80:
                param_str = param_str[:80] + '...'
            self.result_table.setItem(row_idx, 3, QTableWidgetItem(param_str))

    def _save_model(self):
        self._save_drain_model()

    def _save_drain_model(self):
        if self.parser is None:
            QMessageBox.warning(self, '提示', '请先解析数据')
            return
        dir_path = QFileDialog.getExistingDirectory(self, '选择保存目录')
        if not dir_path:
            return
        self.parser.save_model(dir_path)
        QMessageBox.information(self, '保存成功', f'模型已保存到: {dir_path}')

    def _save_csv(self):
        if self.dm.parsed_logs is None:
            QMessageBox.warning(self, '提示', '没有可导出的数据')
            return

        base_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'drain预处理csv')
        os.makedirs(base_dir, exist_ok=True)

        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'parsed_{timestamp}.csv'
        filepath = os.path.join(base_dir, filename)

        self.dm.parsed_logs.to_csv(filepath, index=False, encoding='utf-8-sig')
        QMessageBox.information(self, '导出成功', f'CSV已保存到: {filepath}')

    def _load_model(self):
        dir_path = QFileDialog.getExistingDirectory(self, '选择模型目录')
        if not dir_path:
            return
        self._create_parser()
        try:
            result = self.parser.load_model(dir_path)
            QMessageBox.information(self, '加载成功', f'模板簇数量: {result["cluster_count"]}')
        except ValueError as e:
            QMessageBox.warning(self, '配置不匹配', str(e))
