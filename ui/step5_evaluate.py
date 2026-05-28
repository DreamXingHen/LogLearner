"""步骤五：结果验证面板 — 块级策略 UI。"""

import logging
logger = logging.getLogger(__name__)

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QPushButton, QLabel, QMessageBox, QFrame,
)
from PyQt5.QtCore import Qt

from core.data_manager import DataManager
from core.evaluator import Evaluator


class Step5Evaluate(QWidget):
    """结果验证面板。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dm = DataManager()
        self.evaluator = Evaluator()
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # 状态
        self.status_label = QLabel('未检测')
        self.status_label.setStyleSheet('font-weight: bold;')
        layout.addWidget(self.status_label)

        # 验证按钮
        self.btn_evaluate = QPushButton('开始验证')
        self.btn_evaluate.clicked.connect(self._evaluate)
        layout.addWidget(self.btn_evaluate)

        # 块级指标（主区域，大号粗体）
        self.block_group = QGroupBox('块级指标')
        block_group = self.block_group
        block_layout = QVBoxLayout(block_group)

        self.block_labels = {}
        metrics = [
            ('F1', 'f1'), ('Precision', 'precision'), ('Recall', 'recall'),
            ('FPR', 'fpr'), ('TP', 'tp'), ('TN', 'tn'), ('FP', 'fp'), ('FN', 'fn'),
        ]
        grid_row = QHBoxLayout()
        for label, key in metrics:
            frame = QFrame()
            frame_layout = QVBoxLayout(frame)
            frame_layout.setContentsMargins(5, 5, 5, 5)
            name_label = QLabel(label)
            name_label.setStyleSheet('font-size: 12px; color: #666;')
            name_label.setAlignment(Qt.AlignCenter)
            value_label = QLabel('--')
            value_label.setStyleSheet('font-size: 24px; font-weight: bold;')
            value_label.setAlignment(Qt.AlignCenter)
            frame_layout.addWidget(name_label)
            frame_layout.addWidget(value_label)
            grid_row.addWidget(frame)
            self.block_labels[key] = value_label
        block_layout.addLayout(grid_row)

        layout.addWidget(block_group)

        # 混淆矩阵
        cm_group = QGroupBox('混淆矩阵（块级）')
        cm_layout = QVBoxLayout(cm_group)
        self.cm_label = QLabel('')
        self.cm_label.setAlignment(Qt.AlignCenter)
        self.cm_label.setStyleSheet('font-size: 14px; font-family: monospace;')
        cm_layout.addWidget(self.cm_label)
        layout.addWidget(cm_group)

        layout.addStretch()

    def check_prerequisites(self) -> bool:
        if not self.dm.is_detected:
            self.status_label.setText('⚠ 请先在步骤四完成检测')
            self.status_label.setStyleSheet('color: red; font-weight: bold;')
            return False
        if not self.dm.has_labels:
            self.status_label.setText('⚠ 数据无标签，无法评估')
            self.status_label.setStyleSheet('color: orange; font-weight: bold;')
            return False
        self.status_label.setText('✓ 检测完成，可以验证')
        self.status_label.setStyleSheet('color: green; font-weight: bold;')
        return True

    def _evaluate(self):
        df = self.dm.detection_results
        if df is None:
            QMessageBox.warning(self, '提示', '没有检测结果')
            return

        logger.info("=" * 60)
        logger.info("开始评估")
        logger.info(f"评估数据形状: {df.shape}")
        logger.info(f"评估数据列名: {df.columns.tolist()}")
        logger.info(f"评估数据前5行:\n{df.head()}")

        if 'Label' not in df.columns or df['Label'].isna().all():
            QMessageBox.warning(self, '提示', '数据无标签，无法评估')
            logger.warning("评估数据无标签，无法评估")
            return

        logger.info(f"Label统计:")
        logger.info(f"  正常样本数: {(df['Label'] == 0).sum()}")
        logger.info(f"  异常样本数: {(df['Label'] == 1).sum()}")

        is_group = getattr(self.dm, 'is_group_result', False)

        try:
            if is_group:
                # 组级结果：直接比对 Prediction vs Label（每组一行）
                valid = df[df['Label'].notna()]
                metrics = self.evaluator._calc_metrics(
                    valid['Label'].values.astype(int),
                    valid['Prediction'].values.astype(int),
                )
                result = {'block_metrics': metrics}
                logger.info("组级直接评估（每组一行，无需聚合）")
            elif 'GroupId' in df.columns and df['GroupId'].notna().any():
                result = self.evaluator.evaluate_by_group(df)
                logger.info("使用 GroupId 自然分组评估")
            else:
                logger.warning("数据未分组，按单行逐条评估")
                result = self.evaluator.evaluate(df, 'lines', 1)
        except ValueError as e:
            QMessageBox.warning(self, '评估错误', str(e))
            logger.error(f"评估错误: {e}")
            return

        logger.info(f"评估结果:")
        logger.info(f"  块级指标: {result.get('block_metrics', {})}")
        logger.info("=" * 60)

        if not result:
            QMessageBox.information(self, '提示', '无数据可评估')
            return

        # 更新块级指标
        if is_group:
            self.block_group.setTitle('组级指标')
        elif 'GroupId' in df.columns and df['GroupId'].notna().any():
            self.block_group.setTitle('块级指标（按GroupId自然分组）')
        else:
            self.block_group.setTitle('块级指标')
        bm = result['block_metrics']
        for key, label in self.block_labels.items():
            val = bm.get(key, '--')
            if isinstance(val, float):
                label.setText(f'{val:.4f}')
            else:
                label.setText(str(val))

        # FPR 超标标红
        fpr_val = bm.get('fpr', 0)
        if fpr_val > 0.15:
            self.block_labels['fpr'].setStyleSheet('font-size: 24px; font-weight: bold; color: red;')
            self.block_labels['fpr'].setText(f'{fpr_val:.4f} ⚠ 误报率超标')
        else:
            self.block_labels['fpr'].setStyleSheet('font-size: 24px; font-weight: bold;')

        # F1 不达标标红
        f1_val = bm.get('f1', 0)
        if f1_val < 0.85:
            self.block_labels['f1'].setStyleSheet('font-size: 24px; font-weight: bold; color: red;')
        else:
            self.block_labels['f1'].setStyleSheet('font-size: 24px; font-weight: bold;')

        # 混淆矩阵
        tp, tn, fp, fn = bm.get('tp', 0), bm.get('tn', 0), bm.get('fp', 0), bm.get('fn', 0)
        self.cm_label.setText(
            f'                  预测异常    预测正常\n'
            f'实际异常         {tp:>6}      {fn:>6}\n'
            f'实际正常         {fp:>6}      {tn:>6}'
        )
