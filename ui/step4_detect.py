"""步骤四：异常检测面板。"""

import os
import json
import datetime
import logging

logger = logging.getLogger(__name__)

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QPushButton, QLabel, QComboBox, QSpinBox, QDoubleSpinBox,
    QFileDialog, QMessageBox, QSplitter, QRadioButton, QButtonGroup,
)
from PyQt5.QtCore import Qt
import numpy as np
import pandas as pd
from core.log_reader import read_log_files

from core.data_manager import DataManager
from core.detector import detect_anomalies
from core.evaluator import Evaluator
from ui.components.virtual_table import VirtualResultTable
from ui.components.timeline import TimelineChart
from ui.components.progress import ProgressDialog

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'model')


class Step4Detect(QWidget):
    """异常检测面板。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dm = DataManager()
        self.evaluator = Evaluator()
        self._detect_data = None  # 外部文件加载的数据（局部变量）
        self._template_analysis_done = False
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # 状态
        self.status_label = QLabel('未训练模型')
        self.status_label.setStyleSheet('font-weight: bold;')
        layout.addWidget(self.status_label)

        # 配置区
        config_group = QGroupBox('检测配置')
        config_layout = QVBoxLayout(config_group)

        # 数据源
        src_row = QHBoxLayout()
        src_row.addWidget(QLabel('数据源:'))
        self.src_group = QButtonGroup(self)
        rb1 = QRadioButton('当前数据')
        rb1.setChecked(True)
        self.src_group.addButton(rb1, 0)
        src_row.addWidget(rb1)
        rb2 = QRadioButton('从文件加载')
        self.src_group.addButton(rb2, 1)
        src_row.addWidget(rb2)
        self.btn_load_file = QPushButton('选择文件')
        self.btn_load_file.clicked.connect(self._load_external_file)
        self.btn_load_file.setEnabled(False)
        src_row.addWidget(self.btn_load_file)
        self.src_group.buttonClicked.connect(self._on_source_changed)
        src_row.addStretch()
        config_layout.addLayout(src_row)

        # 模型选择
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel('模型:'))
        self.model_combo = QComboBox()
        model_row.addWidget(self.model_combo)
        self.btn_refresh_models = QPushButton('刷新')
        self.btn_refresh_models.clicked.connect(self._refresh_models)
        model_row.addWidget(self.btn_refresh_models)
        model_row.addStretch()
        config_layout.addLayout(model_row)

        # 检测按钮
        self.btn_detect = QPushButton('开始检测')
        self.btn_detect.clicked.connect(self._detect)
        config_layout.addWidget(self.btn_detect)

        layout.addWidget(config_group)

        # 阈值配置
        threshold_group = QGroupBox('阈值配置')
        threshold_layout = QVBoxLayout(threshold_group)

        threshold_row = QHBoxLayout()
        threshold_row.addWidget(QLabel('阈值:'))
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.0, 1.0)
        self.threshold_spin.setDecimals(12)
        self.threshold_spin.setSingleStep(0.01)
        self.threshold_spin.setValue(0.50)
        # 阈值变更仅在点击"刷新"时生效
        threshold_row.addWidget(self.threshold_spin)

        self.btn_refresh_threshold = QPushButton('刷新')
        self.btn_refresh_threshold.clicked.connect(self._apply_threshold)
        threshold_row.addWidget(self.btn_refresh_threshold)

        self.btn_auto_threshold = QPushButton('自动计算最佳阈值并保存至模型')
        self.btn_auto_threshold.clicked.connect(self._auto_calc_threshold)
        threshold_row.addWidget(self.btn_auto_threshold)

        threshold_layout.addLayout(threshold_row)

        self.threshold_status_label = QLabel('')
        self.threshold_status_label.setStyleSheet('color: gray;')
        threshold_layout.addWidget(self.threshold_status_label)

        self.threshold_metrics_label = QLabel('')
        threshold_layout.addWidget(self.threshold_metrics_label)

        layout.addWidget(threshold_group)

        # 结果区（表格 + 时间线）
        result_group = QGroupBox('检测结果')
        result_layout = QVBoxLayout(result_group)

        splitter = QSplitter(Qt.Vertical)
        self.result_table = VirtualResultTable()
        self.timeline_chart = TimelineChart()
        splitter.addWidget(self.result_table)
        splitter.addWidget(self.timeline_chart)
        splitter.setSizes([400, 200])
        result_layout.addWidget(splitter)

        layout.addWidget(result_group)


        self._refresh_models()

    def check_prerequisites(self) -> bool:
        # 检查是否有可用模型
        if self.model_combo.count() == 0:
            self.status_label.setText('⚠ 没有可用模型，请先在步骤三训练模型')
            self.status_label.setStyleSheet('color: red; font-weight: bold;')
            return False

        # 检查是否有数据（当前数据或外部文件）
        has_current_data = self.dm.is_parsed and self.dm.parsed_logs is not None
        has_external_data = self._detect_data is not None

        if not has_current_data and not has_external_data:
            # 没有数据，但允许进入界面，只是提示需要加载数据
            self.status_label.setText('⚠ 请先在步骤二解析日志，或选择"从文件加载"CSV文件')
            self.status_label.setStyleSheet('color: orange; font-weight: bold;')
            # 如果没有当前数据，自动选中"从文件加载"选项
            if not has_current_data:
                self.src_group.button(1).setChecked(True)
                self._on_source_changed()
            return True  # 允许进入界面

        self.status_label.setText('✓ 可以开始检测')
        self.status_label.setStyleSheet('color: green; font-weight: bold;')
        return True

    def _refresh_models(self):
        self.model_combo.clear()
        if os.path.isdir(MODEL_DIR):
            for name in sorted(os.listdir(MODEL_DIR)):
                full_path = os.path.join(MODEL_DIR, name)
                if os.path.isdir(full_path) and os.path.exists(os.path.join(full_path, '_meta.json')):
                    self.model_combo.addItem(name)

    def _on_source_changed(self):
        is_external = self.src_group.checkedId() == 1
        self.btn_load_file.setEnabled(is_external)

    def _load_external_file(self):
        fp, _ = QFileDialog.getOpenFileName(
            self,
            '选择已解析数据',
            '',
            'CSV文件 (*.csv);;所有文件 (*)'
        )
        if not fp:
            return

        try:
            import pandas as pd
            from core.log_reader import detect_encoding
            encoding = detect_encoding(fp)
            df = pd.read_csv(fp, encoding=encoding, dtype={'TemplateId': int, 'GroupId': str, 'Label': int})
            if 'TemplateId' not in df.columns:
                QMessageBox.warning(self, '格式错误', 'CSV文件需含TemplateId列（Drain解析结果）')
                return
            self._detect_data = df
            self.status_label.setText(f'✓ 已加载CSV: {len(df)} 行')

            # 检测标签
            if 'Label' in df.columns and df['Label'].notna().any():
                self.dm.has_labels = True
                self.dm.label_mode = 'embedded'
                logger.info(f"检测到Label列，异常样本数: {len(df[df['Label'] == 1])}")
            else:
                self.dm.has_labels = False

            self.status_label.setStyleSheet('color: green; font-weight: bold;')

        except Exception as e:
            QMessageBox.critical(self, '加载失败', str(e))

    def _detect(self):
        model_name = self.model_combo.currentText()
        logger.info("="*60)
        logger.info(f"开始异常检测 | 模型: {model_name}")
        logger.info("="*60)

        if not model_name:
            QMessageBox.warning(self, '提示', '请先选择模型')
            return

        model_dir = os.path.join(MODEL_DIR, model_name)
        logger.info(f"模型路径: {model_dir}")

        # 获取数据
        has_current_data = self.dm.is_parsed and self.dm.parsed_logs is not None

        if self.src_group.checkedId() == 1:
            # 从文件加载
            if self._detect_data is None:
                QMessageBox.warning(self, '提示', '请先选择数据文件')
                return
            data = self._detect_data
            logger.info(f"检测数据来源: 外部文件 {len(data)} 行")
        else:
            # 当前数据
            if not has_current_data:
                QMessageBox.warning(self, '提示', '没有当前解析的数据，请选择"从文件加载"')
                return
            data = self.dm.parsed_logs
            logger.info(f"检测数据来源: 当前解析日志 {len(data)} 行")

        if data is None:
            logger.error("没有可用数据")
            QMessageBox.warning(self, '提示', '没有可用数据')
            return

        # 读取模型元数据，检查算法类型
        meta_path = os.path.join(model_dir, '_meta.json')
        try:
            with open(meta_path, 'r', encoding='utf-8') as f:
                model_meta = json.load(f)
            algorithm_type = model_meta.get('algorithm_type', 'ml')
            algorithm_name = model_meta.get('algorithm_name', '')
        except Exception as e:
            logger.error(f"读取模型元数据失败: {e}")
            QMessageBox.warning(self, '提示', f'无法读取模型元数据: {e}')
            return

        self._algorithm_type = algorithm_type

        logger.info(f"数据解析模式: Drain")
        logger.info(f"模型算法类型: {algorithm_type}, 名称: {algorithm_name}")

        logger.info(f"数据行数: {len(data)}")
        logger.info(f"数据列名: {data.columns.tolist()}")
        logger.info(f"数据前3行预览:\n{data.head(3)}")

        # 安全的列访问检查
        if 'TemplateId' in data.columns:
            logger.info(f"模板数量: {data['TemplateId'].nunique()}")

        if 'Parameters' in data.columns:
            logger.info(f"检测到Parameters列，前3个示例:")
            for i, params in enumerate(data['Parameters'].head(3).tolist()):
                logger.info(f"  第{i+1}行: {params}")
        else:
            logger.info("Parameters列: 不存在")
            
        if 'Label' in data.columns:
            logger.info(f"检测到Label列，异常样本数: {len(data[data['Label'] == 1])}")

        context_range = 0  # 固定为0，不扩展上下文

        progress = ProgressDialog('异常检测中...', 100, self)
        progress.show()

        try:
            logger.info("开始调用检测算法...")
            result = detect_anomalies(data, model_dir, context_range, progress_callback=progress.callback)
            logger.info("检测算法调用完成")
        except Exception as e:
            progress.close()
            logger.exception(f"检测失败: {e}")
            QMessageBox.critical(self, '检测失败', str(e))
            return

        progress.close()

        if result is None:
            logger.warning("检测已取消")
            QMessageBox.information(self, '已取消', '检测已取消')
            return

        logger.info("=" * 60)
        logger.info("检测结果数据")
        logger.info(f"结果形状: {result.shape}")
        logger.info(f"结果列名: {result.columns.tolist()}")
        logger.info(f"前5行预览:\n{result.head()}")
        logger.info(f"Score统计:")
        logger.info(f"  最小值: {result['Score'].min():.4f}")
        logger.info(f"  最大值: {result['Score'].max():.4f}")
        logger.info(f"  平均值: {result['Score'].mean():.4f}")
        logger.info(f"  中位数: {result['Score'].median():.4f}")
        logger.info("=" * 60)

        self.dm.detection_results = result
        self.dm.is_detected = True
        self._template_analysis_done = False  # 新检测结果，下次刷新时重新分析
        self.dm.is_group_result = ('GroupId' in result.columns and 'LineId' not in result.columns)

        n_anomaly = result['Prediction'].sum()
        if self.dm.is_group_result:
            logger.info(f"检测完成 | 总组数: {len(result)}, 异常组数: {n_anomaly}, 异常比例: {n_anomaly/max(len(result), 1)*100:.2f}%")
            self.status_label.setText(f'✓ 检测完成: {len(result)} 组, {n_anomaly} 个异常组')
        else:
            logger.info(f"检测完成 | 总行数: {len(result)}, 异常数: {n_anomaly}, 异常比例: {n_anomaly/len(result)*100:.2f}%")
            self.status_label.setText(f'✓ 检测完成: {len(result)} 行, {n_anomaly} 个异常')
        self.status_label.setStyleSheet('color: green; font-weight: bold;')

        # 加载模型保存的阈值
        optimal_threshold = model_meta.get('optimal_threshold', None)
        if optimal_threshold is not None:
            self.threshold_spin.blockSignals(True)
            self.threshold_spin.setValue(optimal_threshold)
            self.threshold_spin.blockSignals(False)
            self.dm.threshold = optimal_threshold
            self.threshold_status_label.setText(f'已加载模型阈值: {optimal_threshold:.6f}')
            self.threshold_status_label.setStyleSheet('color: green;')
        else:
            self.threshold_status_label.setText('模型未设置阈值，使用默认值 0.50')
            self.threshold_status_label.setStyleSheet('color: gray;')

        # 初始阈值评估
        self._apply_threshold()

    def _analyze_template_anomaly_coverage(self):
        """分析是否有模板仅出现在异常 block 中（诊断 Drain 是否合并了错误模板）。"""
        df = self.dm.parsed_logs
        if df is None or 'TemplateId' not in df.columns or 'GroupId' not in df.columns:
            return
        if 'Label' not in df.columns or not df['Label'].notna().any():
            return

        normal_blocks = set(df[df['Label'] == 0]['GroupId'].unique())
        anomaly_blocks = set(df[df['Label'] == 1]['GroupId'].unique())

        anomaly_only_templates = []
        normal_only_templates = []
        both_templates = []

        for tid in sorted(df['TemplateId'].unique()):
            tid_blocks = set(df[df['TemplateId'] == tid]['GroupId'].unique())
            in_normal = len(tid_blocks & normal_blocks)
            in_anomaly = len(tid_blocks & anomaly_blocks)
            template_text = df[df['TemplateId'] == tid]['Template'].iloc[0]

            if in_normal == 0 and in_anomaly > 0:
                anomaly_only_templates.append((tid, in_anomaly, template_text))
            elif in_anomaly == 0 and in_normal > 0:
                normal_only_templates.append((tid, in_normal, template_text))
            else:
                both_templates.append((tid, in_normal, in_anomaly, template_text))

        total = len(df['TemplateId'].unique())
        logger.info("=" * 60)
        logger.info(f"模板异常覆盖分析 | 总模板数={total} | "
                     f"正常block={len(normal_blocks)} | 异常block={len(anomaly_blocks)}")

        if anomaly_only_templates:
            logger.info(f"✓ 仅出现在异常block中的模板 ({len(anomaly_only_templates)}个) — DeepLog 可检测:")
            for tid, cnt, text in anomaly_only_templates:
                logger.info(f"  TID={tid} 异常block数={cnt}  {str(text)[:100]}")
        else:
            logger.warning("✗ 没有仅出现在异常block中的模板！")
            logger.warning("  所有 34 个模板都出现在正常 block 中。")
            logger.warning("  这意味着 Drain 可能把错误消息和正常消息合并了（sim_th=0.4 太宽松），")
            logger.warning("  或者该数据集异常不产生独有的错误模板。")
            logger.warning("  → 建议：降低 sim_th 到 0.2 重新 Drain 解析，让错误消息独立成模板。")

        if normal_only_templates:
            logger.info(f"仅出现在正常block中的模板 ({len(normal_only_templates)}个): "
                        f"{[t[0] for t in normal_only_templates[:10]]}"
                        f"{'...' if len(normal_only_templates) > 10 else ''}")

        logger.info(f"同时出现于正常和异常block的模板: {len(both_templates)}个")
        logger.info("=" * 60)

    def _apply_threshold(self):
        if self.dm.detection_results is None:
            return

        threshold = self.threshold_spin.value()
        df = self.dm.detection_results.copy()
        is_group = getattr(self.dm, 'is_group_result', False)

        df['Prediction'] = (df['Score'] >= threshold).astype(int)
        if is_group:
            pred_from_score = (df['Score'] >= threshold).sum()
            pred_from_col = df['Prediction'].sum()
            if pred_from_score != pred_from_col:
                logger.error(f"⚠ Prediction列不一致! Score>=thr={pred_from_score} Prediction.sum()={pred_from_col}")

        if is_group:
            # 组级模式：无需 any-hit（一组一行），无需 ContextType
            n_anomaly = df['Prediction'].sum()
            logger.info(f"阈值={threshold:.6f}, 异常组数={n_anomaly}, 异常比例={n_anomaly/max(len(df), 1)*100:.2f}%")
        else:
            # 行级上下文标记
            df['ContextType'] = ''
            core_mask = df['Prediction'] == 1
            df.loc[core_mask, 'ContextType'] = 'core'
            logger.info(f"阈值={threshold:.6f}, 异常行数={core_mask.sum()}, 异常比例={core_mask.mean()*100:.2f}%")

            # any-hit 扩展：块内任一行异常 → 全块标记异常
            if 'GroupId' in df.columns and df['GroupId'].notna().any():
                valid_mask = df['GroupId'].notna()
                df.loc[valid_mask, 'Prediction'] = (
                    df[valid_mask].groupby('GroupId')['Prediction'].transform('max')
                )
                logger.info(f"any-hit扩展后异常行数={(df['Prediction'] == 1).sum()}")

        self.dm.detection_results = df
        if is_group:
            self.result_table.update_data_group(df)
        else:
            self.result_table.update_data(df)
        logger.debug("结果表格已更新")
        self.timeline_chart.update_data(df)
        logger.debug("时序图已更新")

        # 实时评估
        if self.dm.has_labels and 'Label' in df.columns and df['Label'].notna().any():
            if not self._template_analysis_done:
                self._template_analysis_done = True
                self._analyze_template_anomaly_coverage()
            try:
                if is_group:
                    valid = df[df['Label'].notna()]
                    pred_vals = valid['Prediction'].values.astype(int)
                    true_vals = valid['Label'].values.astype(int)
                    bm = self.evaluator._calc_metrics(true_vals, pred_vals)
                    f1, fpr = bm['f1'], bm['fpr']
                    logger.debug(f"[应用-组级] thr={threshold:.6f} pred_ano={pred_vals.sum()} "
                                 f"true_ano={true_vals.sum()} f1={f1:.4f} fpr={fpr:.4f} "
                                 f"tp={bm['tp']} fp={bm['fp']} fn={bm['fn']} tn={bm['tn']} "
                                 f"score>=thr_count={(valid['Score'] >= threshold).sum()}")
                elif 'GroupId' in df.columns and df['GroupId'].notna().any():
                    metrics = self.evaluator.evaluate_by_group(df)
                    if metrics and 'block_metrics' in metrics:
                        bm = metrics['block_metrics']
                        f1, fpr = bm['f1'], bm['fpr']
                    else:
                        f1, fpr = 0.0, 0.0
                    logger.debug(f"[应用-行级-GroupId] thr={threshold:.6f} "
                                 f"pred_ano={(df['Prediction']==1).sum()} f1={f1:.4f} fpr={fpr:.4f}")
                else:
                    metrics = self.evaluator.evaluate(df, 'lines', 100)
                    if metrics and 'block_metrics' in metrics:
                        bm = metrics['block_metrics']
                        f1, fpr = bm['f1'], bm['fpr']
                    else:
                        f1, fpr = 0.0, 0.0
                    logger.debug(f"[应用-行级-lines] thr={threshold:.6f} "
                                 f"pred_ano={(df['Prediction']==1).sum()} f1={f1:.4f} fpr={fpr:.4f}")
                f1_style = 'color: red;' if f1 < 0.85 else ''
                fpr_style = 'color: red;' if fpr > 0.15 else ''
                self.threshold_metrics_label.setText(
                    f'<span style="{f1_style}">块级F1: {f1:.4f}</span> | '
                    f'<span style="{fpr_style}">FPR: {fpr:.4f}</span>'
                )
                logger.info(f"评估完成 | F1={f1:.4f}, FPR={fpr:.4f}")
            except Exception:
                logger.exception("评估出错")
                self.threshold_metrics_label.setText('评估出错')
        else:
            self.threshold_metrics_label.setText('--')

    @staticmethod
    def _calc_block_metrics(block_true, block_pred):
        tp = int(((block_true == 1) & (block_pred == 1)).sum())
        tn = int(((block_true == 0) & (block_pred == 0)).sum())
        fp = int(((block_true == 0) & (block_pred == 1)).sum())
        fn = int(((block_true == 1) & (block_pred == 0)).sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        return f1, fpr

    def _auto_calc_threshold(self):
        logger.info("开始自动计算最佳阈值...")
        if self.dm.detection_results is None or 'Score' not in self.dm.detection_results.columns:
            QMessageBox.warning(self, '提示', '无检测结果，无法计算阈值')
            return
        if not self.dm.has_labels:
            QMessageBox.warning(self, '提示', '无标签数据，无法计算最佳阈值')
            return
        model_name = self.model_combo.currentText()
        if not model_name:
            self.threshold_status_label.setText('当前未选择模型，无法保存阈值')
            self.threshold_status_label.setStyleSheet('color: orange;')
            return

        model_dir = os.path.join(MODEL_DIR, model_name)
        df = self.dm.detection_results
        is_group = getattr(self.dm, 'is_group_result', False)
        logger.info(f"检测结果: {len(df)} 行, 标签行数={df['Label'].notna().sum()}")
        logger.debug(f"[搜索入口] is_group={is_group} cols={df.columns.tolist()} "
                     f"has_GroupId={'GroupId' in df.columns} "
                     f"score_min={df['Score'].min():.6f} score_max={df['Score'].max():.6f} "
                     f"score_mean={df['Score'].mean():.6f} score_median={df['Score'].median():.6f} "
                     f"score_unique={df['Score'].nunique()}")

        strategy, size = 'lines', 100

        if is_group:
            # 组级模式：每组一行，直接按 Score 阈值搜索
            valid = df[df['Label'].notna()]
            group_true = valid['Label'].values.astype(int)
            group_scores = valid['Score'].values
            group_scores = group_scores[~np.isnan(group_scores)]
            candidates = np.quantile(group_scores, np.linspace(0, 1, 201))
            candidates = np.unique(candidates)
            logger.info(f"组级候选阈值: {len(candidates)} 个 (范围 [{candidates[0]:.4f}, {candidates[-1]:.4f}])")

            best_f1 = -1
            best_threshold = 0.5
            best_fpr = 0.0
            for threshold in candidates:
                group_pred = (group_scores >= threshold).astype(int)
                f1, fpr = self._calc_block_metrics(group_true, group_pred)
                logger.debug(f"[搜索-组级] thr={threshold:.6f} pred_ano={group_pred.sum()} "
                             f"true_ano={group_true.sum()} f1={f1:.4f} fpr={fpr:.4f}")
                if fpr <= 0.15 and f1 > best_f1:
                    best_f1, best_threshold, best_fpr = f1, threshold, fpr

            if best_f1 < 0:
                logger.info("无满足 FPR≤15% 约束的阈值，退化为无约束搜索")
                for threshold in candidates:
                    group_pred = (group_scores >= threshold).astype(int)
                    f1, fpr = self._calc_block_metrics(group_true, group_pred)
                    logger.debug(f"[搜索-组级-无约束] thr={threshold:.6f} pred_ano={group_pred.sum()} "
                                 f"true_ano={group_true.sum()} f1={f1:.4f} fpr={fpr:.4f}")
                    if f1 > best_f1:
                        best_f1, best_threshold, best_fpr = f1, threshold, fpr
        else:
            # 优先使用 GroupId 自然分块
            if 'GroupId' in df.columns and df['GroupId'].notna().any():
                block_stats = self.evaluator.precompute_block_stats_by_group(df)
                logger.info("使用 GroupId 自然分块进行阈值搜索")
            else:
                block_stats = self.evaluator.precompute_block_stats(df, strategy, size)
            if block_stats is None:
                QMessageBox.warning(self, '提示', '无有效标签数据，无法计算')
                return
            logger.info(f"块统计: {len(block_stats)} 个块")

            labeled_scores = df[df['Label'].notna()]['Score'].values
            labeled_scores = labeled_scores[~np.isnan(labeled_scores)]
            candidates = np.quantile(labeled_scores, np.linspace(0, 1, 201))
            candidates = np.unique(candidates)
            logger.info(f"候选阈值: {len(candidates)} 个 (范围 [{candidates[0]:.4f}, {candidates[-1]:.4f}])")

            block_true = block_stats['block_true'].values
            block_max_score = block_stats['block_max_score'].values

            best_f1 = -1
            best_threshold = 0.5
            best_fpr = 0.0
            for threshold in candidates:
                block_pred = (block_max_score >= threshold).astype(int)
                f1, fpr = self._calc_block_metrics(block_true, block_pred)
                logger.debug(f"[搜索-行级] thr={threshold:.6f} pred_ano={block_pred.sum()} "
                             f"true_ano={block_true.sum()} f1={f1:.4f} fpr={fpr:.4f}")
                if fpr <= 0.15 and f1 > best_f1:
                    best_f1, best_threshold, best_fpr = f1, threshold, fpr

            if best_f1 < 0:
                logger.info("无满足 FPR≤15% 约束的阈值，退化为无约束搜索")
                for threshold in candidates:
                    block_pred = (block_max_score >= threshold).astype(int)
                    f1, fpr = self._calc_block_metrics(block_true, block_pred)
                    logger.debug(f"[搜索-行级-无约束] thr={threshold:.6f} pred_ano={block_pred.sum()} "
                                 f"true_ano={block_true.sum()} f1={f1:.4f} fpr={fpr:.4f}")
                    if f1 > best_f1:
                        best_f1, best_threshold, best_fpr = f1, threshold, fpr

        logger.info(f"最佳阈值: {best_threshold:.4f}, F1={best_f1:.4f}, FPR={best_fpr:.4f}")

        self.threshold_spin.blockSignals(True)
        self.threshold_spin.setValue(best_threshold)
        self.threshold_spin.blockSignals(False)
        spin_val = self.threshold_spin.value()
        if abs(spin_val - best_threshold) > 1e-15:
            logger.warning(f"⚠ QDoubleSpinBox 精度损失! set={best_threshold:.16f} get={spin_val:.16f} diff={abs(spin_val - best_threshold):.2e}")
        else:
            logger.debug(f"QDoubleSpinBox 精度正常 set={best_threshold:.16f} get={spin_val:.16f}")
        self.dm.threshold = best_threshold

        # 保存到模型 _meta.json
        from core.safety import atomic_save
        meta_path = os.path.join(model_dir, '_meta.json')
        try:
            with open(meta_path, 'r', encoding='utf-8') as f:
                meta_data = json.load(f)
            meta_data['optimal_threshold'] = best_threshold
            meta_data['threshold_saved_at'] = datetime.datetime.now().isoformat()

            def _save(data, path):
                with open(path, 'w', encoding='utf-8') as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)

            atomic_save(meta_data, meta_path, _save)
            self.threshold_status_label.setText(
                f'已保存最佳阈值: {best_threshold:.6f} (F1={best_f1:.4f}, FPR={best_fpr:.4f})'
            )
            self.threshold_status_label.setStyleSheet('color: green;')
            logger.info("阈值已保存至模型")
        except Exception as e:
            logger.exception(f"保存阈值失败: {e}")
            QMessageBox.warning(self, '保存失败', f'保存阈值失败: {e}')
            self.threshold_status_label.setText(
                f'已计算最佳阈值: {best_threshold:.6f} (F1={best_f1:.4f})，但保存失败'
            )
            self.threshold_status_label.setStyleSheet('color: orange;')

        logger.info("开始应用阈值...")
        self._apply_threshold()
        logger.info("阈值计算与应用完成")
