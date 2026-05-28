"""步骤三：模型训练面板 — 动态算法插件化。"""

import os
import sys
import json
import time
import datetime
import logging
import importlib
import importlib.util

logger = logging.getLogger(__name__)

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QPushButton, QLabel, QComboBox, QSpinBox, QDoubleSpinBox,
    QCheckBox, QLineEdit, QFormLayout, QMessageBox, QSizePolicy,
    QApplication,
)
from PyQt5.QtCore import Qt

import numpy as np

from core.data_manager import DataManager
from core.vectorizer import LogVectorizer
from core.safety import atomic_save
from ui.components.progress import ProgressDialog

ALGORITHMS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'core', 'algorithms')


class Step3Train(QWidget):
    """模型训练面板。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dm = DataManager()
        self._algorithms = {}  # {name: algorithm_instance}
        self._current_params = {}  # {name: 控件}
        self._build_ui()
        self._load_algorithms()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # 状态
        self.status_label = QLabel('未加载数据')
        self.status_label.setStyleSheet('font-weight: bold;')
        layout.addWidget(self.status_label)

        # 算法选择
        algo_group = QGroupBox('算法选择')
        algo_layout = QVBoxLayout(algo_group)
        row = QHBoxLayout()
        row.addWidget(QLabel('算法:'))
        self.algo_combo = QComboBox()
        self.algo_combo.currentIndexChanged.connect(self._on_algo_changed)
        row.addWidget(self.algo_combo)
        algo_layout.addLayout(row)
        layout.addWidget(algo_group)

        # 动态参数区
        self.params_group = QGroupBox('算法参数')
        self.params_layout = QFormLayout(self.params_group)
        layout.addWidget(self.params_group)

        # 向量化参数区 (ML 独有)
        self.vec_group = QGroupBox('向量化参数 (ML)')
        self.vec_layout = QFormLayout(self.vec_group)

        self.vec_method_combo = QComboBox()
        self.vec_method_combo.addItems(['模板计数', 'N-gram序列', 'TF-IDF', '模板计数（位置加权）'])
        self.vec_method_combo.setCurrentIndex(2)  # 默认 TF-IDF
        self.vec_method_combo.setToolTip(
            '模板计数: 组内各模板出现次数（无序）\n'
            'N-gram序列: 组内相邻模板对计数（局部有序）\n'
            'TF-IDF: 组内模板次数×逆组频率（稀有模板权重更高）\n'
            '模板计数（位置加权）: 靠后的模板权重更高'
        )
        self.vec_method_combo.currentIndexChanged.connect(self._on_vec_method_changed)
        self.vec_layout.addRow('向量化方法:', self.vec_method_combo)

        # 衰减因子（仅位置加权方法使用）
        self.decay_label = QLabel('衰减因子:')
        self.decay_spin = QDoubleSpinBox()
        self.decay_spin.setRange(0.01, 1.0)
        self.decay_spin.setSingleStep(0.05)
        self.decay_spin.setValue(0.2)
        self.decay_spin.setToolTip('位置加权衰减因子，越大越关注末尾模板。0.01≈均匀，1.0≈只看最后一个模板')
        self.vec_layout.addRow('衰减因子:', self.decay_spin)
        self.decay_label.hide()
        self.decay_spin.hide()

        self.use_param_features_check = QCheckBox('使用参数特征（额外29维）')
        self.use_param_features_check.setChecked(False)
        self.use_param_features_check.setToolTip('是否将日志中的数值参数作为额外特征\n建议：默认关闭，只用模板序列，效果更稳定')
        self.vec_layout.addRow('', self.use_param_features_check)

        self.use_entropy_features_check = QCheckBox('使用序列熵特征（额外6维）')
        self.use_entropy_features_check.setChecked(False)
        self.use_entropy_features_check.setToolTip('窗口级信息熵特征：Shannon熵/Rényi熵/Gini多样性/KL散度等')
        self.vec_layout.addRow('', self.use_entropy_features_check)

        self.use_seq_len_features_check = QCheckBox('使用序列长度特征（额外1维）')
        self.use_seq_len_features_check.setChecked(False)
        self.use_seq_len_features_check.setToolTip('每个block的日志行数（log归一化），帮助检测截断序列')
        self.vec_layout.addRow('', self.use_seq_len_features_check)

        layout.addWidget(self.vec_group)

        # 训练按钮
        btn_layout = QHBoxLayout()
        self.btn_train = QPushButton('开始训练')
        self.btn_train.clicked.connect(self._train)
        btn_layout.addWidget(self.btn_train)
        btn_layout.addStretch()
        layout.addLayout(btn_layout)

        # 训练结果
        self.result_label = QLabel('')
        layout.addWidget(self.result_label)
        layout.addStretch()

    def _load_algorithms(self):
        """扫描 core/algorithms/ 目录加载所有算法。"""
        self.algo_combo.blockSignals(True)
        self.algo_combo.clear()
        self._algorithms.clear()

        for fname in sorted(os.listdir(ALGORITHMS_DIR)):
            if fname.endswith('.py') and not fname.startswith('_') and fname != 'base.py':
                module_name = fname[:-3]
                try:
                    mod = importlib.import_module(f'core.algorithms.{module_name}')
                    for attr_name in dir(mod):
                        if attr_name.startswith('_'):
                            continue
                        attr = getattr(mod, attr_name)
                        if (isinstance(attr, type)
                                and hasattr(attr, 'algorithm_type')
                                and attr_name != 'BaseAlgorithm'
                                and attr is not type
                                and callable(attr)):
                            try:
                                inst = attr()
                                params_spec = inst.get_default_params()
                                name = params_spec.get('name', attr_name)
                                self._algorithms[name] = inst
                                self.algo_combo.addItem(name)
                            except Exception as e:
                                pass
                except Exception as e:
                    print(f"[WARN] Failed to load {fname}: {e}")

        self.algo_combo.blockSignals(False)
        if self.algo_combo.count() > 0:
            self._on_algo_changed(0)

    def _on_algo_changed(self, index):
        """切换算法时动态重建参数控件。"""
        name = self.algo_combo.currentText()
        if name not in self._algorithms:
            return

        algo = self._algorithms[name]
        params_spec = algo.get_default_params()

        while self.params_layout.count():
            item = self.params_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        self._current_params.clear()

        is_ml_algo = (params_spec.get('algorithm_type') == 'ml')

        if is_ml_algo:
            # ML 分组模式：始终使用组级特征
            self.vec_group.setTitle('组级特征参数')
            self.vec_group.setVisible(True)
            self.vec_method_combo.show()
            self.use_param_features_check.show()
            self.use_entropy_features_check.show()
            self.use_seq_len_features_check.show()
            self._on_vec_method_changed(self.vec_method_combo.currentIndex())
        else:
            # DL：隐藏向量化区
            self.vec_group.setVisible(False)

        for param in params_spec.get('params', []):
            widget = self._create_param_widget(param)
            if widget is not None:
                label_with_help = param['label'] + ':'
                if param.get('description'):
                    label_with_help += ' ?'
                    widget.setToolTip(param['description'])
                self.params_layout.addRow(label_with_help, widget)
                self._current_params[param['name']] = (widget, param)

    def _on_vec_method_changed(self, index):
        """切换向量化方法时显示/隐藏衰减因子。"""
        is_weighted = (self.vec_method_combo.currentText() == '模板计数（位置加权）')
        self.decay_label.setVisible(is_weighted)
        self.decay_spin.setVisible(is_weighted)

    def _create_param_widget(self, param: dict):
        """根据参数规格创建对应控件。"""
        ptype = param.get('type', 'str')
        default = param.get('default', '')
        tooltip = param.get('description', '')

        if ptype == 'int':
            w = QSpinBox()
            w.setRange(param.get('min', 0), param.get('max', 999999))
            w.setValue(int(default))
            if tooltip:
                w.setToolTip(tooltip)
            return w

        elif ptype == 'float':
            w = QDoubleSpinBox()
            w.setRange(param.get('min', 0.0), param.get('max', 999999.0))
            w.setDecimals(4)
            w.setSingleStep(0.001)
            w.setValue(float(default))
            if tooltip:
                w.setToolTip(tooltip)
            return w

        elif ptype == 'float_or_auto':
            container = QWidget()
            layout = QHBoxLayout(container)
            layout.setContentsMargins(0, 0, 0, 0)
            spin = QDoubleSpinBox()
            spin.setRange(param.get('min', 0.0), param.get('max', 0.5))
            spin.setDecimals(4)
            spin.setSingleStep(0.01)
            if isinstance(default, (int, float)):
                spin.setValue(float(default))
            if tooltip:
                spin.setToolTip(tooltip)
            cb = QCheckBox('自动')
            if default == 'auto':
                cb.setChecked(True)
                spin.setEnabled(False)
            cb.toggled.connect(lambda checked: spin.setEnabled(not checked))
            layout.addWidget(spin)
            layout.addWidget(cb)
            container._spin = spin
            container._checkbox = cb
            return container

        elif ptype == 'int_or_float':
            container = QWidget()
            outer = QHBoxLayout(container)
            outer.setContentsMargins(0, 0, 0, 0)

            # 模式切换下拉框，紧凑不占空间
            mode_combo = QComboBox()
            mode_combo.addItems(['样本数', '比例'])
            default_mode = param.get('default_mode', 'int')
            if default_mode == 'float':
                mode_combo.setCurrentIndex(1)
            outer.addWidget(mode_combo)

            # 整数输入框
            int_spin = QSpinBox()
            int_spin.setRange(param.get('min_int', 1), param.get('max_int', 1000000))
            int_default = int(param.get('default', 256))
            if int_default < 1:
                int_default = 256
            int_spin.setValue(int_default)
            outer.addWidget(int_spin)

            # 小数输入框
            float_spin = QDoubleSpinBox()
            float_spin.setRange(param.get('min_float', 0.01), param.get('max_float', 1.0))
            float_spin.setDecimals(4)
            float_spin.setSingleStep(0.05)
            float_default = float(param.get('default', 1.0))
            if float_default < 0.01 or float_default > 1.0:
                float_default = 1.0
            float_spin.setValue(float_default)
            outer.addWidget(float_spin)

            def _on_mode_changed(idx):
                int_spin.setVisible(idx == 0)
                float_spin.setVisible(idx == 1)

            mode_combo.currentIndexChanged.connect(_on_mode_changed)
            _on_mode_changed(mode_combo.currentIndex())  # 初始状态
            outer.addStretch()

            container._int_spin = int_spin
            container._float_spin = float_spin
            container._mode_combo = mode_combo
            return container

        elif ptype == 'bool':
            w = QCheckBox()
            w.setChecked(bool(default))
            if tooltip:
                w.setToolTip(tooltip)
            return w

        elif ptype == 'str':
            w = QLineEdit()
            w.setText(str(default))
            if tooltip:
                w.setToolTip(tooltip)
            return w

        elif ptype == 'select':
            w = QComboBox()
            options = param.get('options', [])
            w.addItems([str(o) for o in options])
            idx = options.index(default) if default in options else 0
            w.setCurrentIndex(idx)
            if tooltip:
                w.setToolTip(tooltip)
            return w

        return None

    def _get_param_values(self) -> dict:
        """收集当前参数控件的值。"""
        values = {}
        for name, (widget, param) in self._current_params.items():
            ptype = param.get('type', 'str')
            if ptype == 'int':
                values[name] = widget.value()
            elif ptype == 'float':
                values[name] = widget.value()
            elif ptype == 'float_or_auto':
                if widget._checkbox.isChecked():
                    values[name] = 'auto'
                else:
                    values[name] = widget._spin.value()
            elif ptype == 'int_or_float':
                if widget._mode_combo.currentIndex() == 0:
                    values[name] = widget._int_spin.value()
                else:
                    values[name] = widget._float_spin.value()
            elif ptype == 'bool':
                values[name] = widget.isChecked()
            elif ptype == 'str':
                values[name] = widget.text()
            elif ptype == 'select':
                values[name] = widget.currentText()
        return values

    def check_prerequisites(self) -> bool:
        if not self.dm.is_parsed:
            self.status_label.setText('⚠ 请先在步骤二解析日志')
            self.status_label.setStyleSheet('color: red; font-weight: bold;')
            return False

        n = len(self.dm.parsed_logs)
        templates = self.dm.parsed_logs['TemplateId'].nunique() if 'TemplateId' in self.dm.parsed_logs.columns else '?'
        self.status_label.setText(f'✓ 已解析 {n} 行, {templates} 个模板 (Drain)')

        self.status_label.setStyleSheet('color: green; font-weight: bold;')
        return True

    def _train(self):
        name = self.algo_combo.currentText()
        logger.info("="*60)
        logger.info(f"开始训练 | 算法: {name}")
        logger.info("="*60)

        if name not in self._algorithms:
            QMessageBox.warning(self, '提示', '请先选择算法')
            return

        algo = self._algorithms[name]
        params_spec = algo.get_default_params()
        algo_type = params_spec.get('algorithm_type', 'ml')
        params = self._get_param_values()

        logger.info(f"算法类型: {algo_type}")
        logger.info(f"训练参数: {params}")

        parsed = self.dm.parsed_logs

        if 'TemplateId' not in parsed.columns:
            logger.error("数据中无 TemplateId 列，请先解析")
            QMessageBox.warning(self, '提示', '数据中无 TemplateId 列，请先解析')
            return

        logger.info(f"解析日志行数: {len(parsed)}")
        logger.info(f"解析方式: Drain")
        logger.info(f"模板数量: {parsed['TemplateId'].nunique()}")

        progress = ProgressDialog(f'训练 {name}...', 100, self)

        start_time = time.time()
        is_group_mode = self.dm.grouping_mode in ('hdfs', 'fixed')

        try:
            if is_group_mode:
                # ========== 组级训练通道 ==========
                if algo_type == 'ml':
                    method_map = ['window_count', 'ngram', 'tfidf', 'window_count_weighted']
                    vec_method = method_map[self.vec_method_combo.currentIndex()]
                    use_param_features = self.use_param_features_check.isChecked()
                    use_entropy_features = self.use_entropy_features_check.isChecked()
                    use_seq_len_features = self.use_seq_len_features_check.isChecked()
                    decay = self.decay_spin.value()
                    logger.info(f"组级ML训练 | 方法={vec_method}, 参数特征={use_param_features}, "
                                f"熵特征={use_entropy_features}, 序列长度特征={use_seq_len_features}, decay={decay}")

                    vectorizer = LogVectorizer()
                    vectorizer.use_seq_len_features = use_seq_len_features
                    progress.show()
                    group_result = vectorizer.transform_by_group(
                        parsed, method=vec_method,
                        use_param_features=use_param_features,
                        use_entropy_features=use_entropy_features,
                        decay=decay,
                        progress_callback=progress.callback,
                    )
                    if group_result is None or progress.should_cancel:
                        progress.close()
                        return

                    features = group_result['features']
                    labels = group_result['labels']
                    logger.info(f"组级特征提取完成 | shape={features.shape}")

                    progress.label.setText(f'正在训练 {name}...')
                    QApplication.processEvents()
                    logger.info("开始训练模型...")
                    model_dict = algo.train(features, params, progress_callback=None, labels=labels)
                    logger.info("模型训练完成")

                    if model_dict is None:
                        progress.close()
                        return

                    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                    model_name = f"{name.replace(' ', '_')}_{timestamp}"
                    model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'model', model_name)
                    logger.info(f"保存模型到: {model_dir}")

                    model_dict['vectorizer_config'] = vectorizer.get_config()
                    model_dict['vectorization_method'] = 'drain'
                    algo.save_model(model_dict, model_dir)

                    meta = {
                        'algorithm_type': 'ml',
                        'algorithm_name': name,
                        'training_mode': 'group',
                        'grouping_mode': self.dm.grouping_mode,
                        'vectorizer_config': vectorizer.get_config(),
                        'train_params': params,
                        'vectorization_method': 'drain',
                    }
                    atomic_save(meta, os.path.join(model_dir, '_meta.json'),
                                lambda d, p: json.dump(d, open(p, 'w', encoding='utf-8'), ensure_ascii=False))
                    logger.info("模型保存完成")

                elif algo_type == 'dl':
                    window_size = params.get('window_size', 10)
                    logger.info(f"组级DL训练 | 组内子窗口大小={window_size}")

                    vectorizer = LogVectorizer()
                    progress.show()
                    group_result = vectorizer.transform_by_group(
                        parsed, method='window_count',
                        use_param_features=False,
                        progress_callback=progress.callback,
                    )
                    if group_result is None or progress.should_cancel:
                        progress.close()
                        return

                    sequences = group_result['sequences']
                    labels = group_result['labels']
                    logger.info(f"组级序列提取完成 | 组数={len(sequences)}")

                    progress.setMaximum(params.get('epochs', 50))
                    progress.label.setText(f'正在训练 {name}...')
                    QApplication.processEvents()

                    class DLCallback:
                        def __init__(self, dlg):
                            self.dlg = dlg
                        def __call__(self, current, total):
                            self.dlg.callback(current, total)
                        def set_text(self, text):
                            self.dlg.set_text(text)

                    dl_callback = DLCallback(progress)
                    logger.info("开始组级 DeepLog 训练...")
                    model_dict = algo.train_by_group(
                        sequences, labels, window_size, params,
                        progress_callback=dl_callback,
                    )
                    logger.info("组级 DeepLog 训练完成")

                    if model_dict is None:
                        progress.close()
                        return

                    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                    model_name = f"{name.replace(' ', '_')}_{timestamp}"
                    model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'model', model_name)
                    logger.info(f"保存模型到: {model_dir}")
                    algo.save_model(model_dict, model_dir)

                    meta = {
                        'algorithm_type': 'dl',
                        'algorithm_name': name,
                        'training_mode': 'group',
                        'grouping_mode': self.dm.grouping_mode,
                        'window_size': model_dict.get('window_size', window_size),
                        'vocab_size': model_dict.get('vocab_size', 0),
                        'embedding_dim': model_dict.get('embedding_dim', 32),
                        'hidden_size': model_dict.get('hidden_size', 64),
                        'num_layers': model_dict.get('num_layers', 2),
                        'top_k': model_dict.get('top_k', 10),
                        'hit_rate': model_dict.get('hit_rate', 0.0),
                        'id_to_idx': {str(k): v for k, v in model_dict.get('id_to_idx', {}).items()},
                        'train_params': params,
                    }
                    atomic_save(meta, os.path.join(model_dir, '_meta.json'),
                                lambda d, p: json.dump(d, open(p, 'w', encoding='utf-8'), ensure_ascii=False))
                    logger.info("组级 DeepLog 模型保存完成")

                elapsed = time.time() - start_time
                self.dm.is_ml_trained = True
                progress.close()
                logger.info(f"训练完成 | 耗时: {elapsed:.1f}s")
                self.result_label.setText(
                    f'✓ 训练完成 | 耗时: {elapsed:.1f}s | 保存路径: {model_dir}'
                )
                self.result_label.setStyleSheet('color: green; font-weight: bold;')
                return

            # ========== 原有窗口训练通道 ==========
            if algo_type == 'ml':
                window_size = 10
                step_size = 1

                logger.info(f"窗口参数 | 窗口大小: {window_size}, 步长: {step_size}")

                train_data = parsed
                if self.dm.has_labels and 'Label' in train_data.columns:
                    anomaly_ratio = (train_data['Label'] == 1).mean()
                    logger.info(f"训练数据异常比例: {anomaly_ratio:.2%} (保留所有数据训练)")
                logger.info(f"ML训练使用数据: {len(train_data)} 行")

                # 预估窗口数，过多时警告
                n_data = len(train_data)
                n_windows = (n_data - window_size) // step_size + 1
                WARN_WINDOW_LIMIT = 50000
                if n_windows > WARN_WINDOW_LIMIT:
                    feature_dim = parsed['TemplateId'].nunique()
                    est_mem_mb = n_windows * feature_dim * 8 / 1024 / 1024
                    suggested_step = max(window_size, n_data // WARN_WINDOW_LIMIT)
                    reply = QMessageBox.warning(
                        self, '数据量警告',
                        f"当前配置将生成 {n_windows:,} 个窗口，预估特征矩阵约 {est_mem_mb:.0f} MB。\n\n"
                        f"窗口数量过多可能导致内存溢出或程序卡死，建议将步长增大至 {suggested_step} 以上。\n\n"
                        f"是否继续？",
                        QMessageBox.Yes | QMessageBox.No,
                        QMessageBox.No,
                    )
                    if reply == QMessageBox.No:
                        return

                progress.show()

                method_map = ['window_count', 'ngram', 'tfidf', 'window_count_weighted']
                vec_method = method_map[self.vec_method_combo.currentIndex()]
                logger.info(f"向量化方法: {vec_method}")
                use_param_features = self.use_param_features_check.isChecked()
                logger.info(f"使用参数特征: {'是' if use_param_features else '否'}")

                vectorizer = LogVectorizer()
                logger.info("开始向量化...")
                result = vectorizer.transform(
                    train_data, window_size, step_size, vec_method,
                    use_param_features=use_param_features,
                    progress_callback=progress.callback,
                )
                if result is None:
                    progress.close()
                    logger.warning("向量化已取消")
                    QMessageBox.information(self, '已取消', '训练已取消')
                    return
                features, window_indices = result
                logger.info(f"向量化完成 | 特征矩阵 shape: {features.shape}")

                vec_method = vec_method
                model_dict_vec_config = vectorizer.get_config()

                if progress.should_cancel:
                    progress.close()
                    return

                # 为有监督算法准备窗口级标签
                labels = None
                if 'Label' in train_data.columns:
                    row_labels = train_data['Label'].values
                    window_labels = np.zeros(len(features), dtype=int)
                    for w in range(len(window_indices)):
                        start = window_indices[w]
                        end = min(start + window_size, len(row_labels))
                        window_labels[w] = int(row_labels[start:end].max() > 0)
                    labels = window_labels

                progress.label.setText(f'正在训练 {name}...')
                QApplication.processEvents()
                logger.info("开始训练模型...")
                model_dict = algo.train(features, params, progress_callback=None, labels=labels)
                logger.info("模型训练完成")

                if model_dict is None:
                    progress.close()
                    logger.warning("模型训练已取消")
                    QMessageBox.information(self, '已取消', '训练已取消')
                    return

                timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                model_name = f"{name.replace(' ', '_')}_{timestamp}"
                model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'model', model_name)
                logger.info(f"保存模型到: {model_dir}")

                model_dict['vectorizer_config'] = model_dict_vec_config
                model_dict['vectorization_method'] = 'drain'
                algo.save_model(model_dict, model_dir)

                meta = {
                    'algorithm_type': 'ml',
                    'algorithm_name': name,
                    'window_size': window_size,
                    'step_size': step_size,
                    'vectorizer_config': model_dict_vec_config,
                    'train_params': params,
                    'vectorization_method': 'drain',
                }
                atomic_save(meta, os.path.join(model_dir, '_meta.json'),
                            lambda d, p: json.dump(d, open(p, 'w', encoding='utf-8'), ensure_ascii=False))
                logger.info("模型保存完成")

            elif algo_type == 'dl':
                progress.setMaximum(params.get('epochs', 50))
                progress.show()

                # DL 从自己的 params 获取 window_size，不读向量化参数区
                window_size = params.get('window_size', 10)
                if window_size < 1:
                    raise ValueError("window_size 必须 >= 1")
                logger.info(f"DeepLog 窗口大小: {window_size} (来自算法参数)")

                logger.info("开始 DeepLog 训练流程...")

                if self.dm.has_labels and 'Label' in parsed.columns:
                    anomaly_ratio = (parsed['Label'] == 1).mean()
                    logger.info(f"训练数据异常比例: {anomaly_ratio:.2%} (保留所有数据训练)")
                train_data = parsed[parsed['TemplateId'].notna()]

                if len(train_data) == 0:
                    progress.close()
                    logger.error("无可用训练数据")
                    QMessageBox.warning(self, '提示', '无可用训练数据，请检查数据')
                    return

                logger.info(f"有效训练数据行数: {len(train_data)}")

                template_ids = train_data['TemplateId'].values

                class DLCallback:
                    def __init__(self, dlg):
                        self.dlg = dlg
                    def __call__(self, current, total):
                        self.dlg.callback(current, total)
                    def set_text(self, text):
                        self.dlg.set_text(text)

                dl_callback = DLCallback(progress)

                logger.info("开始训练 DeepLog 模型...")
                model_dict = algo.train(template_ids, params, progress_callback=dl_callback)
                logger.info("DeepLog 模型训练完成")

                if model_dict is None:
                    progress.close()
                    logger.warning("DeepLog 训练已取消")
                    QMessageBox.information(self, '已取消', '训练已取消')
                    return

                timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                model_name = f"{name.replace(' ', '_')}_{timestamp}"
                model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'model', model_name)
                logger.info(f"保存 DeepLog 模型到: {model_dir}")
                algo.save_model(model_dict, model_dir)

                meta = {
                    'algorithm_type': 'dl',
                    'algorithm_name': name,
                    'window_size': model_dict['window_size'],
                    'vocab_size': model_dict['vocab_size'],
                    'embedding_dim': model_dict['embedding_dim'],
                    'hidden_size': model_dict['hidden_size'],
                    'num_layers': model_dict['num_layers'],
                    'top_k': model_dict['top_k'],
                    'hit_rate': model_dict.get('hit_rate', 0.0),
                    'id_to_idx': {str(k): v for k, v in model_dict['id_to_idx'].items()},
                    'train_params': params,
                }
                atomic_save(meta, os.path.join(model_dir, '_meta.json'),
                            lambda d, p: json.dump(d, open(p, 'w', encoding='utf-8'), ensure_ascii=False))
                logger.info("DeepLog 模型保存完成")

            elapsed = time.time() - start_time
            self.dm.is_ml_trained = True

            progress.close()
            logger.info(f"训练完成 | 耗时: {elapsed:.1f}s")
            self.result_label.setText(
                f'✓ 训练完成 | 耗时: {elapsed:.1f}s | 保存路径: {model_dir}'
            )
            self.result_label.setStyleSheet('color: green; font-weight: bold;')

        except Exception as e:
            progress.close()
            logger.exception(f"训练失败: {e}")
            QMessageBox.critical(self, '训练失败', str(e))
            self.result_label.setText(f'✗ 训练失败: {e}')
            self.result_label.setStyleSheet('color: red; font-weight: bold;')
