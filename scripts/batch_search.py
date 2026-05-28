"""所有算法批量参数搜索工具 (ML + DL)。

复用主程序步骤1/2的 UI，共享 DataManager 单例。
步骤3：选择算法 → 批量训练 + 阈值搜索 + F1 评估。
支持 ML 算法（向量化方法网格 × 参数网格）和 DL 算法（参数网格，组级训练）。
参数输入区根据算法 get_default_params() 动态生成。"""

import sys
import os
import time
import logging
import importlib

# 确保主程序代码可导入
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QPushButton, QLabel, QCheckBox, QLineEdit, QTextEdit,
    QTabBar, QStackedWidget, QTableWidget, QTableWidgetItem,
    QHeaderView, QMessageBox, QSplitter, QApplication,
    QComboBox, QScrollArea, QFrame, QFormLayout,
    QRadioButton, QButtonGroup, QFileDialog,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal

from core.data_manager import DataManager
from core.vectorizer import LogVectorizer
from core.evaluator import Evaluator

from ui.step1_input import Step1Input
from ui.step2_drain import Step2Drain

# ── 路径 ──────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(SCRIPT_DIR, 'model')
os.makedirs(MODEL_DIR, exist_ok=True)

# ── 日志 ──────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(SCRIPT_DIR, 'batch_search.log'), encoding='utf-8'),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger('batch_search')


# ═══════════════════════════════════════════════════════════
# 算法发现
# ═══════════════════════════════════════════════════════════

def _discover_algorithms() -> dict:
    """扫描 core/algorithms/ 目录，返回 {算法名称: (算法类, algorithm_type)} 映射。"""
    algorithms = {}
    algorithms_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'core', 'algorithms',
    )
    for fname in os.listdir(algorithms_dir):
        if not fname.endswith('.py') or fname.startswith('_') or fname == 'base.py':
            continue
        module_name = fname[:-3]
        try:
            mod = importlib.import_module(f'core.algorithms.{module_name}')
            for attr_name in dir(mod):
                if attr_name.startswith('_') or attr_name == 'BaseAlgorithm':
                    continue
                attr = getattr(mod, attr_name)
                if (isinstance(attr, type)
                        and hasattr(attr, 'algorithm_type')
                        and attr.algorithm_type in ('ml', 'dl')
                        and attr is not type
                        and callable(attr)):
                    try:
                        inst = attr()
                        spec = inst.get_default_params()
                        algorithms[spec['name']] = (attr, attr.algorithm_type)
                    except Exception:
                        pass
        except Exception as e:
            logger.warning(f"加载算法模块 {fname} 失败: {e}")
    return algorithms


# 排除的参数名：这些参数不参与网格搜索
EXCLUDED_PARAMS = {'contamination', 'random_state'}


def _get_tunable_params(algo_class, algo_type: str = 'ml') -> list:
    """返回算法可调参数列表。

    ML 排除 contamination/random_state；DL 排除 random_state。
    """
    try:
        inst = algo_class()
        spec = inst.get_default_params()
    except Exception:
        return []
    if algo_type == 'ml':
        exclude = EXCLUDED_PARAMS
    else:
        exclude = {'random_state'}
    return [p for p in spec.get('params', []) if p['name'] not in exclude]


# ═══════════════════════════════════════════════════════════
# 参数解析工具
# ═══════════════════════════════════════════════════════════

def parse_values(text: str, cast=str):
    """解析逗号分隔的参数值列表，支持 int/float/str。"""
    parts = [p.strip() for p in text.split(',') if p.strip()]
    if not parts:
        return []
    result = []
    for p in parts:
        try:
            result.append(cast(p))
        except (ValueError, TypeError):
            result.append(p)
    return result


def parse_bool_list(text: str) -> list:
    """解析逗号分隔的布尔值列表。"""
    parts = [p.strip().lower() for p in text.split(',') if p.strip()]
    result = []
    for p in parts:
        if p in ('true', '1', 'yes', 't'):
            result.append(True)
        elif p in ('false', '0', 'no', 'f'):
            result.append(False)
        else:
            result.append(True)
    return result


def parse_param_value(text: str, param_spec: dict) -> list:
    """根据参数规格解析逗号分隔的值列表。"""
    ptype = param_spec['type']
    if ptype == 'bool':
        return parse_bool_list(text)
    elif ptype in ('int', 'int_or_float'):
        # int_or_float: 含小数点 → float，否则 → int
        parts = [p.strip() for p in text.split(',') if p.strip()]
        result = []
        for p in parts:
            try:
                if '.' in p:
                    result.append(float(p))
                else:
                    result.append(int(p))
            except ValueError:
                result.append(p)
        return result
    elif ptype == 'float':
        return parse_values(text, float)
    elif ptype == 'select':
        return parse_values(text, str)
    elif ptype == 'float_or_auto':
        return ['auto']
    else:
        return parse_values(text, str)


def build_method_abbr(method: str) -> str:
    """向量化方法缩写。"""
    m = {'window_count': 'wc', 'ngram': 'ng', 'tfidf': 'tf',
         'window_count_weighted': 'ww'}
    return m.get(method, method[:2])


def build_algo_abbr(name: str) -> str:
    """算法名缩写。"""
    m = {
        'Isolation Forest': 'IF',
        'LOF (局部异常因子)': 'LOF',
        'KMeans': 'KMeans',
        'COPOD': 'COPOD',
        'ECOD': 'ECOD',
        'Extended IF': 'EIF',
        'XGBoost': 'XGB',
        'CatBoost': 'CAT',
        'DeepLog (LSTM)': 'DL',
        'LogAnomaly (BiLSTM+Attention)': 'LA',
    }
    return m.get(name, name[:4].upper())


# ═══════════════════════════════════════════════════════════
# 搜索工作线程
# ═══════════════════════════════════════════════════════════

class SearchWorker(QThread):
    """后台批量训练 + 阈值搜索 (ML + DL)。"""
    progress = pyqtSignal(int, int, str)      # (current, total, status_text)
    finished = pyqtSignal(pd.DataFrame)       # results DataFrame

    def __init__(self, search_config: dict):
        super().__init__()
        self.config = search_config

    def run(self):
        dm = DataManager()
        parsed_logs = dm.parsed_logs
        if parsed_logs is None:
            self.finished.emit(pd.DataFrame())
            return

        if 'GroupId' not in parsed_logs.columns:
            logger.error("parsed_logs 缺少 GroupId 列，请在步骤2设置分组")
            self.finished.emit(pd.DataFrame())
            return
        if 'TemplateId' not in parsed_logs.columns:
            logger.error("parsed_logs 缺少 TemplateId 列，请先进行 Drain 解析")
            self.finished.emit(pd.DataFrame())
            return

        algo_type = self.config['algo_type']
        algorithm_name = self.config['algorithm_name']
        algo_class = self.config['algo_class']
        algo_params_config = self.config['algo_params']

        if algo_type == 'dl':
            self._run_dl(parsed_logs, algorithm_name, algo_class, algo_params_config)
        else:
            self._run_ml(parsed_logs, algorithm_name, algo_class, algo_params_config)

    def _run_ml(self, parsed_logs, algorithm_name, algo_class, algo_params_config):
        """ML 批量训练：向量化方法网格 × 算法参数网格。

        若 config 中包含 test_data，则在检测数据上评估（训练和检测数据分离）；
        否则在训练数据（同一份）上评估。
        """
        test_data = self.config.get('test_data')
        methods = self.config['methods']
        param_feature_opts = self.config['param_feature_opts']
        entropy_opts = self.config['entropy_opts']
        seq_len_opts = self.config.get('seq_len_opts', [False])
        decay_values = self.config['decay_values']

        algo_combos = self._build_algo_combos(algo_params_config)

        total = 0
        task_list = []
        for method in methods:
            for use_pf in param_feature_opts:
                for use_ef in entropy_opts:
                    for use_sl in seq_len_opts:
                        decays = decay_values if method == 'window_count_weighted' else [0.0]
                        for decay in decays:
                            task_list.append((method, use_pf, use_ef, use_sl, decay))
        total = len(task_list) * max(len(algo_combos), 1)

        results = []
        current = 0

        for method, use_pf, use_ef, use_sl, decay in task_list:
            vectorizer = LogVectorizer()
            vectorizer.use_seq_len_features = use_sl
            train_result = vectorizer.transform_by_group(
                parsed_logs,
                method=method,
                use_param_features=use_pf,
                use_entropy_features=use_ef,
                decay=decay,
            )
            if train_result is None:
                continue

            train_features = train_result['features']

            if test_data is not None:
                eval_result = vectorizer.transform_by_group(
                    test_data,
                    method=method,
                    use_param_features=use_pf,
                    use_entropy_features=use_ef,
                    decay=decay,
                )
                if eval_result is None:
                    logger.warning(f"检测数据向量化失败（method={method}），跳过该组合")
                    continue
                eval_features = eval_result['features']
                eval_labels = eval_result['labels']
            else:
                eval_features = train_features
                eval_labels = train_result['labels']

            combos = algo_combos if algo_combos else [{}]

            for combo in combos:
                current += 1
                params = {**combo, 'contamination': 'auto', 'random_state': 42}
                algo_abbr = build_algo_abbr(algorithm_name)
                meth_abbr = build_method_abbr(method)

                name_parts = [
                    f"{algo_abbr}_{meth_abbr}",
                    f"p{int(use_pf)}",
                    f"e{int(use_ef)}",
                    f"s{int(use_sl)}",
                ]
                if method == 'window_count_weighted':
                    name_parts.append(f"d{decay}")
                for k, v in combo.items():
                    if isinstance(v, float):
                        name_parts.append(f"{k}{str(v).replace('.', '')}")
                    else:
                        name_parts.append(f"{k}{v}")
                model_name = '_'.join(name_parts)

                status = f"[{current}/{total}] {model_name}"
                self.progress.emit(current, total, status)
                logger.info(status)

                t0 = time.time()
                algo = algo_class()
                try:
                    model_dict = algo.train(train_features, params, labels=train_result['labels'])
                    _, scores = algo.predict(model_dict, eval_features)
                except Exception as e:
                    logger.error(f"训练失败: {model_name}: {e}")
                    continue
                train_time = time.time() - t0

                best_metrics, best_fpr = self._threshold_search(eval_labels, scores)
                if best_metrics is None:
                    continue

                model_path = os.path.join(MODEL_DIR, model_name)
                algo.save_model(model_dict, model_path)

                row = {
                    'algorithm': algorithm_name,
                    'method': method,
                    'use_param_features': use_pf,
                    'use_entropy_features': use_ef,
                    'use_seq_len_features': use_sl,
                    'decay': decay,
                    'eval_on': 'test_data' if test_data is not None else 'train_data',
                    'f1': best_metrics['f1'],
                    'precision': best_metrics['precision'],
                    'recall': best_metrics['recall'],
                    'fpr': best_fpr,
                    'threshold': best_metrics.get('_threshold', 0.5),
                    'train_time': round(train_time, 2),
                    'model_path': model_path,
                }
                for k, v in combo.items():
                    row[k] = v
                results.append(row)

        self._emit_results(results)

    def _run_dl(self, parsed_logs, algorithm_name, algo_class, algo_params_config):
        """DL 批量训练：用 window_count 提取序列 → train_by_group → predict_by_group → 阈值搜索。

        若 config 中包含 test_data，则在检测数据上评估（训练和检测数据分离）；
        否则在训练数据（同一份）上评估。
        """
        test_data = self.config.get('test_data')
        algo_combos = self._build_algo_combos(algo_params_config)
        total = max(len(algo_combos), 1)
        results = []
        current = 0

        # 统一用 window_count 提取序列（DL 不需要向量化网格）
        vectorizer = LogVectorizer()
        train_result = vectorizer.transform_by_group(
            parsed_logs,
            method='window_count',
            use_param_features=False,
        )
        if train_result is None:
            logger.error("DL 训练数据向量化失败，无法提取序列")
            self.finished.emit(pd.DataFrame())
            return

        train_sequences = train_result['sequences']

        if test_data is not None:
            eval_result = vectorizer.transform_by_group(
                test_data,
                method='window_count',
                use_param_features=False,
            )
            if eval_result is None:
                logger.error("DL 检测数据向量化失败，无法提取序列")
                self.finished.emit(pd.DataFrame())
                return
            eval_sequences = eval_result['sequences']
            eval_labels = eval_result['labels']
        else:
            eval_sequences = train_sequences
            eval_labels = train_result['labels']

        combos = algo_combos if algo_combos else [{}]

        for combo in combos:
            current += 1
            params = {**combo, 'random_state': 42}
            window_size = int(params.get('window_size', 10))

            algo_abbr = build_algo_abbr(algorithm_name)
            name_parts = [f"{algo_abbr}"]
            for k, v in combo.items():
                if k == 'window_size':
                    name_parts.append(f"ws{v}")
                elif isinstance(v, float):
                    name_parts.append(f"{k}{str(v).replace('.', '')}")
                else:
                    name_parts.append(f"{k}{v}")
            model_name = '_'.join(name_parts)

            status = f"[{current}/{total}] {model_name}"
            self.progress.emit(current, total, status)
            logger.info(status)

            t0 = time.time()
            algo = algo_class()
            try:
                model_dict = algo.train_by_group(
                    train_sequences, train_result['labels'], window_size, params,
                )
                if model_dict is None:
                    logger.warning(f"训练被取消: {model_name}")
                    continue
                _, scores = algo.predict_by_group(model_dict, eval_sequences)
            except Exception as e:
                logger.error(f"训练失败: {model_name}: {e}")
                continue
            train_time = time.time() - t0

            best_metrics, best_fpr = self._threshold_search(eval_labels, scores)
            if best_metrics is None:
                continue

            model_path = os.path.join(MODEL_DIR, model_name)
            algo.save_model(model_dict, model_path)

            row = {
                'algorithm': algorithm_name,
                'type': 'DL',
                'window_size': window_size,
                'eval_on': 'test_data' if test_data is not None else 'train_data',
                'f1': best_metrics['f1'],
                'precision': best_metrics['precision'],
                'recall': best_metrics['recall'],
                'fpr': best_fpr,
                'threshold': best_metrics.get('_threshold', 0.5),
                'train_time': round(train_time, 2),
                'model_path': model_path,
            }
            for k, v in combo.items():
                row[k] = v
            results.append(row)

        self._emit_results(results)

    def _threshold_search(self, labels, scores):
        """阈值搜索：FPR ≤ 0.15 下最大化 F1。返回 (best_metrics, best_fpr) 或 (None, None)。"""
        valid_mask = ~np.isnan(labels)
        if not valid_mask.any():
            logger.warning("无有效标签，跳过")
            return None, None

        y_true = labels[valid_mask].astype(int)
        y_score = scores[valid_mask]

        candidates = np.unique(
            np.quantile(y_score, np.linspace(0, 1, 201))
        )

        best_f1, best_thr, best_fpr, best_metrics = -1, 0.5, 0, None
        for thr in candidates:
            y_pred = (y_score >= thr).astype(int)
            m = Evaluator._calc_metrics(y_true, y_pred)
            if m['fpr'] <= 0.15 and m['f1'] > best_f1:
                best_f1, best_thr, best_fpr = m['f1'], thr, m['fpr']
                best_metrics = {**m, '_threshold': thr}

        if best_f1 < 0:
            for thr in candidates:
                y_pred = (y_score >= thr).astype(int)
                m = Evaluator._calc_metrics(y_true, y_pred)
                if m['f1'] > best_f1:
                    best_f1, best_thr, best_fpr = m['f1'], thr, m['fpr']
                    best_metrics = {**m, '_threshold': thr}

        return best_metrics, best_fpr

    def _emit_results(self, results):
        """排序并发射结果 DataFrame。"""
        if results:
            results_df = pd.DataFrame(results)
            results_df = results_df.sort_values('f1', ascending=False)
        else:
            results_df = pd.DataFrame()
        self.finished.emit(results_df)

    @staticmethod
    def _build_algo_combos(algo_params: dict) -> list:
        """构建算法参数笛卡尔积。algo_params: {param_name: [values]}"""
        if not algo_params:
            return [{}]
        keys = list(algo_params.keys())
        values = [algo_params[k] for k in keys]
        from itertools import product
        combos = []
        for combo_values in product(*values):
            combos.append(dict(zip(keys, combo_values)))
        return combos


# ═══════════════════════════════════════════════════════════
# 步骤3：批量搜索面板
# ═══════════════════════════════════════════════════════════

class Step3BatchSearch(QWidget):
    """批量参数搜索面板。"""

    SEARCH_STYLESHEET = """
        QGroupBox { font-weight: bold; }
        QLineEdit { font-family: 'Consolas', 'Courier New', monospace; }
        QTableWidget { gridline-color: #ddd; }
        QTableWidget::item:selected { background-color: #0078d4; color: white; }
        QComboBox { font-size: 13px; }
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dm = DataManager()
        self.worker = None
        self._algorithms = _discover_algorithms()
        self._algo_types = {}        # {algorithm_name: 'ml'/'dl'}
        self._param_edits = {}       # {param_name: QLineEdit}
        self._param_specs = {}       # {param_name: spec_dict}
        self._test_data = None       # 外部加载的检测数据（持久化，用完不弃）
        self._test_data_path = ''    # 检测数据文件路径（显示用）
        self._build_ui()

    def _build_ui(self):
        self.setStyleSheet(self.SEARCH_STYLESHEET)
        layout = QVBoxLayout(self)

        # ── 状态 ──
        self.status_label = QLabel('请先在步骤1加载数据、步骤2完成解析')
        self.status_label.setStyleSheet('font-weight: bold; color: orange;')
        layout.addWidget(self.status_label)

        # ── 算法选择 ──
        algo_row = QHBoxLayout()
        algo_row.addWidget(QLabel('算法:'))
        self.algo_combo = QComboBox()
        algo_names = sorted(self._algorithms.keys())
        for name in algo_names:
            cls, atype = self._algorithms[name]
            self._algo_types[name] = atype
            suffix = ' [DL]' if atype == 'dl' else ' [ML]'
            self.algo_combo.addItem(f'{name}{suffix}')
        self.algo_combo.currentTextChanged.connect(self._on_algo_changed)
        algo_row.addWidget(self.algo_combo)
        algo_row.addStretch()
        layout.addLayout(algo_row)

        # ── 上半部分：参数设置 ──
        top = QHBoxLayout()

        # 向量化参数组
        self.vec_group = QGroupBox('向量化参数')
        vec_layout = QVBoxLayout(self.vec_group)

        vec_layout.addWidget(QLabel('向量化方法 (多选):'))
        self.cb_wc = QCheckBox('window_count')
        self.cb_ng = QCheckBox('ngram')
        self.cb_tf = QCheckBox('tfidf')
        self.cb_ww = QCheckBox('window_count_weighted (推荐)')
        self.cb_ww.setChecked(True)
        vec_layout.addWidget(self.cb_wc)
        vec_layout.addWidget(self.cb_ng)
        vec_layout.addWidget(self.cb_tf)
        vec_layout.addWidget(self.cb_ww)

        vec_layout.addSpacing(8)
        vec_layout.addWidget(QLabel('展开网格 (勾选=同时训练True和False):'))
        self.cb_param_f = QCheckBox('参数特征 (use_param_features)')
        self.cb_param_f.setChecked(True)
        vec_layout.addWidget(self.cb_param_f)

        self.cb_entropy = QCheckBox('序列熵特征 (use_entropy_features)')
        vec_layout.addWidget(self.cb_entropy)

        self.cb_seq_len = QCheckBox('序列长度特征 (use_seq_len_features)')
        vec_layout.addWidget(self.cb_seq_len)

        vec_layout.addSpacing(8)
        decay_row = QHBoxLayout()
        decay_row.addWidget(QLabel('衰减因子 (weighted专用):'))
        self.decay_edit = QLineEdit('0.2')
        self.decay_edit.setMaximumWidth(120)
        decay_row.addWidget(self.decay_edit)
        decay_row.addStretch()
        vec_layout.addLayout(decay_row)

        vec_layout.addStretch()
        top.addWidget(self.vec_group)

        # 算法参数组（动态）
        self.algo_param_group = QGroupBox('算法参数 (逗号分隔多值)')
        self.algo_param_layout = QVBoxLayout(self.algo_param_group)
        self.algo_params_widget = QWidget()
        self.algo_params_form = QFormLayout(self.algo_params_widget)
        self.algo_params_form.setContentsMargins(0, 0, 0, 0)
        self.algo_param_layout.addWidget(self.algo_params_widget)
        self.algo_param_layout.addStretch()
        top.addWidget(self.algo_param_group)
        layout.addLayout(top)

        # ── 检测数据（可选）──
        test_group = QGroupBox('检测数据（可选）')
        test_layout = QVBoxLayout(test_group)

        src_row = QHBoxLayout()
        self.test_src_group = QButtonGroup(self)
        self.rb_train_data = QRadioButton('使用训练数据（同一份）')
        self.rb_train_data.setChecked(True)
        self.test_src_group.addButton(self.rb_train_data, 0)
        src_row.addWidget(self.rb_train_data)

        self.rb_ext_file = QRadioButton('从CSV文件加载检测数据')
        self.test_src_group.addButton(self.rb_ext_file, 1)
        src_row.addWidget(self.rb_ext_file)

        self.btn_load_test = QPushButton('选择文件')
        self.btn_load_test.clicked.connect(self._load_test_data)
        self.btn_load_test.setEnabled(False)
        src_row.addWidget(self.btn_load_test)
        self.test_src_group.buttonClicked.connect(self._on_test_src_changed)
        src_row.addStretch()
        test_layout.addLayout(src_row)

        self.test_data_label = QLabel('未加载检测数据')
        self.test_data_label.setStyleSheet('color: gray;')
        test_layout.addWidget(self.test_data_label)

        layout.addWidget(test_group)

        # ── 控制按钮 ──
        btn_row = QHBoxLayout()
        self.start_btn = QPushButton('▶ 开始搜索')
        self.start_btn.setMinimumHeight(40)
        self.start_btn.setStyleSheet(
            'font-size: 14px; font-weight: bold; background-color: #0078d4; color: white;'
        )
        self.start_btn.clicked.connect(self._on_start)
        btn_row.addWidget(self.start_btn)

        self.stop_btn = QPushButton('■ 停止')
        self.stop_btn.setMinimumHeight(40)
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._on_stop)
        btn_row.addWidget(self.stop_btn)

        self.progress_label = QLabel('')
        btn_row.addWidget(self.progress_label)
        btn_row.addStretch()

        btn_row.addWidget(QLabel('模型目录:'))
        self.model_dir_label = QLabel(MODEL_DIR)
        self.model_dir_label.setStyleSheet('color: gray; font-size: 11px;')
        btn_row.addWidget(self.model_dir_label)

        layout.addLayout(btn_row)

        # ── 日志输出 ──
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(120)
        self.log_text.setStyleSheet('font-family: Consolas, monospace; font-size: 11px;')
        layout.addWidget(self.log_text)

        # ── 结果表格 ──
        result_group = QGroupBox('搜索结果 (按 F1 降序)')
        result_layout = QVBoxLayout(result_group)

        self.result_table = QTableWidget()
        self.result_table.setAlternatingRowColors(True)
        self.result_table.setSelectionBehavior(QTableWidget.SelectRows)
        result_layout.addWidget(self.result_table)

        save_row = QHBoxLayout()
        self.save_btn = QPushButton('保存结果 CSV')
        self.save_btn.clicked.connect(self._save_csv)
        self.save_btn.setEnabled(False)
        save_row.addWidget(self.save_btn)
        save_row.addStretch()
        result_layout.addLayout(save_row)

        layout.addWidget(result_group)

        # 初始化第一个算法的参数 UI
        if algo_names:
            self._on_algo_changed(self.algo_combo.currentText())

    # ── 动态参数 UI ──────────────────────────────────────

    def _on_algo_changed(self, display_text: str):
        """切换算法时重建参数输入区 + 显示/隐藏向量化区。"""
        algo_name = display_text.split(' [')[0] if ' [' in display_text else display_text

        while self.algo_params_form.rowCount() > 0:
            self.algo_params_form.removeRow(0)
        self._param_edits.clear()
        self._param_specs.clear()

        entry = self._algorithms.get(algo_name)
        if entry is None:
            return
        algo_class, algo_type = entry

        self.vec_group.setVisible(algo_type == 'ml')

        tunable = _get_tunable_params(algo_class, algo_type)
        if not tunable:
            hint = QLabel('(该算法无额外可调参数)')
            hint.setStyleSheet('color: gray; font-style: italic;')
            self.algo_params_form.addRow(hint)
            return

        for spec in tunable:
            pname = spec['name']
            ptype = spec['type']
            default = spec.get('default', '')
            tooltip = spec.get('description', '')
            label_text = spec.get('label', pname)

            if ptype == 'bool':
                default_text = 'true,false'
            elif ptype == 'select':
                opts = spec.get('options', [])
                default_text = ','.join(opts[:4]) if opts else str(default)
            elif ptype == 'int':
                d = int(default) if default else 100
                default_text = f'{max(d//2, 1)},{d},{d*2}'
            elif ptype in ('float', 'int_or_float'):
                default_text = str(default)
            else:
                default_text = str(default)

            edit = QLineEdit(default_text)
            edit.setToolTip(tooltip)
            edit.setMinimumWidth(250)
            self.algo_params_form.addRow(label_text + ':', edit)
            self._param_edits[pname] = edit
            self._param_specs[pname] = spec

    # ── 检测数据 ────────────────────────────────────────

    def _on_test_src_changed(self):
        """切换检测数据源时启用/禁用文件选择按钮。"""
        is_external = self.test_src_group.checkedId() == 1
        self.btn_load_test.setEnabled(is_external)

    def _load_test_data(self):
        """加载外部 CSV 文件作为检测数据。"""
        fp, _ = QFileDialog.getOpenFileName(
            self, '选择检测数据（已解析的CSV文件）', '',
            'CSV文件 (*.csv);;所有文件 (*)',
        )
        if not fp:
            return

        try:
            from core.log_reader import detect_encoding
            encoding = detect_encoding(fp)
            df = pd.read_csv(
                fp, encoding=encoding,
                dtype={'TemplateId': int, 'GroupId': str, 'Label': int},
            )
            if 'TemplateId' not in df.columns:
                QMessageBox.warning(self, '格式错误', 'CSV文件需含 TemplateId 列（Drain解析结果）')
                return
            if 'GroupId' not in df.columns:
                QMessageBox.warning(self, '格式错误', 'CSV文件需含 GroupId 列（用于分组评估）')
                return
            if 'Label' not in df.columns or not df['Label'].notna().any():
                QMessageBox.warning(self, '格式错误', 'CSV文件需含 Label 列（异常=1，正常=0）')
                return

            self._test_data = df
            self._test_data_path = fp

            n_groups = df['GroupId'].nunique()
            n_anomaly = len(df[df['Label'] == 1])
            self.test_data_label.setText(
                f'✓ 已加载: {os.path.basename(fp)} | '
                f'{len(df)} 行, {n_groups} 组, {n_anomaly} 异常'
            )
            self.test_data_label.setStyleSheet('color: green; font-weight: bold;')
            logger.info(f"加载检测数据: {fp} | {len(df)} 行, {n_groups} 组, {n_anomaly} 异常")
            self.status_label.setText('✓ 检测数据已加载，可以开始搜索')
            self.status_label.setStyleSheet('font-weight: bold; color: green;')

        except Exception as e:
            QMessageBox.critical(self, '加载失败', str(e))
            logger.error(f"加载检测数据失败: {e}")

    # ── 槽函数 ──────────────────────────────────────────

    def _on_start(self):
        display_text = self.algo_combo.currentText()
        algo_name = display_text.split(' [')[0] if ' [' in display_text else display_text
        entry = self._algorithms.get(algo_name)
        if entry is None:
            QMessageBox.warning(self, '提示', '未选择算法')
            return
        algo_class, algo_type = entry

        if algo_type == 'dl':
            self._on_start_dl(algo_name, algo_class)
        else:
            self._on_start_ml(algo_name, algo_class)

    def _on_start_ml(self, algo_name, algo_class):
        """ML 算法批量搜索启动。"""
        display_text = self.algo_combo.currentText()

        methods = []
        if self.cb_wc.isChecked():
            methods.append('window_count')
        if self.cb_ng.isChecked():
            methods.append('ngram')
        if self.cb_tf.isChecked():
            methods.append('tfidf')
        if self.cb_ww.isChecked():
            methods.append('window_count_weighted')
        if not methods:
            QMessageBox.warning(self, '提示', '请至少选择一种向量化方法')
            return

        param_feature_opts = [True, False] if self.cb_param_f.isChecked() else [False]
        entropy_opts = [True, False] if self.cb_entropy.isChecked() else [False]
        seq_len_opts = [True, False] if self.cb_seq_len.isChecked() else [False]

        algo_params = {}
        for pname, edit in self._param_edits.items():
            text = edit.text().strip()
            if not text:
                continue
            spec = self._param_specs[pname]
            values = parse_param_value(text, spec)
            if values:
                algo_params[pname] = values

        decay_raw = self.decay_edit.text().strip()
        decay_values = parse_values(decay_raw, float) if decay_raw else [0.2]

        total_vec = 0
        for method in methods:
            for _use_pf in param_feature_opts:
                for _use_ef in entropy_opts:
                    for _use_sl in seq_len_opts:
                        if method == 'window_count_weighted':
                            total_vec += len(decay_values)
                        else:
                            total_vec += 1

        total_algo = 1
        for vals in algo_params.values():
            total_algo *= len(vals)

        total = total_vec * total_algo

        has_test = self._test_data is not None and self.test_src_group.checkedId() == 1
        if has_test:
            eval_info = f'检测数据: {os.path.basename(self._test_data_path)} ({len(self._test_data)} 行)'
        else:
            eval_info = '检测数据: 使用训练数据'

        reply = QMessageBox.question(
            self, '确认开始',
            f'算法: {algo_name} [ML]\n'
            f'向量化组合: {total_vec}\n'
            f'参数组合: {total_algo}\n'
            f'总训练次数: {total}\n'
            f'{eval_info}\n\n'
            f'预计耗时: ~{total * 1.5:.0f} 秒 ({total * 1.5 / 60:.1f} 分钟)\n\n'
            f'确认开始？',
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        config = {
            'algo_type': 'ml',
            'methods': methods,
            'param_feature_opts': param_feature_opts,
            'entropy_opts': entropy_opts,
            'seq_len_opts': seq_len_opts,
            'decay_values': decay_values,
            'algorithm_name': algo_name,
            'algo_class': algo_class,
            'algo_params': algo_params,
            'test_data': self._test_data if has_test else None,
        }

        self._start_worker(config, total)

    def _on_start_dl(self, algo_name, algo_class):
        """DL 算法批量搜索启动。"""
        algo_params = {}
        for pname, edit in self._param_edits.items():
            text = edit.text().strip()
            if not text:
                continue
            spec = self._param_specs[pname]
            values = parse_param_value(text, spec)
            if values:
                algo_params[pname] = values

        total_algo = 1
        for vals in algo_params.values():
            total_algo *= len(vals)

        has_test = self._test_data is not None and self.test_src_group.checkedId() == 1
        if has_test:
            eval_info = f'检测数据: {os.path.basename(self._test_data_path)} ({len(self._test_data)} 行)'
        else:
            eval_info = '检测数据: 使用训练数据'

        reply = QMessageBox.question(
            self, '确认开始',
            f'算法: {algo_name} [DL]\n'
            f'参数组合: {total_algo}\n'
            f'总训练次数: {total_algo}\n'
            f'{eval_info}\n\n'
            f'注意: DL 算法使用组级训练 (train_by_group)\n'
            f'预计每次训练耗时: ~60-120 秒\n\n'
            f'确认开始？',
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        config = {
            'algo_type': 'dl',
            'algorithm_name': algo_name,
            'algo_class': algo_class,
            'algo_params': algo_params,
            'test_data': self._test_data if has_test else None,
        }

        self._start_worker(config, total_algo)

    def _start_worker(self, config, total_tasks):
        """启动后台搜索 Worker。"""
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.log_text.clear()
        self.result_table.clear()
        self.result_table.setRowCount(0)
        self.result_table.setColumnCount(0)
        self.save_btn.setEnabled(False)

        self.worker = SearchWorker(config)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished.connect(self._on_finished)
        self.worker.start()

    def _on_stop(self):
        if self.worker and self.worker.isRunning():
            self.worker.terminate()
            self.worker.wait(3000)
            self.log_text.append('[用户中止]')
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)

    def _on_progress(self, current: int, total: int, status: str):
        self.progress_label.setText(f'进度: {current}/{total}')
        self.log_text.append(status)
        scrollbar = self.log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _on_finished(self, results_df: pd.DataFrame):
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

        if results_df.empty:
            self.status_label.setText('搜索未产生结果，请检查日志')
            self.status_label.setStyleSheet('font-weight: bold; color: red;')
            return

        # 取 Top 50 展示
        top = results_df.head(50)
        fixed_cols = ['algorithm', 'method', 'use_param_features', 'use_entropy_features',
                      'use_seq_len_features', 'decay', 'eval_on', 'f1', 'precision',
                      'recall', 'fpr', 'threshold', 'train_time']
        if 'type' in top.columns:
            fixed_cols = ['algorithm', 'type', 'window_size', 'eval_on', 'f1',
                          'precision', 'recall', 'fpr', 'threshold', 'train_time']
        param_cols = [c for c in top.columns if c not in fixed_cols and c != 'model_path']
        cols = [c for c in fixed_cols if c in top.columns] + param_cols

        self.result_table.setRowCount(len(top))
        self.result_table.setColumnCount(len(cols))
        self.result_table.setHorizontalHeaderLabels(cols)
        self.result_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)

        for i, (_, row) in enumerate(top.iterrows()):
            for j, col in enumerate(cols):
                val = row[col]
                if isinstance(val, float):
                    val = f'{val:.4f}'
                self.result_table.setItem(i, j, QTableWidgetItem(str(val)))

        # 用颜色高亮 F1 列
        if 'f1' in cols:
            f1_col = cols.index('f1')
            for i in range(len(top)):
                item = self.result_table.item(i, f1_col)
                try:
                    f1_val = float(item.text())
                except (ValueError, TypeError):
                    continue
                if f1_val >= 0.7:
                    item.setBackground(Qt.green)
                elif f1_val >= 0.5:
                    item.setBackground(Qt.yellow)
                else:
                    item.setBackground(Qt.red)

        best = results_df.iloc[0]
        if 'type' in results_df.columns:
            extra = f'type={best.get("type", "")} window_size={best.get("window_size", "")}'
        else:
            extra = f'method={best.get("method", "")}'
        eval_info = f' | 评估: {best.get("eval_on", "train_data")}'
        self.status_label.setText(
            f'搜索完成 | 算法={best.get("algorithm", "")} {extra}'
            f' | Precision={best["precision"]:.4f}'
            f' Recall={best["recall"]:.4f}'
            f' F1={best["f1"]:.4f}'
            f' FPR={best["fpr"]:.4f}'
            f' 训练时间={best["train_time"]:.2f}s'
            f'{eval_info}'
        )
        self.status_label.setStyleSheet('font-weight: bold; color: green;')

        csv_path = os.path.join(SCRIPT_DIR, 'search_results.csv')
        results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        self.log_text.append(f'\n结果已自动保存: {csv_path}')
        self.log_text.append(f'共 {len(results_df)} 条记录，Top 50 已显示在表格中')

        self._results_df = results_df
        self.save_btn.setEnabled(True)

    def _save_csv(self):
        if not hasattr(self, '_results_df') or self._results_df is None:
            return
        from PyQt5.QtWidgets import QFileDialog
        path, _ = QFileDialog.getSaveFileName(
            self, '保存搜索结果', os.path.join(SCRIPT_DIR, 'search_results.csv'),
            'CSV (*.csv)',
        )
        if path:
            self._results_df.to_csv(path, index=False, encoding='utf-8-sig')
            self.log_text.append(f'结果已保存: {path}')

    def check_prerequisites(self) -> bool:
        dm = self.dm
        if dm.parsed_logs is None:
            self.status_label.setText('⚠ 请先在步骤2完成日志解析')
            self.status_label.setStyleSheet('font-weight: bold; color: red;')
            return False
        if 'GroupId' not in dm.parsed_logs.columns:
            self.status_label.setText('⚠ 请在步骤2设置分组方式 (HDFS)')
            self.status_label.setStyleSheet('font-weight: bold; color: red;')
            return False
        if 'TemplateId' not in dm.parsed_logs.columns:
            self.status_label.setText('⚠ 请使用 Drain 解析 (不支持 TF-IDF)')
            self.status_label.setStyleSheet('font-weight: bold; color: red;')
            return False
        n_groups = dm.parsed_logs['GroupId'].nunique()
        has_label = 'Label' in dm.parsed_logs.columns and dm.parsed_logs['Label'].notna().any()
        self.status_label.setText(
            f'✓ 就绪 | {len(dm.parsed_logs)} 行, {n_groups} 组, '
            f'{"有标签" if has_label else "⚠ 无标签"}'
        )
        self.status_label.setStyleSheet(
            'font-weight: bold; color: green;' if has_label
            else 'font-weight: bold; color: orange;'
        )
        return True


# ═══════════════════════════════════════════════════════════
# 主窗口
# ═══════════════════════════════════════════════════════════

class BatchSearchWindow(QMainWindow):
    """批量参数搜索主窗口。"""

    STEP_NAMES = ['① 日志输入', '② Drain 解析', '③ 批量搜索']

    def __init__(self):
        super().__init__()
        self.setWindowTitle('批量参数搜索 (ML + DL)')
        self.setMinimumSize(1100, 800)
        self.dm = DataManager()
        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(5, 5, 5, 5)

        self.tab_bar = QTabBar()
        for name in self.STEP_NAMES:
            self.tab_bar.addTab(name)
        self.tab_bar.currentChanged.connect(self._on_tab_changed)
        layout.addWidget(self.tab_bar)

        self.stack = QStackedWidget()
        self.step1 = Step1Input()
        self.step2 = Step2Drain()
        self.step3 = Step3BatchSearch()

        self.stack.addWidget(self.step1)
        self.stack.addWidget(self.step2)
        self.stack.addWidget(self.step3)

        layout.addWidget(self.stack)

    def _on_tab_changed(self, index):
        widgets = [self.step1, self.step2, self.step3]
        target = widgets[index]

        if not target.check_prerequisites():
            self.tab_bar.blockSignals(True)
            prev_index = self.stack.currentIndex()
            if prev_index >= 0 and prev_index < self.tab_bar.count():
                self.tab_bar.setCurrentIndex(prev_index)
            self.tab_bar.blockSignals(False)
            return
        self.stack.setCurrentIndex(index)


# ═══════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════

def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = BatchSearchWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
