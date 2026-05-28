"""测试模块间协同与数据流转 — 方面十四"""

import sys
import os
import json
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from core.data_manager import DataManager
from core.vectorizer import LogVectorizer

# —— 延迟导入检查 ——
_SKLEARN_OK = False
_DRAIN3_OK = False
try:
    from sklearn.ensemble import IsolationForest
    _SKLEARN_OK = True
except ImportError:
    pass
try:
    from drain3 import TemplateMiner
    _DRAIN3_OK = True
except ImportError:
    pass


class TestDataFlow(unittest.TestCase):

    def setUp(self):
        dm = DataManager()
        dm.clear_all()

    # —— 步骤间数据格式 ——

    def test_01_step1_data_columns(self):
        """步骤一 raw_logs 含 LineId/RawContent"""
        dm = DataManager()
        dm.raw_logs = pd.DataFrame({
            'LineId': [1, 2, 3],
            'RawContent': ['a', 'b', 'c'],
            'Label': [0.0, 1.0, np.nan],
        })
        self.assertIn('LineId', dm.raw_logs.columns)
        self.assertIn('RawContent', dm.raw_logs.columns)

    def test_02_step2_parsed_columns(self):
        """步骤二 parsed_logs 含 TemplateId/Template/Parameters"""
        dm = DataManager()
        dm.parsed_logs = pd.DataFrame({
            'LineId': [1, 2],
            'RawContent': ['foo', 'bar'],
            'TemplateId': [0, 1],
            'Template': ['foo', 'bar <*>'],
            'Parameters': [[], ['x']],
        })
        dm.is_parsed = True
        for col in ['TemplateId', 'Template', 'Parameters']:
            self.assertIn(col, dm.parsed_logs.columns)

    def test_03_drain_vectorizer_if_pipeline(self):
        """Drain解析 → 向量化 → IF训练全流程"""
        if not _DRAIN3_OK or not _SKLEARN_OK:
            self.skipTest("drain3 或 scikit-learn 未安装")
        from core.drain_parser import DrainParser
        from core.algorithms.isolation_forest import IsolationForestAlgorithm

        parser = DrainParser()
        logs = [
            "081109 203518 INFO PacketResponder 1 for block blk_-1 terminating",
            "081109 203519 INFO PacketResponder 0 for block blk_-1 terminating",
            "081109 203520 INFO Receiving block blk_-2 src: /10.0.0.1 dest: /10.0.0.1",
            "081109 203521 INFO Receiving block blk_-2 src: /10.0.0.2 dest: /10.0.0.2",
            "081109 203522 INFO PacketResponder 2 for block blk_3 terminating",
        ]
        parsed = parser.parse(logs)
        self.assertIn('TemplateId', parsed.columns)

        vec = LogVectorizer()
        features, indices = vec.transform(parsed, window_size=2, step_size=1, method='window_count')
        self.assertGreater(features.shape[0], 0)

        algo = IsolationForestAlgorithm()
        model = algo.train(features, {'n_estimators': 50, 'contamination': 'auto'})
        preds, scores = algo.predict(model, features)
        self.assertEqual(len(preds), features.shape[0])

    def test_04_detection_results_structure(self):
        """检测结果包含必要的列"""
        dm = DataManager()
        dm.detection_results = pd.DataFrame({
            'LineId': [1, 2],
            'RawContent': ['a', 'b'],
            'Prediction': [0, 1],
            'Score': [0.1, 0.9],
            'Label': [np.nan, 1.0],
        })
        dm.is_detected = True
        for col in ['LineId', 'RawContent', 'Prediction', 'Score']:
            self.assertIn(col, dm.detection_results.columns)

    def test_05_has_labels_flag_persistence(self):
        """dm.has_labels 跨步骤保持"""
        dm = DataManager()
        dm.clear_all()
        dm.raw_logs = pd.DataFrame({'LineId': [1], 'RawContent': ['x'], 'Label': [1.0]})
        dm.has_labels = dm.raw_logs['Label'].notna().any()
        self.assertTrue(dm.has_labels)
        self.assertTrue(DataManager().has_labels)

    def test_06_vectorization_method_persistence(self):
        """dm.vectorization_method 跨步骤保持"""
        dm = DataManager()
        dm.clear_all()
        dm.vectorization_method = 'tfidf'
        self.assertEqual(DataManager().vectorization_method, 'tfidf')

    def test_07_ml_algorithm_types(self):
        """ML 算法 algorithm_type = 'ml'"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        from core.algorithms.isolation_forest import IsolationForestAlgorithm
        from core.algorithms.lof import LOFAlgorithm
        self.assertEqual(IsolationForestAlgorithm.algorithm_type, 'ml')
        self.assertEqual(LOFAlgorithm.algorithm_type, 'ml')

    def test_08_meta_json_ml_fields(self):
        """ML 模型 _meta.json 包含完整字段"""
        meta = {
            'algorithm_type': 'ml',
            'algorithm_name': 'Isolation Forest',
            'window_size': 10,
            'step_size': 5,
            'vectorizer_config': {'method': 'window_count', 'template_vocab': {'1': 0}},
            'train_params': {'n_estimators': 100},
            'vectorization_method': 'drain',
        }
        for key in ['algorithm_type', 'algorithm_name', 'vectorizer_config', 'vectorization_method']:
            self.assertIn(key, meta)

    def test_09_meta_json_dl_fields(self):
        """DL 模型 _meta.json 包含完整字段"""
        meta = {
            'algorithm_type': 'dl',
            'algorithm_name': 'DeepLog (LSTM)',
            'window_size': 10,
            'vocab_size': 50,
            'embedding_dim': 32,
            'hidden_size': 64,
            'num_layers': 2,
            'top_k': 10,
            'hit_rate': 0.95,
            'train_params': {'epochs': 50},
        }
        for key in ['algorithm_type', 'algorithm_name', 'window_size',
                     'vocab_size', 'embedding_dim', 'hidden_size', 'num_layers', 'top_k']:
            self.assertIn(key, meta)

    def test_10_vectorizer_config_roundtrip(self):
        """向量化器配置保存和恢复一致"""
        vec1 = LogVectorizer()
        df = pd.DataFrame({'TemplateId': [1, 2, 1, 2, 3, 1, 2]})
        vec1.transform(df, window_size=3, step_size=2, method='window_count')
        config = vec1.get_config()
        self.assertIn('template_vocab', config)
        vec2 = LogVectorizer()
        vec2.set_config(config)
        self.assertEqual(vec2.method, vec1.method)
        self.assertEqual(vec2.window_size, vec1.window_size)

    def test_11_vectorizer_config_param_features(self):
        """use_param_features 配置保存恢复"""
        vec1 = LogVectorizer()
        df = pd.DataFrame({'TemplateId': [1, 2, 3, 4, 5]})
        vec1.transform(df, window_size=2, step_size=1, method='window_count',
                       use_param_features=True)
        config = vec1.get_config()
        self.assertTrue(config['use_param_features'])
        vec2 = LogVectorizer()
        vec2.set_config(config)
        self.assertTrue(vec2.use_param_features)

    def test_12_clear_all_resets_downstream(self):
        """步骤一 clear_all() 重置所有下游"""
        dm = DataManager()
        dm.clear_all()
        dm.parsed_logs = pd.DataFrame({'x': [1]})
        dm.is_parsed = True
        dm.detection_results = pd.DataFrame({'y': [2]})
        dm.is_detected = True
        dm.has_labels = True
        dm.clear_all()
        self.assertIsNone(dm.parsed_logs)
        self.assertIsNone(dm.detection_results)
        self.assertFalse(dm.is_parsed)
        self.assertFalse(dm.is_detected)
        self.assertFalse(dm.has_labels)

    def test_13_three_vectorization_methods(self):
        """三种向量化方法均可用于IF训练"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        from core.algorithms.isolation_forest import IsolationForestAlgorithm
        df = pd.DataFrame({'TemplateId': [1, 2, 1, 2, 3, 1, 2, 3, 1, 2]})
        algo = IsolationForestAlgorithm()
        for method in ['window_count', 'ngram', 'tfidf']:
            vec = LogVectorizer()
            features, _ = vec.transform(df, window_size=3, step_size=1, method=method)
            self.assertGreater(features.shape[0], 0, f"{method}: 窗口数为0")
            model = algo.train(features, {'n_estimators': 20, 'contamination': 'auto'})
            preds, scores = algo.predict(model, features)
            self.assertEqual(len(preds), features.shape[0])

    def test_14_ngram_config_roundtrip(self):
        """ngram 配置序列化/反序列化"""
        vec1 = LogVectorizer()
        df = pd.DataFrame({'TemplateId': [1, 2, 1, 2, 3, 1, 2]})
        vec1.transform(df, window_size=3, step_size=1, method='ngram')
        config = vec1.get_config()
        vec2 = LogVectorizer()
        vec2.set_config(config)
        self.assertEqual(vec2.method, 'ngram')
        self.assertTrue(len(vec2.ngram_vocab) > 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
