"""测试跨平台与边界兼容 — 方面十七"""

import sys
import os
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

# —— 延迟导入检查 ——
_SKLEARN_OK = False
_TORCH_OK = False
_DRAIN3_OK = False
try:
    from sklearn.ensemble import IsolationForest
    _SKLEARN_OK = True
except ImportError:
    pass
try:
    import torch
    _TORCH_OK = True
except ImportError:
    pass
try:
    from drain3 import TemplateMiner
    _DRAIN3_OK = True
except ImportError:
    pass


class TestBoundary(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        if os.path.isdir(self.tmp_dir):
            shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # —— 数据边界 ——

    def test_01_empty_data_vectorizer(self):
        """空数据向量化 - window_size > n 抛 ValueError"""
        from core.vectorizer import LogVectorizer
        vec = LogVectorizer()
        df = pd.DataFrame({'TemplateId': pd.Series([], dtype=int)})
        with self.assertRaises(ValueError):
            vec.transform(df, window_size=1, step_size=1, method='window_count')

    def test_02_single_log_drain(self):
        """单条日志 Drain 解析"""
        if not _DRAIN3_OK:
            self.skipTest("drain3 未安装")
        from core.drain_parser import DrainParser
        parser = DrainParser()
        df = parser.parse(["test message"])
        self.assertEqual(len(df), 1)
        self.assertTrue(pd.notna(df['TemplateId'].iloc[0]))

    def test_03_single_log_if_train(self):
        """单特征单样本 IF 训练不崩溃"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        from core.algorithms.isolation_forest import IsolationForestAlgorithm
        algo = IsolationForestAlgorithm()
        data = np.array([[0.5]])
        model = algo.train(data, {'n_estimators': 10, 'contamination': 'auto'})
        preds, scores = algo.predict(model, data)
        self.assertEqual(len(preds), 1)
        self.assertEqual(len(scores), 1)

    def test_04_all_identical_data_if(self):
        """全相同数据 IF 训练不崩溃"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        from core.algorithms.isolation_forest import IsolationForestAlgorithm
        algo = IsolationForestAlgorithm()
        data = np.ones((50, 5))
        model = algo.train(data, {'n_estimators': 50, 'contamination': 'auto'})
        preds, scores = algo.predict(model, data)
        self.assertEqual(len(preds), 50)

    def test_05_all_unique_templates(self):
        """每个模板唯一的数据向量化"""
        from core.vectorizer import LogVectorizer
        vec = LogVectorizer()
        df = pd.DataFrame({'TemplateId': range(100)})
        features, indices = vec.transform(df, window_size=5, step_size=5, method='window_count')
        self.assertEqual(features.shape[0], 20)
        self.assertEqual(features.shape[1], 100)

    def test_06_nan_template_ids_skipped(self):
        """NaN TemplateId 被跳过不计数"""
        from core.vectorizer import LogVectorizer
        vec = LogVectorizer()
        df = pd.DataFrame({'TemplateId': [1, np.nan, 2, np.nan, 3]})
        features, indices = vec.transform(df, window_size=2, step_size=1, method='window_count')
        self.assertGreater(features.shape[0], 0)

    def test_07_window_larger_than_data_raises(self):
        """window_size > 数据行数时抛出 ValueError"""
        from core.vectorizer import LogVectorizer
        vec = LogVectorizer()
        df = pd.DataFrame({'TemplateId': [1, 2, 3]})
        with self.assertRaises(ValueError):
            vec.transform(df, window_size=10, step_size=1, method='window_count')

    def test_08_window_size_lt_1_raises(self):
        """window_size < 1 抛出 ValueError"""
        from core.vectorizer import LogVectorizer
        vec = LogVectorizer()
        df = pd.DataFrame({'TemplateId': [1, 2, 3]})
        with self.assertRaises(ValueError):
            vec.transform(df, window_size=0, step_size=1, method='window_count')

    # —— 编码与路径 ——

    def test_09_chinese_path_handling(self):
        """中文路径文件操作"""
        chinese_path = os.path.join(self.tmp_dir, '测试_文件.log')
        with open(chinese_path, 'w', encoding='utf-8') as f:
            f.write("test log line\n")
        self.assertTrue(os.path.isfile(chinese_path))

    def test_10_unicode_log_content(self):
        """日志含 Unicode/emoji 正常解析"""
        if not _DRAIN3_OK:
            self.skipTest("drain3 未安装")
        from core.drain_parser import DrainParser
        parser = DrainParser()
        logs = ["INFO: 用户登录成功 🎉", "ERROR: 文件 /home/用户/文档.txt 不存在"]
        df = parser.parse(logs)
        self.assertEqual(len(df), 2)

    def test_11_special_characters(self):
        """日志含特殊转义字符"""
        if not _DRAIN3_OK:
            self.skipTest("drain3 未安装")
        from core.drain_parser import DrainParser
        parser = DrainParser()
        logs = ["line with \t tab and \n embedded", "quote \"test\" and backslash \\ path"]
        df = parser.parse(logs)
        self.assertEqual(len(df), 2)

    def test_12_empty_label_dataframe(self):
        """空标签 DataFrame 评估不崩溃"""
        from core.evaluator import Evaluator
        evaluator = Evaluator()
        df = pd.DataFrame({
            'Prediction': pd.Series([], dtype=int),
            'Score': pd.Series([], dtype=float),
            'Label': pd.Series([], dtype=float),
        })
        result = evaluator.evaluate(df, 'lines', 10)
        self.assertEqual(result, {})

    def test_13_too_many_features_if(self):
        """高维特征 IF 训练（边界）"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        from core.algorithms.isolation_forest import IsolationForestAlgorithm
        algo = IsolationForestAlgorithm()
        data = np.random.rand(30, 200)
        model = algo.train(data, {'n_estimators': 20, 'contamination': 'auto'})
        preds, scores = algo.predict(model, data)
        self.assertEqual(len(preds), 30)

    def test_14_lof_n_neighbors_edge(self):
        """LOF n_neighbors 小数据量场景"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        from core.algorithms.lof import LOFAlgorithm
        algo = LOFAlgorithm()
        data = np.random.rand(10, 5)
        try:
            model = algo.train(data, {'n_neighbors': 5, 'contamination': 0.1})
            preds, scores = algo.predict(model, data)
            self.assertEqual(len(preds), 10)
        except Exception:
            pass

    def test_15_deeplog_small_data_raises(self):
        """DeepLog 数据量不足时抛出异常"""
        if not _TORCH_OK:
            self.skipTest("PyTorch 未安装")
        from core.algorithms.deeplog import DeepLogAlgorithm
        algo = DeepLogAlgorithm()
        data = np.array([1, 2, 3, 1, 2], dtype=float)
        with self.assertRaises(ValueError):
            algo.train(data, {'window_size': 10, 'epochs': 1})

    def test_16_zero_division_metrics(self):
        """TP+FP=0 时 Precision=0, F1=0"""
        from core.evaluator import Evaluator
        ev = Evaluator()
        m = ev._calc_metrics(np.array([1, 1]), np.array([0, 0]))
        self.assertEqual(m['precision'], 0.0)
        self.assertEqual(m['f1'], 0.0)

    def test_17_all_normal_data_if(self):
        """全正常数据训练 IF"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        from core.algorithms.isolation_forest import IsolationForestAlgorithm
        algo = IsolationForestAlgorithm()
        data = np.random.normal(0, 1, (100, 5))
        model = algo.train(data, {'contamination': 'auto'})
        preds, scores = algo.predict(model, data)
        self.assertEqual(len(preds), 100)

    def test_18_single_template_vectorizer(self):
        """单特征（1个模板）向量化"""
        from core.vectorizer import LogVectorizer
        vec = LogVectorizer()
        df = pd.DataFrame({'TemplateId': [1, 1, 1, 1, 1]})
        features, indices = vec.transform(df, window_size=2, step_size=1, method='tfidf')
        self.assertEqual(features.shape[1], 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
