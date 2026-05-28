"""集成测试：测试完整流程 — 方面十五"""

import sys
import os
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import pandas as pd
import numpy as np

# —— 延迟导入检查 ——
_SKLEARN_OK = False
_TORCH_OK = False
_EIF_OK = False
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
    import eif
    _EIF_OK = True
except ImportError:
    pass
try:
    from drain3 import TemplateMiner
    _DRAIN3_OK = True
except ImportError:
    pass


class TestIntegration(unittest.TestCase):

    def setUp(self):
        self.test_logs = [
            "081109 203518 143 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_-1349036855007044138 terminating",
            "081109 203519 143 INFO dfs.DataNode$PacketResponder: PacketResponder 0 for block blk_-1349036855007044138 terminating",
            "081109 203520 144 INFO dfs.DataNode: Receiving block blk_-1608999687919862906 src: /10.250.19.102:50010 dest: /10.250.19.102:50010",
            "081109 203521 145 INFO dfs.DataNode: Receiving block blk_-1608999687919862906 src: /10.250.19.103:50010 dest: /10.250.19.103:50010",
            "081109 203522 143 INFO dfs.DataNode$PacketResponder: PacketResponder 2 for block blk_8229193803249474721 terminating",
            "081109 203523 146 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_8229193803249474721 terminating",
            "081109 203524 143 INFO dfs.DataNode$PacketResponder: PacketResponder 0 for block blk_8229193803249474721 terminating",
        ]
        self.tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        if os.path.isdir(self.tmp_dir):
            shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _get_parser_and_vec(self):
        from core.drain_parser import DrainParser
        from core.vectorizer import LogVectorizer
        return DrainParser(), LogVectorizer()

    def test_drain_if_workflow(self):
        """Drain + IsolationForest 全流程"""
        if not _DRAIN3_OK or not _SKLEARN_OK:
            self.skipTest("drain3 或 scikit-learn 未安装")
        from core.algorithms.isolation_forest import IsolationForestAlgorithm
        parser, vec = self._get_parser_and_vec()
        parsed = parser.parse(self.test_logs)
        features, _ = vec.transform(parsed, window_size=3, step_size=1, method='window_count')
        algo = IsolationForestAlgorithm()
        model = algo.train(features, {'n_estimators': 50, 'contamination': 'auto'})
        preds, scores = algo.predict(model, features)
        self.assertEqual(len(preds), features.shape[0])

    def test_drain_lof_workflow(self):
        """Drain + LOF 全流程"""
        if not _DRAIN3_OK or not _SKLEARN_OK:
            self.skipTest("drain3 或 scikit-learn 未安装")
        from core.algorithms.lof import LOFAlgorithm
        parser, vec = self._get_parser_and_vec()
        parsed = parser.parse(self.test_logs)
        features, _ = vec.transform(parsed, window_size=3, step_size=1, method='window_count')
        algo = LOFAlgorithm()
        model = algo.train(features, {'n_neighbors': 3, 'contamination': 'auto'})
        preds, scores = algo.predict(model, features)
        self.assertEqual(len(preds), features.shape[0])

    def test_tfidf_if_workflow(self):
        """TF-IDF 向量化 + IF 全流程"""
        if not _DRAIN3_OK or not _SKLEARN_OK:
            self.skipTest("drain3 或 scikit-learn 未安装")
        from core.algorithms.isolation_forest import IsolationForestAlgorithm
        parser, vec = self._get_parser_and_vec()
        parsed = parser.parse(self.test_logs)
        features, _ = vec.transform(parsed, window_size=3, step_size=1, method='tfidf')
        algo = IsolationForestAlgorithm()
        model = algo.train(features, {'n_estimators': 50, 'contamination': 'auto'})
        preds, scores = algo.predict(model, features)
        self.assertEqual(len(preds), features.shape[0])

    def test_ngram_if_workflow(self):
        """N-gram 向量化 + IF 全流程"""
        if not _DRAIN3_OK or not _SKLEARN_OK:
            self.skipTest("drain3 或 scikit-learn 未安装")
        from core.algorithms.isolation_forest import IsolationForestAlgorithm
        parser, vec = self._get_parser_and_vec()
        parsed = parser.parse(self.test_logs)
        features, _ = vec.transform(parsed, window_size=3, step_size=1, method='ngram')
        algo = IsolationForestAlgorithm()
        model = algo.train(features, {'n_estimators': 50, 'contamination': 'auto'})
        preds, scores = algo.predict(model, features)
        self.assertEqual(len(preds), features.shape[0])

    def test_tfidf_matrix_workflow(self):
        """TF-IDF 矩阵模式 + IF 全流程"""
        if not _DRAIN3_OK or not _SKLEARN_OK:
            self.skipTest("drain3 或 scikit-learn 未安装")
        from core.algorithms.isolation_forest import IsolationForestAlgorithm
        from sklearn.feature_extraction.text import TfidfVectorizer
        from core.vectorizer import LogVectorizer
        parser = self._get_parser_and_vec()[0]
        parsed = parser.parse(self.test_logs)
        tvec = TfidfVectorizer(max_features=10)
        raw_texts = parsed['Template'].tolist()
        tfidf_matrix = tvec.fit_transform(raw_texts)
        vec = LogVectorizer()
        features, _ = vec.transform_from_tfidf_matrix(tfidf_matrix, window_size=3, step_size=1)
        algo = IsolationForestAlgorithm()
        model = algo.train(features, {'n_estimators': 50, 'contamination': 'auto'})
        preds, scores = algo.predict(model, features)
        self.assertEqual(len(preds), features.shape[0])

    def test_with_labeled_data_and_evaluation(self):
        """带标签数据全流程 + 评估"""
        if not _DRAIN3_OK or not _SKLEARN_OK:
            self.skipTest("drain3 或 scikit-learn 未安装")
        from core.algorithms.isolation_forest import IsolationForestAlgorithm
        from core.evaluator import Evaluator
        parser, vec = self._get_parser_and_vec()
        parsed = parser.parse(self.test_logs * 3)
        parsed['Label'] = [0] * 15 + [1] * 4 + [0] * 2
        features, indices = vec.transform(parsed, window_size=3, step_size=1, method='window_count')
        algo = IsolationForestAlgorithm()
        model = algo.train(features, {'n_estimators': 50})
        preds_w, scores_w = algo.predict(model, features)
        n = len(parsed)
        line_preds = np.zeros(n, dtype=int)
        line_scores = np.zeros(n, dtype=float)
        for w in range(len(indices)):
            start = indices[w]
            end = min(start + 3, n)
            line_scores[start:end] = np.maximum(line_scores[start:end], scores_w[w])
            if preds_w[w] == 1:
                line_preds[start:end] = 1
        result = pd.DataFrame({
            'LineId': range(1, n + 1),
            'Prediction': line_preds,
            'Score': line_scores,
            'Label': parsed['Label'].values if 'Label' in parsed.columns else [0]*n,
        })
        evaluator = Evaluator()
        metrics = evaluator.evaluate(result, 'lines', 100)
        self.assertIn('row_metrics', metrics)

    def test_drain_eif_workflow(self):
        """Drain + Extended IF 全流程"""
        if not _DRAIN3_OK or not _EIF_OK:
            self.skipTest("drain3 或 eif 未安装")
        from core.algorithms.extended_if import ExtendedIFAlgorithm
        parser, vec = self._get_parser_and_vec()
        parsed = parser.parse(self.test_logs)
        features, _ = vec.transform(parsed, window_size=3, step_size=1, method='window_count')
        algo = ExtendedIFAlgorithm()
        model = algo.train(features, {'n_trees': 20})
        preds, scores = algo.predict(model, features)
        self.assertEqual(len(preds), features.shape[0])

    def test_drain_deeplog_workflow(self):
        """Drain + DeepLog 全流程"""
        if not _DRAIN3_OK or not _TORCH_OK:
            self.skipTest("drain3 或 PyTorch 未安装")
        from core.algorithms.deeplog import DeepLogAlgorithm
        parser = self._get_parser_and_vec()[0]
        parsed = parser.parse(self.test_logs * 5)
        template_ids = parsed['TemplateId'].values
        algo = DeepLogAlgorithm()
        model = algo.train(template_ids, {
            'window_size': 5, 'hidden_size': 16,
            'epochs': 3, 'batch_size': '32',
        })
        preds, scores = algo.predict(model, template_ids)
        self.assertEqual(len(preds), len(template_ids))

    def test_single_template_data(self):
        """单模板数据全流程（边界）"""
        if not _DRAIN3_OK or not _SKLEARN_OK:
            self.skipTest("drain3 或 scikit-learn 未安装")
        from core.algorithms.isolation_forest import IsolationForestAlgorithm
        parser, vec = self._get_parser_and_vec()
        logs = ["PacketResponder 1 for block blk_-1 terminating"] * 20
        parsed = parser.parse(logs)
        features, _ = vec.transform(parsed, window_size=3, step_size=1, method='ngram')
        algo = IsolationForestAlgorithm()
        model = algo.train(features, {'n_estimators': 10, 'contamination': 'auto'})
        preds, scores = algo.predict(model, features)
        self.assertEqual(len(preds), features.shape[0])

    def test_many_logs_pipeline(self):
        """大量日志 pipeline（检查结果结构）"""
        if not _DRAIN3_OK:
            self.skipTest("drain3 未安装")
        from core.drain_parser import DrainParser
        from core.vectorizer import LogVectorizer
        parser = DrainParser()
        logs = self.test_logs * 30  # 210 条
        parsed = parser.parse(logs)
        vec = LogVectorizer()
        features, indices = vec.transform(parsed, window_size=5, step_size=5, method='window_count')
        # 验证窗口数公式
        expected = (len(parsed) - 5) // 5 + 1
        self.assertEqual(len(features), expected)


if __name__ == '__main__':
    print("=" * 60)
    print("集成测试")
    print("=" * 60)
    unittest.main(verbosity=2)
