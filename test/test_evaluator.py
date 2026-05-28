"""测试评估模块 — 方面九"""

import sys
import os
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from core.evaluator import Evaluator


class TestEvaluator(unittest.TestCase):

    def setUp(self):
        self.evaluator = Evaluator()

    def _make_results(self, labels, predictions, scores=None):
        n = len(labels)
        if scores is None:
            scores = np.random.rand(n)
        return pd.DataFrame({
            'LineId': range(1, n + 1),
            'RawContent': ['log'] * n,
            'Prediction': predictions,
            'Score': scores,
            'Label': labels,
        })

    def test_01_no_label_returns_empty(self):
        """无标签列返回空字典"""
        df = pd.DataFrame({'Prediction': [0, 1], 'Score': [0.1, 0.9]})
        result = self.evaluator.evaluate(df, 'lines', 10)
        self.assertEqual(result, {})

    def test_02_all_nan_label_returns_empty(self):
        """全 NaN 标签返回空字典"""
        df = self._make_results([np.nan, np.nan], [0, 1])
        result = self.evaluator.evaluate(df, 'lines', 10)
        self.assertEqual(result, {})

    def test_03_row_metrics_all_correct(self):
        """全正确预测的行级指标"""
        df = self._make_results([0, 1, 1, 0], [0, 1, 1, 0])
        result = self.evaluator.evaluate(df, 'lines', 100)
        rm = result['row_metrics']
        self.assertEqual(rm['tp'], 2)
        self.assertEqual(rm['tn'], 2)
        self.assertEqual(rm['fp'], 0)
        self.assertEqual(rm['fn'], 0)
        self.assertEqual(rm['f1'], 1.0)

    def test_04_row_metrics_mixed(self):
        """混合预测的行级指标"""
        df = self._make_results([1, 1, 0, 0], [1, 0, 0, 1])
        result = self.evaluator.evaluate(df, 'lines', 100)
        rm = result['row_metrics']
        self.assertEqual(rm['tp'], 1)
        self.assertEqual(rm['tn'], 1)
        self.assertEqual(rm['fp'], 1)
        self.assertEqual(rm['fn'], 1)

    def test_05_block_metrics_by_lines(self):
        """按行数分块的块级评估"""
        labels = [1, 1, 0, 0, 0, 0]  # 块0: max=1, 块1: max=0
        preds =  [1, 0, 0, 0, 1, 0]  # 块0: max=1, 块1: max=1
        df = self._make_results(labels, preds)
        result = self.evaluator.evaluate(df, 'lines', 3)
        bm = result['block_metrics']
        self.assertEqual(bm['tp'], 1)  # 块0 正确标记异常
        self.assertEqual(bm['fp'], 1)  # 块1 错误标记异常

    def test_06_block_metrics_by_time(self):
        """按时间分块"""
        df = pd.DataFrame({
            'LineId': range(1, 5),
            'Prediction': [1, 0, 1, 0],
            'Score': [0.9, 0.1, 0.8, 0.2],
            'Label': [1, 1, 0, 0],
            'Timestamp': pd.to_datetime([
                '2024-01-01 00:00:00',
                '2024-01-01 00:00:30',
                '2024-01-01 00:01:00',
                '2024-01-01 00:01:30',
            ]),
        })
        result = self.evaluator.evaluate(df, 'time', 60)
        self.assertIn('block_metrics', result)
        self.assertIn('row_metrics', result)

    def test_07_time_block_no_timestamp_raises(self):
        """无时间戳时按时间分组抛出 ValueError"""
        df = self._make_results([0, 1], [0, 1])
        with self.assertRaises(ValueError):
            self.evaluator.evaluate(df, 'time', 60)

    def test_08_precompute_block_stats_lines(self):
        """precompute_block_stats 按行数"""
        df = self._make_results([1, 0, 1, 0], [1, 0, 1, 0], scores=[0.9, 0.1, 0.8, 0.2])
        stats = self.evaluator.precompute_block_stats(df, 'lines', 2)
        self.assertEqual(len(stats), 2)
        self.assertIn('block_true', stats.columns)
        self.assertIn('block_max_score', stats.columns)

    def test_09_precompute_block_stats_time(self):
        """precompute_block_stats 按时间"""
        df = pd.DataFrame({
            'Prediction': [1, 0, 1, 0],
            'Score': [0.9, 0.1, 0.8, 0.2],
            'Label': [1, 1, 0, 0],
            'Timestamp': pd.to_datetime([
                '2024-01-01 00:00:00',
                '2024-01-01 00:00:30',
                '2024-01-01 00:01:00',
                '2024-01-01 00:01:30',
            ]),
        })
        stats = self.evaluator.precompute_block_stats(df, 'time', 60)
        self.assertIsNotNone(stats)
        self.assertIn('block_true', stats.columns)

    def test_10_precompute_no_label_returns_none(self):
        """无 Label 列时 precompute 返回 None"""
        df = pd.DataFrame({'Prediction': [0, 1], 'Score': [0.1, 0.9]})
        stats = self.evaluator.precompute_block_stats(df, 'lines', 10)
        self.assertIsNone(stats)

    def test_11_zero_division_handling(self):
        """分母为 0 时各指标为 0.0"""
        result = self.evaluator.evaluate(
            self._make_results([0, 0], [1, 1]),
            'lines', 10
        )
        rm = result['row_metrics']
        self.assertEqual(rm['precision'], 0.0)
        self.assertEqual(rm['recall'], 0.0)

    def test_12_fpr_calculation(self):
        """FPR = FP/(FP+TN) 计算正确"""
        df = self._make_results([0, 0, 1, 1], [0, 0, 1, 1])
        result = self.evaluator.evaluate(df, 'lines', 100)
        rm = result['row_metrics']
        self.assertEqual(rm['fpr'], 0.0)

        df2 = self._make_results([0, 0, 1, 1], [1, 0, 1, 1])
        result2 = self.evaluator.evaluate(df2, 'lines', 100)
        self.assertEqual(result2['row_metrics']['fpr'], 0.5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
