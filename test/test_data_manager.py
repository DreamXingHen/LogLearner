"""测试 DataManager 全局状态管理 — 方面二"""

import sys
import os
import unittest
import gc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from core.data_manager import DataManager


class TestDataManager(unittest.TestCase):

    def setUp(self):
        dm = DataManager()
        dm.clear_all()
        gc.collect()

    def test_01_singleton_same_instance(self):
        """多次 DataManager() 返回同一对象"""
        dm1 = DataManager()
        dm2 = DataManager()
        self.assertIs(dm1, dm2, "单例模式失效")
        self.assertEqual(id(dm1), id(dm2))

    def test_02_cross_module_same_instance(self):
        """跨模块导入共享同一实例"""
        from core import DataManager as DM1
        from core.data_manager import DataManager as DM2
        self.assertIs(DM1(), DM2())

    def test_03_initial_state_none(self):
        """初始状态：raw_logs/parsed_logs/detection_results 为 None"""
        dm = DataManager()
        dm.clear_all()
        self.assertIsNone(dm.raw_logs)
        self.assertIsNone(dm.parsed_logs)
        self.assertIsNone(dm.detection_results)

    def test_04_initial_state_flags(self):
        """初始状态标志为 False"""
        dm = DataManager()
        dm.clear_all()
        self.assertFalse(dm.is_parsed)
        self.assertFalse(dm.is_ml_trained)
        self.assertFalse(dm.is_detected)
        self.assertFalse(dm.has_labels)
        self.assertFalse(dm.has_timestamp)

    def test_05_initial_threshold(self):
        """threshold 初始为 0.5"""
        dm = DataManager()
        dm.clear_all()
        self.assertEqual(dm.threshold, 0.5)

    def test_06_initial_vectorization_fields(self):
        """vectorization_method/tfidf_features/tfidf_vectorizer 初始为 None"""
        dm = DataManager()
        dm.clear_all()
        self.assertIsNone(dm.vectorization_method)
        self.assertIsNone(dm.tfidf_features)
        self.assertIsNone(dm.tfidf_vectorizer)

    def test_07_clear_all_resets_all(self):
        """clear_all() 重置所有下游状态"""
        dm = DataManager()
        dm.raw_logs = pd.DataFrame({'LineId': [1], 'RawContent': ['test']})
        dm.parsed_logs = pd.DataFrame({'LineId': [1], 'TemplateId': [0]})
        dm.detection_results = pd.DataFrame({'Prediction': [1]})
        dm.is_parsed = True
        dm.is_ml_trained = True
        dm.is_detected = True
        dm.has_labels = True
        dm.has_timestamp = True
        dm.threshold = 0.8
        dm.vectorization_method = 'drain'
        dm.tfidf_features = np.array([1, 2, 3])
        dm.tfidf_vectorizer = object()

        dm.clear_all()

        self.assertIsNone(dm.raw_logs)
        self.assertIsNone(dm.parsed_logs)
        self.assertIsNone(dm.detection_results)
        self.assertFalse(dm.is_parsed)
        self.assertFalse(dm.is_ml_trained)
        self.assertFalse(dm.is_detected)
        self.assertFalse(dm.has_labels)
        self.assertFalse(dm.has_timestamp)
        self.assertEqual(dm.threshold, 0.5)
        self.assertIsNone(dm.vectorization_method)
        self.assertIsNone(dm.tfidf_features)
        self.assertIsNone(dm.tfidf_vectorizer)

    def test_08_state_persists_across_accesses(self):
        """状态标志在多次访问间保持"""
        dm = DataManager()
        dm.clear_all()
        dm.is_parsed = True
        dm.has_labels = True
        dm2 = DataManager()
        self.assertTrue(dm2.is_parsed)
        self.assertTrue(dm2.has_labels)

    def test_09_clear_all_triggers_gc(self):
        """clear_all 触发 gc (验证不崩溃即可)"""
        dm = DataManager()
        dm.raw_logs = pd.DataFrame({'x': range(10000)})
        dm.parsed_logs = pd.DataFrame({'y': range(10000)})
        # 不应崩溃
        dm.clear_all()


if __name__ == '__main__':
    unittest.main(verbosity=2)
