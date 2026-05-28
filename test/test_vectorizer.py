"""测试数据向量化功能 — 方面六"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import numpy as np
import pandas as pd
from core.vectorizer import LogVectorizer, _extract_numerical_params, N_PARAM_FEATURES


class TestLogVectorizer(unittest.TestCase):

    def setUp(self):
        """测试前准备"""
        self.vectorizer = LogVectorizer()

        # 模拟解析后的日志数据
        self.parsed_logs = pd.DataFrame({
            'TemplateId': [1, 1, 2, 2, 3, 1, 2, 3, 3, 1],
            'Template': [
                'Receiving block <*> src: <*> dest: <*>',
                'Receiving block <*> src: <*> dest: <*>',
                'PacketResponder <*> for block <*> terminating',
                'PacketResponder <*> for block <*> terminating',
                'Deleting block <*> file <*>',
                'Receiving block <*> src: <*> dest: <*>',
                'PacketResponder <*> for block <*> terminating',
                'Deleting block <*> file <*>',
                'Deleting block <*> file <*>',
                'Receiving block <*> src: <*> dest: <*>',
            ],
        })
        self.parsed_logs_with_params = pd.DataFrame({
            'TemplateId': [1, 2, 1, 2, 3, 1, 2, 3],
            'Parameters': [
                ['081109', '203518', '143', '1', 'blk_-1'],
                ['081109', '203519', '143', '0', 'blk_-1'],
                ['081109', '203520', '144', 'blk_-2', '/10.0.0.1', '/10.0.0.1'],
                ['081109', '203521', '145', 'blk_-2', '/10.0.0.2', '/10.0.0.2'],
                ['081109', '203522', '143', '2', 'blk_3'],
                ['081109', '203523', '146', '1', 'blk_3'],
                ['081109', '203524', '143', '0', 'blk_3'],
                ['081109', '203525', '147', '3', 'blk_4'],
            ],
        })

    def test_window_count_vectorization(self):
        """测试滑动窗口计数向量化"""
        print("\n" + "=" * 60)
        print("测试滑动窗口计数向量化")
        print("=" * 60)
        
        result = self.vectorizer.transform(
            self.parsed_logs,
            window_size=3,
            step_size=1,
            method='window_count'
        )
        
        self.assertIsNotNone(result, "向量化结果不应为None")
        features, _ = result
        
        print(f"[OK] 滑动窗口向量化成功")
        print(f"  原始日志数: {len(self.parsed_logs)}")
        print(f"  窗口大小: 3")
        print(f"  步长: 1")
        print(f"  特征矩阵形状: {features.shape}")
        print(f"  第一个特征向量: {features[0]}")

    def test_ngram_vectorization(self):
        """测试 N-gram 向量化"""
        print("\n" + "=" * 60)
        print("测试 N-gram 向量化")
        print("=" * 60)
        
        result = self.vectorizer.transform(
            self.parsed_logs,
            window_size=3,
            step_size=1,
            method='ngram'
        )
        
        self.assertIsNotNone(result, "向量化结果不应为None")
        features, _ = result
        
        print(f"[OK] N-gram 向量化成功")
        print(f"  特征矩阵形状: {features.shape}")
        print(f"  第一个特征向量: {features[0]}")

    def test_tfidf_vectorization(self):
        """测试 TF-IDF 向量化"""
        print("\n" + "=" * 60)
        print("测试 TF-IDF 向量化")
        print("=" * 60)

        import numpy as np
        tfidf_matrix = np.array([
            [0.1, 0.2, 0.0, 0.7],
            [0.2, 0.1, 0.5, 0.2],
            [0.0, 0.7, 0.2, 0.1],
            [0.5, 0.0, 0.3, 0.2],
        ])

        result = self.vectorizer.transform_from_tfidf_matrix(
            tfidf_matrix,
            window_size=2,
            step_size=1
        )
        
        self.assertIsNotNone(result, "TF-IDF 向量化结果不应为None")
        features, _ = result
        
        print(f"[OK] TF-IDF 向量化成功")
        print(f"  原始特征形状: {len(tfidf_matrix)} x {len(tfidf_matrix[0])}")
        print(f"  特征矩阵形状: {features.shape}")
        print(f"  第一个特征向量: {features[0]}")

    def test_different_window_sizes(self):
        """测试不同窗口大小"""
        print("\n" + "=" * 60)
        print("测试不同窗口大小")
        print("=" * 60)

        for window_size in [2, 5, 10]:
            vec = LogVectorizer()
            result = vec.transform(
                self.parsed_logs,
                window_size=window_size,
                step_size=1,
                method='window_count'
            )
            features, _ = result
            expected_count = len(self.parsed_logs) - window_size + 1
            self.assertEqual(len(features), expected_count, f"窗口大小 {window_size} 的样本数不对")
            print(f"[OK] 窗口大小 {window_size}: 生成 {len(features)} 个样本")

    # —— 窗口边界 ——

    def test_window_size_equals_data_length(self):
        """窗口大小 = 数据行数（边界，只有一个窗口）"""
        vec = LogVectorizer()
        df = pd.DataFrame({'TemplateId': [1, 2, 3]})
        features, indices = vec.transform(df, window_size=3, step_size=1, method='window_count')
        self.assertEqual(len(features), 1)

    def test_step_size_equals_window_size(self):
        """步长 = 窗口大小（无重叠）"""
        vec = LogVectorizer()
        df = pd.DataFrame({'TemplateId': [1, 2, 3, 4, 5, 6]})
        features, indices = vec.transform(df, window_size=3, step_size=3, method='window_count')
        self.assertEqual(len(features), 2)

    def test_step_size_gt_window_size(self):
        """步长 > 窗口大小（有间隔）"""
        vec = LogVectorizer()
        df = pd.DataFrame({'TemplateId': [1, 2, 3, 4, 5, 6, 7, 8]})
        features, indices = vec.transform(df, window_size=2, step_size=3, method='window_count')
        self.assertGreater(features.shape[0], 0)

    # —— 参数特征 ——

    def test_window_count_with_param_features(self):
        """use_param_features=True 时额外 +5 维"""
        vec = LogVectorizer()
        features, indices = vec.transform(
            self.parsed_logs_with_params, window_size=2, step_size=1,
            method='window_count', use_param_features=True,
        )
        n_templates = len(vec.template_vocab)
        self.assertEqual(features.shape[1], n_templates + N_PARAM_FEATURES)

    def test_window_count_without_param_features(self):
        """use_param_features=False 时仅模板维度"""
        vec = LogVectorizer()
        features, indices = vec.transform(
            self.parsed_logs_with_params, window_size=2, step_size=1,
            method='window_count', use_param_features=False,
        )
        n_templates = len(vec.template_vocab)
        self.assertEqual(features.shape[1], n_templates)

    def test_ngram_with_param_features(self):
        """N-gram + 参数特征拼接"""
        vec = LogVectorizer()
        features, indices = vec.transform(
            self.parsed_logs_with_params, window_size=3, step_size=1,
            method='ngram', use_param_features=True,
        )
        n_ngram = len(vec.ngram_vocab)
        self.assertEqual(features.shape[1], n_ngram + N_PARAM_FEATURES)

    # —— TF-IDF 细节 ——

    def test_tfidf_l2_normalized(self):
        """TF-IDF 矩阵 L2 归一化"""
        vec = LogVectorizer()
        features, _ = vec.transform(self.parsed_logs, window_size=3, step_size=1,
                                    method='tfidf')
        for i in range(len(features)):
            norm = np.linalg.norm(features[i])
            if features[i].sum() > 0:
                self.assertAlmostEqual(norm, 1.0, places=2,
                    msg=f"窗口 {i} 的 L2 范数应为 1.0，实际为 {norm:.4f}")

    def test_tfidf_with_param_features(self):
        """TF-IDF + 参数特征拼接"""
        vec = LogVectorizer()
        features, indices = vec.transform(
            self.parsed_logs_with_params, window_size=2, step_size=1,
            method='tfidf', use_param_features=True,
        )
        n_templates = len(vec.template_vocab)
        self.assertEqual(features.shape[1], n_templates + N_PARAM_FEATURES)

    # —— 配置序列化 ——

    def test_config_roundtrip_window_count(self):
        """window_count 配置序列化/反序列化后一致"""
        vec1 = LogVectorizer()
        vec1.transform(self.parsed_logs, window_size=3, step_size=2, method='window_count')
        config = vec1.get_config()
        # 验证 JSON 可序列化
        import json
        json_str = json.dumps(config)
        loaded_config = json.loads(json_str)

        vec2 = LogVectorizer()
        vec2.set_config(loaded_config)
        self.assertEqual(vec2.method, 'window_count')
        self.assertEqual(vec2.window_size, 3)
        self.assertEqual(vec2.step_size, 2)
        self.assertEqual(len(vec2.template_vocab), len(vec1.template_vocab))

    def test_config_roundtrip_ngram(self):
        """ngram 配置序列化/反序列化后一致"""
        vec1 = LogVectorizer()
        vec1.transform(self.parsed_logs, window_size=3, step_size=1, method='ngram')
        config = vec1.get_config()
        import json
        loaded = json.loads(json.dumps(config))
        vec2 = LogVectorizer()
        vec2.set_config(loaded)
        self.assertEqual(vec2.method, 'ngram')
        self.assertTrue(len(vec2.ngram_vocab) > 0)

    def test_config_roundtrip_tfidf(self):
        """tfidf 配置含 IDF 向量，序列化/反序列化后一致"""
        vec1 = LogVectorizer()
        vec1.transform(self.parsed_logs, window_size=3, step_size=1, method='tfidf')
        config = vec1.get_config()
        import json
        loaded = json.loads(json.dumps(config))
        vec2 = LogVectorizer()
        vec2.set_config(loaded)
        self.assertIsNotNone(vec2.idf)
        np.testing.assert_array_almost_equal(vec1.idf, vec2.idf)

    # —— 边界情况 ——

    def test_n_windows_zero_returns_empty(self):
        """n_windows <= 0 时返回零矩阵"""
        vec = LogVectorizer()
        df = pd.DataFrame({'TemplateId': [1, 2, 3]})
        with self.assertRaises(ValueError):
            vec.transform(df, window_size=10, step_size=1, method='window_count')

    def test_extract_numerical_params(self):
        """_extract_numerical_params 正确提取数值"""
        params = [['123', 'abc', '456'], ['2024-01-15', '789']]
        nums = _extract_numerical_params(params)
        self.assertIn(123.0, nums)
        self.assertIn(456.0, nums)
        self.assertIn(789.0, nums)

    def test_ngram_vocab_less_than_100(self):
        """N-gram 词汇表不足 100 个时正确处理"""
        vec = LogVectorizer()
        df = pd.DataFrame({'TemplateId': [1, 2, 1, 2]})
        features, _ = vec.transform(df, window_size=2, step_size=1, method='ngram')
        self.assertLessEqual(len(vec.ngram_vocab), 100)
        self.assertGreaterEqual(features.shape[1], 1)

    def test_transform_from_tfidf_matrix(self):
        """稀疏矩阵自动转密集，窗口内取均值"""
        vec = LogVectorizer()
        tfidf_matrix = np.array([
            [0.1, 0.9, 0.0],
            [0.2, 0.8, 0.0],
            [0.3, 0.0, 0.7],
            [0.4, 0.0, 0.6],
        ])
        features, indices = vec.transform_from_tfidf_matrix(
            tfidf_matrix, window_size=2, step_size=1,
        )
        self.assertEqual(features.shape, (3, 3))
        # 第一个窗口应取前两行均值
        expected_first = np.array([0.15, 0.85, 0.0])
        np.testing.assert_array_almost_equal(features[0], expected_first)


if __name__ == '__main__':
    print("=" * 60)
    print("LogVectorizer 功能测试")
    print("=" * 60)
    unittest.main(verbosity=2)

