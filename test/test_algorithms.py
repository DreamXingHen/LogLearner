"""测试各异常检测算法功能 — 方面七"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import tempfile
import numpy as np

# —— 延迟导入，处理依赖缺失 ——
_SKLEARN_OK = False
_TORCH_OK = False
_EIF_OK = False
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
_PYOD_OK = False
try:
    from pyod.models.ecod import ECOD
    from pyod.models.copod import COPOD
    _PYOD_OK = True
except ImportError:
    pass

if _SKLEARN_OK:
    from core.algorithms.isolation_forest import IsolationForestAlgorithm
    from core.algorithms.lof import LOFAlgorithm
if _EIF_OK:
    from core.algorithms.extended_if import ExtendedIFAlgorithm
if _TORCH_OK:
    from core.algorithms.deeplog import DeepLogAlgorithm
if _PYOD_OK:
    from core.algorithms.ecod import ECODAlgorithm
    from core.algorithms.copod import COPODAlgorithm
if _SKLEARN_OK:
    from core.algorithms.kmeans import KMeansAlgorithm


class TestAlgorithms(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        self.normal_data = np.random.normal(0, 1, (100, 5))
        self.outliers = np.random.normal(10, 1, (20, 5))
        self.X = np.vstack([self.normal_data, self.outliers])
        self.template_sequence = np.random.randint(1, 10, 200)
        self.tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        if os.path.isdir(self.tmp_dir):
            shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # —— BaseAlgorithm 抽象基类 ——

    def test_base_algorithm_cannot_instantiate(self):
        """BaseAlgorithm 不能直接实例化"""
        from core.algorithms.base import BaseAlgorithm
        with self.assertRaises(TypeError):
            BaseAlgorithm()

    # —— IF 测试 ——

    def test_if_algorithm_type(self):
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        algo = IsolationForestAlgorithm()
        self.assertEqual(algo.algorithm_type, 'ml')

    def test_if_train_basic(self):
        """IF 训练成功 + 默认参数检查"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        algo = IsolationForestAlgorithm()
        default_params = algo.get_default_params()
        self.assertIn('name', default_params)
        model_dict = algo.train(self.X, {'n_estimators': 100, 'contamination': 'auto'})
        self.assertIn('model', model_dict)
        self.assertIn('params', model_dict)
        preds, scores = algo.predict(model_dict, self.X)
        self.assertEqual(len(preds), len(self.X))
        self.assertEqual(len(scores), len(self.X))

    def test_if_contamination_auto_and_float(self):
        """IF contamination='auto' 和 float 均训练成功"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        algo = IsolationForestAlgorithm()
        for c in ['auto', 0.1]:
            model = algo.train(self.X, {'contamination': c, 'n_estimators': 30})
            self.assertIn('model', model)

    def test_if_prediction_labels_are_01(self):
        """IF 预测标签为 0 或 1"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        algo = IsolationForestAlgorithm()
        model = algo.train(self.X, {'n_estimators': 50})
        preds, scores = algo.predict(model, self.X)
        self.assertTrue(np.all((preds == 0) | (preds == 1)))

    def test_if_score_range(self):
        """IF 分数范围在 [0, 1]"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        algo = IsolationForestAlgorithm()
        model = algo.train(self.X, {'n_estimators': 50})
        preds, scores = algo.predict(model, self.X)
        self.assertGreaterEqual(scores.min(), -0.01)
        self.assertLessEqual(scores.max(), 1.01)

    def test_if_save_load_consistency(self):
        """IF 保存/加载后预测结果一致"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        algo = IsolationForestAlgorithm()
        model = algo.train(self.X, {'n_estimators': 50})
        preds1, scores1 = algo.predict(model, self.X)
        algo.save_model(model, self.tmp_dir)
        loaded = algo.load_model(self.tmp_dir)
        preds2, scores2 = algo.predict(loaded, self.X)
        np.testing.assert_array_equal(preds1, preds2)
        np.testing.assert_array_almost_equal(scores1, scores2)

    def test_if_all_identical_scores(self):
        """IF 全相同数据不崩溃"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        algo = IsolationForestAlgorithm()
        data = np.ones((30, 3))
        model = algo.train(data, {'n_estimators': 10, 'contamination': 'auto'})
        preds, scores = algo.predict(model, data)
        self.assertEqual(len(scores), 30)

    # —— LOF 测试 ——

    def test_lof_algorithm_type(self):
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        algo = LOFAlgorithm()
        self.assertEqual(algo.algorithm_type, 'ml')

    def test_lof_train_predict(self):
        """LOF 训练和预测基本功能"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        algo = LOFAlgorithm()
        default_params = algo.get_default_params()
        self.assertIn('name', default_params)
        model = algo.train(self.X[:50], {'n_neighbors': 10, 'contamination': 'auto'})
        preds, scores = algo.predict(model, self.X[:50])
        self.assertEqual(len(preds), 50)
        self.assertTrue(np.all((preds == 0) | (preds == 1)))

    def test_lof_exceeds_max_samples(self):
        """LOF 超上限时抛出 ValueError"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        algo = LOFAlgorithm()
        big_data = np.random.rand(60000, 5)
        with self.assertRaises(ValueError):
            algo.train(big_data, {'n_neighbors': 10, 'contamination': 'auto'})

    def test_lof_metric_options(self):
        """LOF 多种距离度量支持"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        for metric in ['euclidean', 'manhattan', 'chebyshev', 'minkowski']:
            algo = LOFAlgorithm()
            model = algo.train(self.X[:30], {'n_neighbors': 10, 'metric': metric})
            preds, scores = algo.predict(model, self.X[:30])
            self.assertEqual(len(preds), 30, f"metric={metric} 失败")

    def test_lof_save_load_consistency(self):
        """LOF 保存/加载后预测结果一致"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        algo = LOFAlgorithm()
        model = algo.train(self.X[:50], {'n_neighbors': 10, 'contamination': 'auto'})
        preds1, scores1 = algo.predict(model, self.X[:50])
        algo.save_model(model, self.tmp_dir)
        loaded = algo.load_model(self.tmp_dir)
        preds2, scores2 = algo.predict(loaded, self.X[:50])
        np.testing.assert_array_equal(preds1, preds2)
        np.testing.assert_array_almost_equal(scores1, scores2)

    # —— EIF 测试 ——

    def test_eif_algorithm_type(self):
        if not _EIF_OK:
            self.skipTest("eif 未安装")
        algo = ExtendedIFAlgorithm()
        self.assertEqual(algo.algorithm_type, 'ml')

    def test_eif_train_predict(self):
        """EIF 训练和预测基本功能"""
        if not _EIF_OK:
            self.skipTest("eif 未安装")
        algo = ExtendedIFAlgorithm()
        default_params = algo.get_default_params()
        self.assertIn('name', default_params)
        model = algo.train(self.X, {'n_trees': 50, 'contamination': 'auto'})
        preds, scores = algo.predict(model, self.X)
        self.assertEqual(len(preds), len(self.X))
        self.assertTrue(np.all((preds == 0) | (preds == 1)))

    def test_eif_contamination_auto(self):
        """EIF contamination='auto' 转换为 0.1"""
        if not _EIF_OK:
            self.skipTest("eif 未安装")
        algo = ExtendedIFAlgorithm()
        model = algo.train(self.X, {'contamination': 'auto', 'n_trees': 20})
        self.assertIn('norm_threshold', model)

    def test_eif_sample_size_int_and_float(self):
        """EIF sample_size 支持整数和浮点数"""
        if not _EIF_OK:
            self.skipTest("eif 未安装")
        algo = ExtendedIFAlgorithm()
        for ss in [64, 0.5]:
            model = algo.train(self.X, {'sample_size': ss, 'n_trees': 20})
            self.assertIn('model', model)

    def test_eif_score_normalization_params_saved(self):
        """EIF 训练时保存 min_p/max_p/norm_threshold"""
        if not _EIF_OK:
            self.skipTest("eif 未安装")
        algo = ExtendedIFAlgorithm()
        model = algo.train(self.X, {'n_trees': 20})
        for key in ['min_p', 'max_p', 'norm_threshold']:
            self.assertIn(key, model)

    def test_eif_score_in_01_range(self):
        """EIF 归一化分数在 [0, 1] 范围"""
        if not _EIF_OK:
            self.skipTest("eif 未安装")
        algo = ExtendedIFAlgorithm()
        model = algo.train(self.X, {'n_trees': 50})
        preds, scores = algo.predict(model, self.X)
        self.assertGreaterEqual(scores.min(), -0.01)
        self.assertLessEqual(scores.max(), 1.01)

    def test_eif_extension_level_0(self):
        """EIF extension_level=0 退化为标准 IF"""
        if not _EIF_OK:
            self.skipTest("eif 未安装")
        algo = ExtendedIFAlgorithm()
        model = algo.train(self.X, {'extension_level': 0, 'n_trees': 20})
        preds, scores = algo.predict(model, self.X)
        self.assertEqual(len(preds), len(self.X))

    def test_eif_import_error_when_not_installed(self):
        """eif 未安装时 ExtendedIF 应报 ImportError"""
        if _EIF_OK:
            self.skipTest("eif 已安装，跳过此测试")
        from core.algorithms.extended_if import ExtendedIFAlgorithm
        algo = ExtendedIFAlgorithm()
        with self.assertRaises(ImportError):
            algo.train(self.X, {})

    # —— DeepLog 测试 ——

    def test_deeplog_algorithm_type(self):
        if not _TORCH_OK:
            self.skipTest("PyTorch 未安装")
        algo = DeepLogAlgorithm()
        self.assertEqual(algo.algorithm_type, 'dl')

    def test_deeplog_train_predict_basic(self):
        """DeepLog 基本训练和预测"""
        if not _TORCH_OK:
            self.skipTest("PyTorch 未安装")
        algo = DeepLogAlgorithm()
        default_params = algo.get_default_params()
        self.assertIn('name', default_params)
        model = algo.train(self.template_sequence, {
            'window_size': 5, 'hidden_size': 16, 'epochs': 3,
            'batch_size': '32',
        })
        self.assertIn('embedding', model)
        self.assertIn('lstm', model)
        self.assertIn('fc', model)
        self.assertIn('id_to_idx', model)
        preds, scores = algo.predict(model, self.template_sequence)
        self.assertEqual(len(preds), len(self.template_sequence))

    def test_deeplog_window_size_lt_1_raises(self):
        """DeepLog window_size < 1 抛出 ValueError"""
        if not _TORCH_OK:
            self.skipTest("PyTorch 未安装")
        algo = DeepLogAlgorithm()
        with self.assertRaises(ValueError):
            algo.train(self.template_sequence, {'window_size': 0, 'epochs': 1})

    def test_deeplog_data_too_small_raises(self):
        """DeepLog 数据量 < window_size 抛出 ValueError"""
        if not _TORCH_OK:
            self.skipTest("PyTorch 未安装")
        algo = DeepLogAlgorithm()
        with self.assertRaises(ValueError):
            algo.train(np.array([1, 2, 3]), {'window_size': 10, 'epochs': 1})

    def test_deeplog_vocab_has_unk(self):
        """DeepLog 词汇表预留 [UNK]=0"""
        if not _TORCH_OK:
            self.skipTest("PyTorch 未安装")
        algo = DeepLogAlgorithm()
        model = algo.train(self.template_sequence, {
            'window_size': 5, 'hidden_size': 16, 'epochs': 3, 'batch_size': '32',
        })
        self.assertIn('UNK', model['id_to_idx'])
        self.assertEqual(model['id_to_idx']['UNK'], 0)

    def test_deeplog_first_n_predictions_zero(self):
        """DeepLog 预测时前 window_size 个位置输出 0"""
        if not _TORCH_OK:
            self.skipTest("PyTorch 未安装")
        algo = DeepLogAlgorithm()
        model = algo.train(self.template_sequence, {
            'window_size': 5, 'hidden_size': 16, 'epochs': 3, 'batch_size': '32',
        })
        preds, scores = algo.predict(model, self.template_sequence)
        self.assertEqual(preds[0], 0)
        self.assertEqual(scores[0], 0.0)

    def test_deeplog_optimizers(self):
        """DeepLog 支持 adam/sgd/adamw 优化器"""
        if not _TORCH_OK:
            self.skipTest("PyTorch 未安装")
        for opt in ['adam', 'sgd', 'adamw']:
            algo = DeepLogAlgorithm()
            model = algo.train(self.template_sequence, {
                'window_size': 5, 'hidden_size': 16, 'epochs': 2,
                'optimizer': opt, 'batch_size': '32',
            })
            self.assertIsNotNone(model)

    def test_deeplog_save_load_consistency(self):
        """DeepLog 保存/加载后预测一致"""
        if not _TORCH_OK:
            self.skipTest("PyTorch 未安装")
        algo = DeepLogAlgorithm()
        model = algo.train(self.template_sequence, {
            'window_size': 5, 'hidden_size': 16, 'epochs': 3, 'batch_size': '32',
        })
        preds1, scores1 = algo.predict(model, self.template_sequence)
        algo.save_model(model, self.tmp_dir)
        loaded = algo.load_model(self.tmp_dir)
        preds2, scores2 = algo.predict(loaded, self.template_sequence)
        np.testing.assert_array_equal(preds1, preds2)
        np.testing.assert_array_almost_equal(scores1, scores2)

    # —— ECOD 测试 ——

    def test_ecod_algorithm_type(self):
        if not _PYOD_OK:
            self.skipTest("pyod 未安装")
        algo = ECODAlgorithm()
        self.assertEqual(algo.algorithm_type, 'ml')

    def test_ecod_train_predict(self):
        """ECOD 训练和预测基本功能"""
        if not _PYOD_OK:
            self.skipTest("pyod 未安装")
        algo = ECODAlgorithm()
        default_params = algo.get_default_params()
        self.assertIn('name', default_params)
        model = algo.train(self.X, {'contamination': 'auto'})
        preds, scores = algo.predict(model, self.X)
        self.assertEqual(len(preds), len(self.X))
        self.assertTrue(np.all((preds == 0) | (preds == 1)))

    def test_ecod_contamination_auto_and_float(self):
        """ECOD contamination='auto' 和 float 均训练成功"""
        if not _PYOD_OK:
            self.skipTest("pyod 未安装")
        algo = ECODAlgorithm()
        for c in ['auto', 0.1]:
            model = algo.train(self.X, {'contamination': c})
            self.assertIn('model', model)

    def test_ecod_score_in_01_range(self):
        """ECOD 分数在 [0, 1] 范围"""
        if not _PYOD_OK:
            self.skipTest("pyod 未安装")
        algo = ECODAlgorithm()
        model = algo.train(self.X, {'contamination': 'auto'})
        preds, scores = algo.predict(model, self.X)
        self.assertGreaterEqual(scores.min(), -0.01)
        self.assertLessEqual(scores.max(), 1.01)

    def test_ecod_save_load_consistency(self):
        """ECOD 保存/加载后预测结果一致"""
        if not _PYOD_OK:
            self.skipTest("pyod 未安装")
        algo = ECODAlgorithm()
        model = algo.train(self.X, {'contamination': 'auto'})
        preds1, scores1 = algo.predict(model, self.X)
        algo.save_model(model, self.tmp_dir)
        loaded = algo.load_model(self.tmp_dir)
        preds2, scores2 = algo.predict(loaded, self.X)
        np.testing.assert_array_equal(preds1, preds2)
        np.testing.assert_array_almost_equal(scores1, scores2)

    # —— COPOD 测试 ——

    def test_copod_algorithm_type(self):
        if not _PYOD_OK:
            self.skipTest("pyod 未安装")
        algo = COPODAlgorithm()
        self.assertEqual(algo.algorithm_type, 'ml')

    def test_copod_train_predict(self):
        """COPOD 训练和预测基本功能"""
        if not _PYOD_OK:
            self.skipTest("pyod 未安装")
        algo = COPODAlgorithm()
        default_params = algo.get_default_params()
        self.assertIn('name', default_params)
        model = algo.train(self.X, {'contamination': 'auto'})
        preds, scores = algo.predict(model, self.X)
        self.assertEqual(len(preds), len(self.X))
        self.assertTrue(np.all((preds == 0) | (preds == 1)))

    def test_copod_contamination_auto_and_float(self):
        """COPOD contamination='auto' 和 float 均训练成功"""
        if not _PYOD_OK:
            self.skipTest("pyod 未安装")
        algo = COPODAlgorithm()
        for c in ['auto', 0.1]:
            model = algo.train(self.X, {'contamination': c})
            self.assertIn('model', model)

    def test_copod_score_in_01_range(self):
        """COPOD 分数在 [0, 1] 范围"""
        if not _PYOD_OK:
            self.skipTest("pyod 未安装")
        algo = COPODAlgorithm()
        model = algo.train(self.X, {'contamination': 'auto'})
        preds, scores = algo.predict(model, self.X)
        self.assertGreaterEqual(scores.min(), -0.01)
        self.assertLessEqual(scores.max(), 1.01)

    def test_copod_save_load_consistency(self):
        """COPOD 保存/加载后预测结果一致"""
        if not _PYOD_OK:
            self.skipTest("pyod 未安装")
        algo = COPODAlgorithm()
        model = algo.train(self.X, {'contamination': 'auto'})
        preds1, scores1 = algo.predict(model, self.X)
        algo.save_model(model, self.tmp_dir)
        loaded = algo.load_model(self.tmp_dir)
        preds2, scores2 = algo.predict(loaded, self.X)
        np.testing.assert_array_equal(preds1, preds2)
        np.testing.assert_array_almost_equal(scores1, scores2)

    # —— KMeans 测试 ——

    def test_kmeans_algorithm_type(self):
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        algo = KMeansAlgorithm()
        self.assertEqual(algo.algorithm_type, 'ml')

    def test_kmeans_train_predict(self):
        """KMeans 训练和预测基本功能"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        algo = KMeansAlgorithm()
        default_params = algo.get_default_params()
        self.assertIn('name', default_params)
        model = algo.train(self.X, {'n_clusters': 4, 'contamination': 'auto'})
        preds, scores = algo.predict(model, self.X)
        self.assertEqual(len(preds), len(self.X))
        self.assertTrue(np.all((preds == 0) | (preds == 1)))

    def test_kmeans_contamination_auto_and_float(self):
        """KMeans contamination='auto' 和 float 均训练成功"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        algo = KMeansAlgorithm()
        for c in ['auto', 0.1]:
            model = algo.train(self.X, {'contamination': c, 'n_clusters': 4})
            self.assertIn('model', model)

    def test_kmeans_score_in_01_range(self):
        """KMeans 分数在 [0, 1] 范围"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        algo = KMeansAlgorithm()
        model = algo.train(self.X, {'n_clusters': 4, 'contamination': 'auto'})
        preds, scores = algo.predict(model, self.X)
        self.assertGreaterEqual(scores.min(), -0.01)
        self.assertLessEqual(scores.max(), 1.01)

    def test_kmeans_save_load_consistency(self):
        """KMeans 保存/加载后预测结果一致"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        algo = KMeansAlgorithm()
        model = algo.train(self.X, {'n_clusters': 4, 'contamination': 'auto'})
        preds1, scores1 = algo.predict(model, self.X)
        algo.save_model(model, self.tmp_dir)
        loaded = algo.load_model(self.tmp_dir)
        preds2, scores2 = algo.predict(loaded, self.X)
        np.testing.assert_array_equal(preds1, preds2)
        np.testing.assert_array_almost_equal(scores1, scores2)

    def test_kmeans_anomaly_threshold_works(self):
        """KMeans 阈值在工作且检出率接近 contamination"""
        if not _SKLEARN_OK:
            self.skipTest("scikit-learn 未安装")
        algo = KMeansAlgorithm()
        model = algo.train(self.X, {'n_clusters': 4, 'contamination': 0.2})
        preds, scores = algo.predict(model, self.X)
        anomaly_rate = preds.mean()
        self.assertGreater(anomaly_rate, 0.05)
        self.assertLess(anomaly_rate, 0.4)

    # —— 默认参数检查（不依赖 ML 库） ——

    def test_all_algorithm_params_structure(self):
        """所有算法默认参数结构检查"""
        if _SKLEARN_OK:
            classes = [IsolationForestAlgorithm, LOFAlgorithm, KMeansAlgorithm]
            if _PYOD_OK:
                classes.extend([ECODAlgorithm, COPODAlgorithm])
            for cls in classes:
                algo = cls()
                params = algo.get_default_params()
                self.assertIn('name', params)
                self.assertIn('algorithm_type', params)
                self.assertIn('params', params)
                for p in params['params']:
                    self.assertIn('name', p)
                    self.assertIn('type', p)
                    self.assertIn('default', p)
        else:
            self.skipTest("scikit-learn 未安装")


if __name__ == '__main__':
    print("=" * 60)
    print("异常检测算法测试")
    print("=" * 60)
    unittest.main(verbosity=2)
