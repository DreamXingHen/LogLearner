"""Extended Isolation Forest 封装。"""

import os
import pickle
import logging

import numpy as np

from .base import BaseAlgorithm

logger = logging.getLogger(__name__)


class ExtendedIFAlgorithm(BaseAlgorithm):
    algorithm_type = 'ml'

    def train(self, data, params: dict, progress_callback=None, labels=None):
        try:
            import eif as eif_module
        except ImportError:
            raise ImportError("需要安装 Extended Isolation Forest 库: pip install eif")

        from sklearn.preprocessing import StandardScaler

        n_trees = params.get('n_trees', 100)
        extension_level = params.get('extension_level', 5)
        sample_size = self.resolve_sample_size(
            params.get('sample_size', 256), len(data)
        )

        # 确保 extension_level 不超过特征维度
        n_features = data.shape[1]
        if extension_level > n_features - 1:
            extension_level = max(1, n_features - 1)

        contamination = params.get('contamination', 'auto')
        if contamination == 'auto':
            contamination = 0.1

        scaler = StandardScaler()
        data = scaler.fit_transform(data)

        model = eif_module.iForest(
            X=data.astype(np.float64),
            ntrees=n_trees,
            sample_size=sample_size,
            ExtensionLevel=extension_level,
        )

        paths = model.compute_paths(X_in=data.astype(np.float64))
        # 保存训练时的归一化参数，预测时复用，避免测试数据局部 min/max 导致分数分布失真
        min_p = paths.min()
        max_p = paths.max()
        # 取 contamination 百分位作为原始阈值
        threshold = np.percentile(paths, contamination * 100)
        # 将阈值也归一化到 [0,1]，使预测时 score 和 threshold 在同一量纲
        if max_p - min_p > 1e-10:
            norm_threshold = 1.0 - (threshold - min_p) / (max_p - min_p)
        else:
            norm_threshold = 0.5

        return {
            'model': model,
            'threshold': threshold,
            'norm_threshold': norm_threshold,
            'min_p': min_p,
            'max_p': max_p,
            'params': params,
            'scaler': scaler,
        }

    def predict(self, model_dict: dict, data, params: dict = None):
        model = model_dict['model']
        min_p = model_dict.get('min_p')
        max_p = model_dict.get('max_p')
        norm_threshold = model_dict.get('norm_threshold', 0.5)
        scaler = model_dict.get('scaler')
        if scaler is not None:
            data = scaler.transform(data)

        paths = model.compute_paths(X_in=data.astype(np.float64))

        # 用训练时保存的 min/max 归一化，保证分数在训练/测试间一致
        if min_p is not None and max_p is not None and max_p - min_p > 1e-10:
            scores = 1.0 - (paths - min_p) / (max_p - min_p)
            # 裁剪到 [0, 1]，测试数据可能超出训练范围
            scores = np.clip(scores, 0.0, 1.0)
        else:
            # 兼容旧模型（无 min_p/max_p），回退到测试数据局部归一化
            p_min, p_max = paths.min(), paths.max()
            if p_max - p_min > 1e-10:
                scores = 1.0 - (paths - p_min) / (p_max - p_min)
            else:
                scores = np.zeros(len(paths))

        # 用归一化阈值判断，与 score 在同一量纲
        predictions = np.where(scores >= norm_threshold, 1, 0)
        return predictions, scores

    def save_model(self, model_dict: dict, dir_path: str):
        os.makedirs(dir_path, exist_ok=True)
        with open(os.path.join(dir_path, 'model.pkl'), 'wb') as f:
            pickle.dump(model_dict, f)

    def load_model(self, dir_path: str) -> dict:
        with open(os.path.join(dir_path, 'model.pkl'), 'rb') as f:
            return pickle.load(f)

    def get_default_params(self) -> dict:
        return {
            "name": "Extended IF",
            "algorithm_type": "ml",
            "params": [
                {
                    "name": "n_trees",
                    "label": "树数量 (n_trees)",
                    "type": "int",
                    "default": 100,
                    "min": 10,
                    "max": 1000,
                    "description": "EIF森林中树的数量。推荐100~200，越多结果越稳定但训练越慢。原论文验证100棵已足够。",
                },
                {
                    "name": "extension_level",
                    "label": "拓展层数 (extension_level)",
                    "type": "int",
                    "default": 5,
                    "min": 0,
                    "max": 100,
                    "description": "EIF区别于标准IF的核心参数。每次分裂时随机超平面的维度数。0=退化为标准IF(仅轴对齐分裂，对非轴对齐分布有严重偏差，不推荐)。推荐设为'特征维度-1'(全维度拓展，彻底消除轴对齐偏差)，最低不低于5。日志频次特征是多维非轴对齐分布，低值会导致大量误报。",
                },
                {
                    "name": "sample_size",
                    "label": "采样数量 (sample_size)",
                    "type": "int_or_float",
                    "default": 256,
                    "default_mode": "int",
                    "min_int": 64,
                    "max_int": 1000000,
                    "min_float": 0.01,
                    "max_float": 1.0,
                    "description": "每棵树训练的样本数量。支持两种模式：\n  · 样本数（整数）：绝对采样数量，适合数据集大小固定的情况。\n  · 比例（小数∈(0,1]）：按总样本百分比采样。0.5=50%，1.0=使用全部样本。\n全量采样会淹没异常点，严重降低检测能力。推荐256或使用0.1~0.3的比例。",
                },
                {
                    "name": "contamination",
                    "label": "异常比例 (contamination)",
                    "type": "float_or_auto",
                    "default": "auto",
                    "min": 0.0,
                    "max": 0.5,
                    "description": "预期异常数据比例。'auto'使用0.1作为默认值。已知大致异常率时可手动设置，如0.01表示预计1%异常。检测阶段会被自动最佳阈值覆盖，这里主要影响训练时的阈值百分位。",
                },
                {
                    "name": "random_state",
                    "label": "随机种子 (random_state)",
                    "type": "int",
                    "default": 42,
                    "min": 0,
                    "max": 999999,
                    "description": "随机种子，固定值保证多次运行结果可复现。调试和对比实验时建议保持不变。",
                },
            ],
        }
