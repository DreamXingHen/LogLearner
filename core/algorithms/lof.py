"""LOF (Local Outlier Factor) 局部异常因子封装。"""

import os
import pickle
import logging

import numpy as np
from sklearn.neighbors import LocalOutlierFactor

from .base import BaseAlgorithm

logger = logging.getLogger(__name__)


class LOFAlgorithm(BaseAlgorithm):
    algorithm_type = 'ml'

    def train(self, data, params: dict, progress_callback=None, labels=None):
        from sklearn.preprocessing import StandardScaler

        n_neighbors = params.get('n_neighbors', 20)
        contamination = params.get('contamination', 'auto')
        metric = params.get('metric', 'euclidean')

        # 抽样：LOF 复杂度 O(n²)，超出 max_samples 时随机抽样控制规模
        max_samples = self.resolve_sample_size(
            params.get('max_samples', 50000), len(data)
        )
        n_samples = len(data)
        if n_samples > max_samples:
            rng = np.random.RandomState(42)
            indices = rng.choice(n_samples, size=max_samples, replace=False)
            data = data[indices]
            logger.info(f"LOF 随机抽样训练 | {n_samples} → {max_samples} 样本")

        scaler = StandardScaler()
        data = scaler.fit_transform(data)

        # 强制 ball_tree：高维下 brute 会计算全距离矩阵（74K 样本 ≈ 42GB），
        # ball_tree 只用 O(n*k) 内存，慢但不会 OOM
        model = LocalOutlierFactor(
            n_neighbors=n_neighbors,
            algorithm='ball_tree',
            contamination=contamination if contamination != 'auto' else 'auto',
            novelty=True,
            metric=metric,
        )
        model.fit(data)

        raw_train_scores = model.decision_function(data)
        return {
            'model': model,
            'params': params,
            'scaler': scaler,
            'train_score_min': raw_train_scores.min(),
            'train_score_max': raw_train_scores.max(),
        }

    def predict(self, model_dict: dict, data, params: dict = None):
        model = model_dict['model']
        scaler = model_dict.get('scaler')
        if scaler is not None:
            data = scaler.transform(data)

        raw_scores = model.decision_function(data)
        min_s = model_dict.get('train_score_min', raw_scores.min())
        max_s = model_dict.get('train_score_max', raw_scores.max())
        if max_s - min_s > 1e-10:
            scores = 1.0 - (raw_scores - min_s) / (max_s - min_s)
            scores = np.clip(scores, 0.0, 1.0)
        else:
            scores = np.zeros(len(raw_scores))

        raw_pred = model.predict(data)
        predictions = np.where(raw_pred == -1, 1, 0)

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
            "name": "LOF (局部异常因子)",
            "algorithm_type": "ml",
            "params": [
                {
                    "name": "n_neighbors",
                    "label": "邻居数 (n_neighbors)",
                    "type": "int",
                    "default": 20,
                    "min": 2,
                    "max": 200,
                    "description": "计算局部密度时参考的邻居数量。推荐10~30，值越大检测范围越全局（偏向找全局离群点），值越小越局部（偏向找局部离群点）。注意：必须小于样本数。",
                },
                {
                    "name": "max_samples",
                    "label": "训练样本上限 (max_samples)",
                    "type": "int_or_float",
                    "default": 50000,
                    "default_mode": "int",
                    "min_int": 1000,
                    "max_int": 200000,
                    "min_float": 0.01,
                    "max_float": 1.0,
                    "description": "LOF 训练复杂度 O(n²)。超出上限时随机抽样。\n  · 样本数（整数）：绝对上限，默认50000。\n  · 比例（小数∈(0,1]）：按总样本百分比。0.5=50%，1.0=使用全部样本（不抽样，可能极慢）。\n建议默认50000；全量训练需确保内存充足且接受长时间等待。",
                },
                {
                    "name": "contamination",
                    "label": "异常比例 (contamination)",
                    "type": "float_or_auto",
                    "default": "auto",
                    "min": 0.0,
                    "max": 0.5,
                    "description": "预期异常数据比例。'auto'由算法自动推断（推荐）。已知大致异常率时可手动设置，如0.01表示预计1%异常。",
                },
                {
                    "name": "metric",
                    "label": "距离度量 (metric)",
                    "type": "select",
                    "default": "euclidean",
                    "options": ["euclidean", "manhattan", "chebyshev", "minkowski"],
                    "description": "计算邻居间距离的度量方式。推荐euclidean(欧氏距离)，适用于大多数日志特征场景。manhattan适合高维稀疏特征。",
                },
            ],
        }
