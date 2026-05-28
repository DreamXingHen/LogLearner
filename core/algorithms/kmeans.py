"""KMeans 异常检测封装。基于样本到最近簇心的距离判定异常。"""
import os
import pickle
import logging

import numpy as np
from sklearn.cluster import KMeans

from .base import BaseAlgorithm

logger = logging.getLogger(__name__)


class KMeansAlgorithm(BaseAlgorithm):
    algorithm_type = 'ml'

    def train(self, data, params: dict, progress_callback=None, labels=None):
        from sklearn.preprocessing import StandardScaler

        n_clusters = params.get('n_clusters', 8)
        contamination = params.get('contamination', 'auto')
        random_state = params.get('random_state', 42)

        if contamination == 'auto':
            contamination = 0.1

        scaler = StandardScaler()
        data = scaler.fit_transform(data)

        model = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init='auto',
        )
        model.fit(data)

        distances = model.transform(data).min(axis=1)
        threshold = np.percentile(distances, (1 - contamination) * 100)

        return {
            'model': model,
            'threshold': threshold,
            'params': params,
            'scaler': scaler,
            'train_score_min': distances.min(),
            'train_score_max': distances.max(),
        }

    def predict(self, model_dict: dict, data, params: dict = None):
        model = model_dict['model']
        threshold = model_dict.get('threshold')
        scaler = model_dict.get('scaler')
        if scaler is not None:
            data = scaler.transform(data)

        distances = model.transform(data).min(axis=1)

        if threshold is not None:
            predictions = np.where(distances > threshold, 1, 0)
        else:
            predictions = np.zeros(len(distances))

        min_s = model_dict.get('train_score_min', distances.min())
        max_s = model_dict.get('train_score_max', distances.max())
        if max_s - min_s > 1e-10:
            scores = (distances - min_s) / (max_s - min_s)
            scores = np.clip(scores, 0.0, 1.0)
        else:
            scores = np.zeros(len(distances))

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
            "name": "KMeans",
            "algorithm_type": "ml",
            "params": [
                {
                    "name": "n_clusters",
                    "label": "簇数 (n_clusters)",
                    "type": "int",
                    "default": 8,
                    "min": 2,
                    "max": 200,
                    "description": "KMeans 聚类数。簇越多越细粒度，过少则正常模式过于宽泛导致漏检。一般设8~32。",
                },
                {
                    "name": "contamination",
                    "label": "异常比例 (contamination)",
                    "type": "float_or_auto",
                    "default": "auto",
                    "min": 0.0,
                    "max": 0.5,
                    "description": "预期异常数据比例。'auto'使用0.1作为默认值。用于确定距离阈值百分位。",
                },
                {
                    "name": "random_state",
                    "label": "随机种子 (random_state)",
                    "type": "int",
                    "default": 42,
                    "min": 0,
                    "max": 999999,
                    "description": "随机种子，固定值保证多次运行结果可复现。",
                },
            ],
        }
