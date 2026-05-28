"""ECOD (Empirical Cumulative Distribution-based Outlier Detection) 封装。"""
import os
import pickle
import logging

import numpy as np
from pyod.models.ecod import ECOD

from .base import BaseAlgorithm

logger = logging.getLogger(__name__)


class ECODAlgorithm(BaseAlgorithm):
    algorithm_type = 'ml'

    def train(self, data, params: dict, progress_callback=None, labels=None):
        contamination = params.get('contamination', 'auto')
        if contamination == 'auto':
            contamination = 0.1

        model = ECOD(contamination=contamination)
        model.fit(data)

        raw_train_scores = model.decision_function(data)
        return {
            'model': model,
            'params': params,
            'train_score_min': raw_train_scores.min(),
            'train_score_max': raw_train_scores.max(),
        }

    def predict(self, model_dict: dict, data, params: dict = None):
        model = model_dict['model']

        raw_scores = model.decision_function(data)
        raw_pred = model.predict(data)

        predictions = np.where(raw_pred == 1, 1, 0)

        min_s = model_dict.get('train_score_min', raw_scores.min())
        max_s = model_dict.get('train_score_max', raw_scores.max())
        if max_s - min_s > 1e-10:
            scores = (raw_scores - min_s) / (max_s - min_s)
            scores = np.clip(scores, 0.0, 1.0)
        else:
            scores = np.zeros(len(raw_scores))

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
            "name": "ECOD",
            "algorithm_type": "ml",
            "params": [
                {
                    "name": "contamination",
                    "label": "异常比例 (contamination)",
                    "type": "float_or_auto",
                    "default": "auto",
                    "min": 0.0,
                    "max": 0.5,
                    "description": "预期异常数据比例。'auto'使用0.1作为默认值。ECOD基于经验累积分布函数，无需调参，只此一个参数。",
                },
            ],
        }
