"""CatBoost 日志异常检测（监督学习）。"""

import os
import pickle
import logging

import numpy as np

from .base import BaseAlgorithm

logger = logging.getLogger(__name__)


class CatBoostAlgorithm(BaseAlgorithm):
    algorithm_type = 'ml'

    def train(self, data, params: dict, progress_callback=None, labels=None):
        from catboost import CatBoostClassifier

        if labels is None:
            raise ValueError(
                "CatBoost 是有监督学习算法，训练需要标签数据。\n"
                "请使用包含 Label 列的数据，或在分组模式（HDFS/固定窗口）下训练。"
            )

        iterations = int(params.get('iterations', 200))
        depth = int(params.get('depth', 6))
        learning_rate = float(params.get('learning_rate', 0.1))
        l2_leaf_reg = float(params.get('l2_leaf_reg', 3.0))

        labels = np.asarray(labels, dtype=int)
        n_anomaly = int(labels.sum())
        n_normal = len(labels) - n_anomaly
        logger.info(f"CatBoost 训练 | 样本={len(labels)}, 异常={n_anomaly}, "
                    f"正常={n_normal}")

        model = CatBoostClassifier(
            iterations=iterations,
            depth=depth,
            learning_rate=learning_rate,
            l2_leaf_reg=l2_leaf_reg,
            auto_class_weights='Balanced',
            eval_metric='Logloss',
            verbose=False,
            random_seed=42,
        )

        model.fit(data, labels)

        return {
            'model': model,
            'params': params,
        }

    def predict(self, model_dict: dict, data, params: dict = None):
        model = model_dict['model']
        scores = model.predict_proba(data)[:, 1]
        predictions = (scores > 0.5).astype(int)
        return predictions, scores

    def save_model(self, model_dict: dict, dir_path: str):
        os.makedirs(dir_path, exist_ok=True)
        model = model_dict['model']
        model.save_model(os.path.join(dir_path, 'catboost_model.cbm'))
        meta = {k: v for k, v in model_dict.items() if k != 'model'}
        with open(os.path.join(dir_path, 'model_meta.pkl'), 'wb') as f:
            pickle.dump(meta, f)

    def load_model(self, dir_path: str) -> dict:
        from catboost import CatBoostClassifier

        model = CatBoostClassifier()
        model.load_model(os.path.join(dir_path, 'catboost_model.cbm'))
        with open(os.path.join(dir_path, 'model_meta.pkl'), 'rb') as f:
            meta = pickle.load(f)
        model_dict = dict(meta)
        model_dict['model'] = model
        return model_dict

    def get_default_params(self) -> dict:
        return {
            "name": "CatBoost",
            "algorithm_type": "ml",
            "params": [
                {"name": "iterations", "label": "迭代次数 (iterations)", "type": "int",
                 "default": 200, "min": 50, "max": 1000,
                 "description": "梯度提升树数量。推荐200~500。"},
                {"name": "depth", "label": "树深度 (depth)", "type": "int",
                 "default": 6, "min": 2, "max": 12,
                 "description": "每棵对称树的深度。推荐4~8。"},
                {"name": "learning_rate", "label": "学习率 (learning_rate)", "type": "float",
                 "default": 0.1, "min": 0.01, "max": 0.5,
                 "description": "步长收缩因子。推荐0.05~0.3。"},
                {"name": "l2_leaf_reg", "label": "L2正则化 (l2_leaf_reg)", "type": "float",
                 "default": 3.0, "min": 0.0, "max": 20.0,
                 "description": "叶节点权重的L2正则化系数。推荐1~10。"},
            ],
        }
