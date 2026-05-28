"""XGBoost 日志异常检测（监督学习）。"""

import os
import pickle
import logging

import numpy as np

from .base import BaseAlgorithm

logger = logging.getLogger(__name__)


class XGBoostAlgorithm(BaseAlgorithm):
    algorithm_type = 'ml'

    def train(self, data, params: dict, progress_callback=None, labels=None):
        import xgboost as xgb

        if labels is None:
            raise ValueError(
                "XGBoost 是有监督学习算法，训练需要标签数据。\n"
                "请使用包含 Label 列的数据，或在分组模式（HDFS/固定窗口）下训练。"
            )

        n_estimators = int(params.get('n_estimators', 200))
        max_depth = int(params.get('max_depth', 5))
        learning_rate = float(params.get('learning_rate', 0.1))
        subsample = float(params.get('subsample', 0.8))
        colsample_bytree = float(params.get('colsample_bytree', 0.8))
        reg_alpha = float(params.get('reg_alpha', 0.0))
        reg_lambda = float(params.get('reg_lambda', 1.0))

        labels = np.asarray(labels, dtype=int)
        n_anomaly = int(labels.sum())
        n_normal = len(labels) - n_anomaly
        scale_pos_weight = n_normal / max(n_anomaly, 1)
        logger.info(f"XGBoost 训练 | 样本={len(labels)}, 异常={n_anomaly}, "
                    f"正常={n_normal}, scale_pos_weight={scale_pos_weight:.1f}")

        model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            scale_pos_weight=scale_pos_weight,
            eval_metric='logloss',
            verbosity=0,
            random_state=42,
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
        model.save_model(os.path.join(dir_path, 'xgboost_model.json'))
        meta = {k: v for k, v in model_dict.items() if k != 'model'}
        with open(os.path.join(dir_path, 'model_meta.pkl'), 'wb') as f:
            pickle.dump(meta, f)

    def load_model(self, dir_path: str) -> dict:
        import xgboost as xgb

        model = xgb.XGBClassifier()
        model.load_model(os.path.join(dir_path, 'xgboost_model.json'))
        with open(os.path.join(dir_path, 'model_meta.pkl'), 'rb') as f:
            meta = pickle.load(f)
        model_dict = dict(meta)
        model_dict['model'] = model
        return model_dict

    def get_default_params(self) -> dict:
        return {
            "name": "XGBoost",
            "algorithm_type": "ml",
            "params": [
                {"name": "n_estimators", "label": "树的数量 (n_estimators)", "type": "int",
                 "default": 200, "min": 50, "max": 1000,
                 "description": "梯度提升树的数量。推荐200~500。"},
                {"name": "max_depth", "label": "树的最大深度 (max_depth)", "type": "int",
                 "default": 5, "min": 2, "max": 12,
                 "description": "每棵决策树的最大深度。推荐4~8，越大越复杂。"},
                {"name": "learning_rate", "label": "学习率 (learning_rate)", "type": "float",
                 "default": 0.1, "min": 0.01, "max": 0.5,
                 "description": "每棵树的贡献权重。推荐0.05~0.3。"},
                {"name": "subsample", "label": "样本采样率 (subsample)", "type": "float",
                 "default": 0.8, "min": 0.5, "max": 1.0,
                 "description": "每棵树随机采样的训练样本比例。推荐0.8，防止过拟合。"},
                {"name": "colsample_bytree", "label": "特征采样率 (colsample_bytree)", "type": "float",
                 "default": 0.8, "min": 0.5, "max": 1.0,
                 "description": "每棵树随机采样的特征比例。推荐0.8。"},
                {"name": "reg_alpha", "label": "L1正则化 (reg_alpha)", "type": "float",
                 "default": 0.0, "min": 0.0, "max": 10.0,
                 "description": "L1正则化强度。0表示不进行L1正则化。"},
                {"name": "reg_lambda", "label": "L2正则化 (reg_lambda)", "type": "float",
                 "default": 1.0, "min": 0.0, "max": 10.0,
                 "description": "L2正则化强度。推荐1.0，越大模型越保守。"},
            ],
        }
