"""Isolation Forest 孤立森林算法封装。

评分机制：加权路径（Paper #6 Mensi-Bicego 2021）。
原理：标准 IF 每个分裂计 +1，无论分裂质量（50/50 和 1/99 都计 1）。
加权路径中每个分裂贡献 N_child/N_parent——异常样本遵循更多不平衡分裂
（走向极小子分支），累积权重远小于正常样本的平衡路径。
"""

import os
import pickle
import logging

import numpy as np
from sklearn.ensemble import IsolationForest

from .base import BaseAlgorithm

logger = logging.getLogger(__name__)


def _compute_weighted_paths(model, data):
    """计算每个样本在所有树上的平均加权路径。

    每个分裂贡献 N_child / N_parent（样本进入的分支占比）。
    异常样本：路径短且走入极小子分支 → 累积权重极小。
    正常样本：路径长且分裂均衡 → 累积权重较大。

    Returns
    -------
    np.ndarray, shape (n_samples,)
        平均加权路径。越小越异常。
    """
    n_samples = len(data)
    n_trees = len(model.estimators_)
    weighted_paths = np.zeros(n_samples, dtype=np.float64)

    for est in model.estimators_:
        t = est.tree_
        n_nodes = t.node_count

        # BFS 预计算每个节点的累积加权路径（从根到该节点）
        node_wp = np.zeros(n_nodes, dtype=np.float64)
        stack = [0]
        while stack:
            node = stack.pop()
            lc = t.children_left[node]
            if lc != -1:  # 非叶节点
                n_parent = max(t.n_node_samples[node], 1)
                node_wp[lc] = node_wp[node] + t.n_node_samples[lc] / n_parent
                node_wp[t.children_right[node]] = (
                    node_wp[node] + t.n_node_samples[t.children_right[node]] / n_parent
                )
                stack.append(lc)
                stack.append(t.children_right[node])

        leaves = est.apply(data)
        for i, leaf in enumerate(leaves):
            weighted_paths[i] += node_wp[leaf]

    return weighted_paths / n_trees


class IsolationForestAlgorithm(BaseAlgorithm):
    algorithm_type = 'ml'

    def train(self, data, params: dict, progress_callback=None, labels=None):
        from sklearn.preprocessing import StandardScaler

        contamination = params.get('contamination', 'auto')
        n_estimators = params.get('n_estimators', 100)
        max_samples = self.resolve_sample_size(
            params.get('max_samples', 256), len(data)
        )
        max_features = params.get('max_features', 1.0)
        bootstrap = params.get('bootstrap', False)
        random_state = params.get('random_state', 42)

        logger.info(f"IsolationForest训练 | 数据shape={data.shape}, n_estimators={n_estimators}, "
                    f"max_samples={max_samples}, contamination={contamination}")

        scaler = StandardScaler()
        data = scaler.fit_transform(data)

        logger.info(f"特征标准化后 | min={data.min():.4f}, max={data.max():.4f}, mean={data.mean():.4f}, std={data.std():.4f}")

        model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            max_features=max_features,
            bootstrap=bootstrap,
            contamination=contamination if contamination != 'auto' else 'auto',
            random_state=random_state,
            n_jobs=-1,
        )
        model.fit(data)

        sklearn_anomaly_rate = (model.predict(data) == -1).mean()

        # 计算训练集加权路径，保存 min/max 用于预测时归一化
        train_wp = _compute_weighted_paths(model, data)
        logger.info(f"IsolationForest训练完成 | offset_={model.offset_:.4f} | "
                     f"sklearn默认检出率={sklearn_anomaly_rate:.2%} | "
                     f"加权路径范围=[{train_wp.min():.4f}, {train_wp.max():.4f}]")

        return {
            'model': model,
            'params': params,
            'scaler': scaler,
            'wp_train_min': train_wp.min(),
            'wp_train_max': train_wp.max(),
        }

    def predict(self, model_dict: dict, data, params: dict = None):
        model = model_dict['model']
        scaler = model_dict.get('scaler')
        if scaler is not None:
            data = scaler.transform(data)

        raw_pred = model.predict(data)
        predictions = np.where(raw_pred == -1, 1, 0)

        logger.info(f"IF预测统计 | 预测为异常(-1)数量: {(raw_pred == -1).sum()}, "
                     f"预测为正常(1)数量: {(raw_pred == 1).sum()}")

        # 加权路径评分：越小越异常
        weighted_paths = _compute_weighted_paths(model, data)
        wp_min = model_dict.get('wp_train_min', weighted_paths.min())
        wp_max = model_dict.get('wp_train_max', weighted_paths.max())
        logger.info(f"IF加权路径 | 训练min={wp_min:.4f} max={wp_max:.4f} | "
                     f"测试均值={weighted_paths.mean():.4f}")

        if wp_max - wp_min > 1e-10:
            # 反转：小加权路径 → 高异常分数
            scores = 1.0 - (weighted_paths - wp_min) / (wp_max - wp_min)
            scores = np.clip(scores, 0.0, 1.0)
        else:
            scores = np.zeros(len(weighted_paths))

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
            "name": "Isolation Forest",
            "algorithm_type": "ml",
            "params": [
                {
                    "name": "n_estimators",
                    "label": "树数量 (n_estimators)",
                    "type": "int",
                    "default": 100,
                    "min": 10,
                    "max": 1000,
                    "description": "孤立森林中树的数量。推荐100~200，越多结果越稳定但训练越慢。原论文验证超过100棵后收益递减。",
                },
                {
                    "name": "max_samples",
                    "label": "采样数量 (max_samples)",
                    "type": "int_or_float",
                    "default": 256,
                    "default_mode": "int",
                    "min_int": 64,
                    "max_int": 1000000,
                    "min_float": 0.01,
                    "max_float": 1.0,
                    "description": "训练每棵树时采样的样本数量。支持两种模式：\n  · 样本数（整数）：绝对采样数量，适合数据集大小固定的情况。推荐256，原论文验证256已接近最优。\n  · 比例（小数∈(0,1]）：按总样本百分比采样。0.5=50%，1.0=使用全部样本。\n全量采样会淹没异常点，严重降低检测能力。推荐保持256或使用0.1~0.3的比例。",
                },
                {
                    "name": "max_features",
                    "label": "特征比例 (max_features)",
                    "type": "float",
                    "default": 1.0,
                    "min": 0.1,
                    "max": 1.0,
                    "description": "每个节点分裂时考虑的特征比例。推荐1.0(使用全部特征)，日志模板频次特征维度通常不高，无需降维。",
                },
                {
                    "name": "bootstrap",
                    "label": "自助采样 (bootstrap)",
                    "type": "bool",
                    "default": False,
                    "description": "采样方式。False=不放回抽样(推荐，原论文默认)，True=有放回自助法。不放回能更好地打破正常样本聚集。",
                },
                {
                    "name": "contamination",
                    "label": "异常比例 (contamination)",
                    "type": "float_or_auto",
                    "default": "auto",
                    "min": 0.0,
                    "max": 0.5,
                    "description": "预期异常数据比例。'auto'由算法自动推断（推荐，适合未知异常率场景）。若已知大致异常率可手动设，如0.01表示1%。",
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
