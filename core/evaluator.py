"""双轨评估引擎 — 行级 + 块级指标。"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class Evaluator:
    """检测结果评估器。"""

    def precompute_block_stats(self, df: pd.DataFrame, strategy: str, size: int) -> pd.DataFrame | None:
        """
        将行级检测结果快速聚合成块级统计信息，用于阈值搜索。

        Parameters
        ----------
        df : DataFrame
            detection_results，必须包含 Label 列和 Score 列；
            若分块策略为 'time' 还需包含 Timestamp 列。
        strategy : str
            'time' 或 'lines'。
        size : int
            时间分块的秒数或行数分块的行数。

        Returns
        -------
        DataFrame (两列: block_true, block_max_score) 或 None（无有效标签数据时）。
        """
        if 'Label' not in df.columns:
            return None
        df_filtered = df[df['Label'].notna()].copy()
        if len(df_filtered) == 0:
            return None

        if strategy == 'time':
            if 'Timestamp' not in df_filtered.columns:
                return None
            original_count = len(df_filtered)
            df_filtered = df_filtered[df_filtered['Timestamp'].notna()].copy()
            filtered_count = original_count - len(df_filtered)
            if filtered_count > 0:
                logger.warning(
                    f"按时间分块时过滤了 {filtered_count} 行无时间戳数据 "
                    f"(原始 {original_count} 行，剩余 {len(df_filtered)} 行)"
                )
            if len(df_filtered) == 0:
                return None
            df_indexed = df_filtered.set_index('Timestamp')
            groups = df_indexed.groupby(pd.Grouper(freq=f'{size}s'))
            block_ids = groups.ngroup().values
            df_filtered = df_filtered.reset_index(drop=True)
            df_filtered['block_id'] = block_ids
        else:
            df_filtered = df_filtered.reset_index(drop=True)
            df_filtered['block_id'] = np.arange(len(df_filtered)) // size

        block_stats = df_filtered.groupby('block_id').agg(
            block_true=('Label', 'max'),
            block_max_score=('Score', 'max'),
        )
        return block_stats

    def precompute_block_stats_by_group(self, df: pd.DataFrame) -> pd.DataFrame | None:
        """按 GroupId 聚合块级统计，用于阈值搜索（替代人工分块）。

        返回 DataFrame (block_true, block_max_score) 或 None。
        """
        if 'GroupId' not in df.columns or 'Label' not in df.columns:
            return None
        valid = df[df['GroupId'].notna() & df['Label'].notna()]
        if len(valid) == 0:
            return None
        return valid.groupby('GroupId').agg(
            block_true=('Label', 'max'),
            block_max_score=('Score', 'max'),
        )

    def evaluate_by_group(self, df: pd.DataFrame) -> dict:
        """按 GroupId 聚合评估：块级指标即为最终验收指标。

        any-hit 规则：块内任一行被判异常 → 整块判异常。
        """
        if 'GroupId' not in df.columns or 'Label' not in df.columns:
            return {}
        valid = df[df['GroupId'].notna() & df['Label'].notna()]
        if len(valid) == 0:
            return {}
        block_df = valid.groupby('GroupId').agg(
            block_true=('Label', 'max'),
            block_pred=('Prediction', 'max'),
        )
        return {
            'block_metrics': self._calc_metrics(
                block_df['block_true'].values.astype(int),
                block_df['block_pred'].values.astype(int),
            )
        }

    def evaluate(self, detection_results: pd.DataFrame, strategy: str, size: int) -> dict:
        """
        执行评估。

        Parameters
        ----------
        detection_results : DataFrame
            必须包含 Prediction, Score, Label 列。
        strategy : str
            'time' 或 'lines'。
        size : int
            分块大小（秒或行数）。

        Returns
        -------
        dict
            {'block_metrics': {...}, 'row_metrics': {...}} 或空字典。
        """
        df = detection_results.copy()

        # 预检查
        if 'Label' not in df.columns or df['Label'].isna().all():
            return {}

        # 过滤无标签行
        df_labeled = df.dropna(subset=['Label']).copy()
        if len(df_labeled) == 0:
            return {}

        # 分块
        if strategy == 'time':
            if 'Timestamp' not in df_labeled.columns or df_labeled['Timestamp'].isna().all():
                raise ValueError("数据无时间戳，无法按时间分块")
            # 过滤 NaN Timestamp
            original_count = len(df_labeled)
            df_labeled = df_labeled.dropna(subset=['Timestamp']).copy()
            filtered_count = original_count - len(df_labeled)
            if filtered_count > 0:
                logger.warning(
                    f"按时间分块时过滤了 {filtered_count} 行无时间戳数据 "
                    f"(原始 {original_count} 行，剩余 {len(df_labeled)} 行)"
                )
            if len(df_labeled) == 0:
                return {}
            df_indexed = df_labeled.set_index('Timestamp')
            groups = df_indexed.groupby(pd.Grouper(freq=f'{size}s'))
            block_data = []
            for _, group in groups:
                if len(group) == 0:
                    continue
                block_pred = int(group['Prediction'].max())
                block_true = int(group['Label'].max())
                block_data.append({'pred': block_pred, 'true': block_true})
            if not block_data:
                return {}
            block_df = pd.DataFrame(block_data)
        else:
            # 按行数分块
            df_labeled = df_labeled.reset_index(drop=True)
            df_labeled['BlockId'] = np.arange(len(df_labeled)) // size
            block_df = df_labeled.groupby('BlockId').agg(
                pred=('Prediction', 'max'),
                true=('Label', 'max'),
            ).reset_index()

        if len(block_df) == 0:
            return {}

        # 块级指标
        block_metrics = self._calc_metrics(block_df['true'].values, block_df['pred'].values)

        # 行级指标
        row_true = df_labeled['Label'].values.astype(int)
        row_pred = df_labeled['Prediction'].values.astype(int)
        row_metrics = self._calc_metrics(row_true, row_pred)

        return {
            'block_metrics': block_metrics,
            'row_metrics': row_metrics,
        }

    @staticmethod
    def _calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        """计算分类指标。"""
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        return {
            'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1': round(f1, 4),
            'fpr': round(fpr, 4),
        }
