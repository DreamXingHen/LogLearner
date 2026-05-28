"""检测调度中心 — 统一行级检测输出。"""

import os
import json
import logging

import numpy as np
import pandas as pd

from .vectorizer import LogVectorizer

logger = logging.getLogger(__name__)


def _load_algorithm_class(algorithm_type: str, algorithm_name: str):
    """动态加载算法类。"""
    import importlib
    algorithms_dir = os.path.join(os.path.dirname(__file__), 'algorithms')
    for fname in os.listdir(algorithms_dir):
        if fname.endswith('.py') and not fname.startswith('_') and fname != 'base.py':
            module_name = fname[:-3]
            try:
                mod = importlib.import_module(f'core.algorithms.{module_name}')
                for attr_name in dir(mod):
                    if attr_name.startswith('_') or attr_name == 'BaseAlgorithm':
                        continue
                    attr = getattr(mod, attr_name)
                    if (isinstance(attr, type)
                            and hasattr(attr, 'algorithm_type')
                            and attr is not type
                            and callable(attr)):
                        try:
                            inst = attr()
                            params_spec = inst.get_default_params()
                            if params_spec.get('name') == algorithm_name:
                                return inst
                        except Exception:
                            pass
            except Exception as e:
                logger.warning(f"加载算法模块 {fname} 失败: {e}")
    raise ValueError(f"未找到算法: {algorithm_name}")


def detect_anomalies(
    parsed_logs: pd.DataFrame,
    model_dir: str,
    context_range: int = 5,
    progress_callback=None,
) -> pd.DataFrame | None:
    """
    执行异常检测。

    Parameters
    ----------
    parsed_logs : DataFrame
        含 TemplateId 列的 Drain 解析结果。
    model_dir : str
        模型目录路径。
    context_range : int
        上下文行数。
    progress_callback : callable | None
        进度回调。

    Returns
    -------
    DataFrame | None
        行级检测结果。None 表示取消。
    """
    # 加载元数据
    meta_path = os.path.join(model_dir, '_meta.json')
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)

    algorithm_type = meta['algorithm_type']
    algorithm_name = meta['algorithm_name']

    algo = _load_algorithm_class(algorithm_type, algorithm_name)

    # ========== 组级检测通道 ==========
    training_mode = meta.get('training_mode', 'window')
    if training_mode == 'group':
        if 'GroupId' not in parsed_logs.columns:
            raise ValueError("模型以分组模式训练，但数据无 GroupId 列")

        vec_config = meta.get('vectorizer_config', {})
        vec_method = vec_config.get('method', 'window_count')
        use_param = vec_config.get('use_param_features', False)
        use_entropy = vec_config.get('use_entropy_features', False)
        decay = vec_config.get('decay', 0.2)

        vectorizer = LogVectorizer()
        if vec_config:
            vectorizer.set_config(vec_config)

        logger.info(f"组级检测 | method={vec_method}, use_param_features={use_param}, "
                    f"use_entropy_features={use_entropy}, decay={decay}")
        group_result = vectorizer.transform_by_group(
            parsed_logs, method=vec_method,
            use_param_features=use_param,
            use_entropy_features=use_entropy,
            decay=decay,
            progress_callback=progress_callback,
        )
        if group_result is None:
            return None

        # 分组特征已提取完毕，原始 DataFrame 可释放
        del parsed_logs

        if algorithm_type == 'dl':
            model_dict = algo.load_model(model_dir)
            predictions, scores = algo.predict_by_group(
                model_dict, group_result['sequences']
            )
        else:
            model_dict = algo.load_model(model_dir)
            predictions, scores = algo.predict(
                model_dict, group_result['features']
            )

        # 直接构建组级结果 DataFrame（一行 = 一个组，不广播到行）
        result_df = pd.DataFrame({
            'GroupId': group_result['group_ids'],
            'Prediction': predictions,
            'Score': scores,
            'GroupSize': [len(seq) for seq in group_result['sequences']],
        })
        if 'labels' in group_result:
            result_df['Label'] = group_result['labels']
        else:
            result_df['Label'] = np.nan

        logger.info(f"组级检测完成 | 组数={len(result_df)}, 异常组数={predictions.sum()}")
        return result_df

    # ========== 原有窗口检测通道 ==========
    if algorithm_type == 'ml':
        # 加载模型，从 _meta.json 获取向量化器配置
        logger.info("加载模型...")
        model_dict = algo.load_model(model_dir)
        vec_config = meta.get('vectorizer_config', {})
        vec_method = vec_config.get('method', 'window_count')
        window_size = vec_config.get('window_size', meta.get('window_size', 10))
        step_size = vec_config.get('step_size', meta.get('step_size', 1))

        logger.info(f"ML检测 | 向量化方法={vec_method}, window_size={window_size}, step_size={step_size}, 数据行数={len(parsed_logs)}")

        # 使用模型中的向量化器配置
        vectorizer = LogVectorizer()
        if vec_config:
            vectorizer.set_config(vec_config)

        logger.info("开始向量化...")
        use_param_features = vec_config.get('use_param_features', False)
        result = vectorizer.transform(
            parsed_logs, window_size, step_size, vec_method,
            use_param_features=use_param_features,
            progress_callback=progress_callback,
        )
        if result is None:
            return None
        features, window_indices = result
        logger.info(f"向量化完成 | features shape={features.shape}, windows={len(window_indices)}")

        if progress_callback:
            if hasattr(progress_callback, 'set_text'):
                progress_callback.set_text("正在预测...")
        logger.info("开始预测...")
        predictions_w, scores_w = algo.predict(model_dict, features)
        logger.info(f"预测完成 | 异常窗口数={predictions_w.sum()}")

        # 窗口级映射到行级：分数广播到窗口内所有行取max，预测也广播
        logger.info("开始映射到行级(广播)...")
        n = len(parsed_logs)
        line_predictions = np.zeros(n, dtype=int)
        line_scores = np.zeros(n, dtype=float)
        is_center = np.zeros(n, dtype=bool)
        total_windows = len(window_indices)

        # 诊断：窗口级分数 vs 标签分离度
        if 'Label' in parsed_logs.columns:
            row_labels = parsed_logs['Label'].values
            window_labels = np.zeros(total_windows, dtype=int)
            for w in range(total_windows):
                start = window_indices[w]
                end = min(start + window_size, len(row_labels))
                window_labels[w] = int(row_labels[start:end].max() > 0)
            normal_mask = window_labels == 0
            anomaly_mask = window_labels == 1
            if anomaly_mask.any() and normal_mask.any():
                normal_avg = scores_w[normal_mask].mean()
                anomaly_avg = scores_w[anomaly_mask].mean()
                normal_std = scores_w[normal_mask].std()
                anomaly_std = scores_w[anomaly_mask].std()
                separation = abs(anomaly_avg - normal_avg) / max(normal_std + anomaly_std, 1e-10)
                logger.info(f"窗口分数分离度 | normal={normal_avg:.4f}±{normal_std:.4f}({normal_mask.sum()}窗) "
                             f"anomaly={anomaly_avg:.4f}±{anomaly_std:.4f}({anomaly_mask.sum()}窗) "
                             f"| separation={separation:.2f} (越高区分度越好)")

        for w in range(total_windows):
            start = window_indices[w]
            end = min(start + window_size, n)
            center = start + window_size // 2
            if center >= n:
                center = n - 1

            is_center[center] = True

            # 分数：窗口内所有行取max
            scores_slice = line_scores[start:end]
            update_mask = scores_w[w] > scores_slice
            scores_slice[update_mask] = scores_w[w]

            # 预测：仅标记窗口中心行，避免 any-hit 级联放大误报
            if predictions_w[w] == 1:
                line_predictions[center] = 1

            if w % 100000 == 0 and w > 0:
                logger.info(f"映射进度: {w}/{total_windows}")
        logger.info(f"映射完成 | 异常行数={line_predictions.sum()}")

    elif algorithm_type == 'dl':
        model_dict = algo.load_model(model_dir)
        template_ids = parsed_logs['TemplateId'].values
        if progress_callback:
            if hasattr(progress_callback, 'set_text'):
                progress_callback.set_text("正在预测...")
        result = algo.predict(model_dict, template_ids, progress_callback=progress_callback)
        if result is None:
            return None
        line_predictions, line_scores = result

    else:
        raise ValueError(f"未知算法类型: {algorithm_type}")

    # 构建结果 DataFrame
    result_df = pd.DataFrame({
        'LineId': parsed_logs['LineId'].values if 'LineId' in parsed_logs.columns else range(1, len(parsed_logs) + 1),
        'RawContent': parsed_logs['RawContent'].values if 'RawContent' in parsed_logs.columns else [''] * len(parsed_logs),
        'Prediction': line_predictions,
        'Score': line_scores,
    })

    # ML 分支：添加 IsWindowCenter 列
    if algorithm_type == 'ml':
        result_df['IsWindowCenter'] = is_center

    # 合并 Label 列
    if 'Label' in parsed_logs.columns:
        result_df['Label'] = parsed_logs['Label'].values
    else:
        result_df['Label'] = np.nan

    # 合并 Timestamp 列
    if 'Timestamp' in parsed_logs.columns:
        result_df['Timestamp'] = parsed_logs['Timestamp'].values

    # 合并 GroupId 列（步骤二的分组信息，用于后续块级评估）
    if 'GroupId' in parsed_logs.columns:
        result_df['GroupId'] = parsed_logs['GroupId'].values

    # 上下文扩展
    result_df['ContextType'] = ''
    core_indices = result_df[result_df['Prediction'] == 1].index.tolist()
    for idx in core_indices:
        result_df.loc[idx, 'ContextType'] = 'core'
        start = max(0, idx - context_range)
        end = min(len(result_df), idx + context_range + 1)
        for j in range(start, end):
            if result_df.loc[j, 'ContextType'] != 'core':
                result_df.loc[j, 'ContextType'] = 'context'

    return result_df
