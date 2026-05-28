"""日志向量化器 — 包含多种向量化方法。"""

import logging
import re
from collections import Counter
from functools import reduce

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# 延迟检查 scipy 可用性
_SCIPY_OK = False
try:
    from scipy import stats as _scipy_stats
    _SCIPY_OK = True
except ImportError:
    pass

# 参数特征总维度（需与方法内索引保持一致）
N_PARAM_FEATURES = 29

# 预编译正则，避免循环内重复编译
_RE_PURE_NUM = re.compile(r'^([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)$')
_RE_LEADING_NUM = re.compile(r'^([-+]?\d+(?:\.\d+)?)')
_RE_IP = re.compile(r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}')
_RE_PATH = re.compile(r'[/\\]')
_RE_ERROR = re.compile(r'error|fail|exception|timeout|denied|refused|abort|crash', re.IGNORECASE)


def _extract_param_features(window_params_list, n_features: int = N_PARAM_FEATURES) -> np.ndarray:
    """从窗口内所有行的参数列表提取参数特征向量。

    Parameters
    ----------
    window_params_list : array-like
        窗口内各行的 Parameters 列表。
    n_features : int
        输出特征维度（默认29）。内部始终计算完整的29维，返回时截取前 n_features。
    """
    feats = np.zeros(N_PARAM_FEATURES, dtype=np.float64)

    # 分离收集
    num_values = []       # 所有可转为float的数值（含从字符串首部提取的）
    str_values = []       # 所有非纯数值的原始字符串（用于字符串特征）
    pure_num_count = 0    # 纯数值参数条目数
    total_param_items = 0  # 所有参数条目数
    rows_total = 0
    rows_empty = 0

    # ---- 第一遍：遍历分类 ----
    for params in window_params_list:
        if hasattr(params, 'tolist'):
            params = params.tolist()
        rows_total += 1
        if not isinstance(params, list) or len(params) == 0:
            rows_empty += 1
            continue
        for p in params:
            total_param_items += 1
            p_str = str(p).strip()
            if not p_str:
                continue
            m_pure = _RE_PURE_NUM.match(p_str)
            if m_pure:
                pure_num_count += 1
                num_values.append(float(m_pure.group(1)))
            else:
                str_values.append(p_str)
                m_lead = _RE_LEADING_NUM.match(p_str)
                if m_lead:
                    num_values.append(float(m_lead.group(1)))

    n_nums = len(num_values)
    n_strs = len(str_values)

    # ===== 类别 A: 数值统计 (索引 0~12) =====
    if n_nums > 0:
        nums = np.array(num_values, dtype=np.float64)
        feats[0] = np.mean(nums)
        feats[1] = np.std(nums)
        feats[2] = np.min(nums)
        feats[3] = np.max(nums)
        feats[4] = float(n_nums)
        feats[5] = np.median(nums)
        feats[6] = feats[3] - feats[2]                     # range
        feats[7] = np.percentile(nums, 25)                  # q25
        feats[8] = np.percentile(nums, 75)                  # q75
        feats[9] = feats[8] - feats[7]                      # iqr

        if abs(feats[0]) > 1e-10:
            feats[10] = feats[1] / feats[0]                 # cv
        else:
            feats[10] = 0.0

        if _SCIPY_OK and n_nums >= 3:
            feats[11] = float(_scipy_stats.skew(nums))      # skewness
        else:
            feats[11] = 0.0

        feats[12] = float((nums == 0.0).sum()) / n_nums     # zero_ratio

    # ===== 类别 B: 分布形态 (索引 13~14) =====
    if n_nums >= 3 and _SCIPY_OK:
        feats[13] = float(_scipy_stats.kurtosis(nums))        # kurtosis
    else:
        feats[13] = 0.0

    if n_nums > 0:
        feats[14] = float(len(set(round(v, 6) for v in num_values)))  # 唯一数值个数
    else:
        feats[14] = 0.0

    # ===== 类别 C: 数值时序 (索引 15~18) =====
    if n_nums >= 3:
        nums_arr = np.array(num_values, dtype=np.float64)
        diffs = np.diff(nums_arr)
        feats[15] = np.mean(diffs)
        feats[16] = np.std(diffs)

        x = np.arange(len(nums_arr), dtype=np.float64)
        try:
            slope, _ = np.polyfit(x, nums_arr, 1)
            feats[17] = float(slope)
        except Exception:
            feats[17] = 0.0

        with np.errstate(divide='ignore', invalid='ignore'):
            changes = np.abs(diffs) / (np.abs(nums_arr[:-1]) + 1e-10)
            feats[18] = float((changes > 0.2).mean())

    # ===== 类别 D: 字符串 (索引 19~25) =====
    if n_strs > 0:
        str_lens = np.array([len(s) for s in str_values], dtype=np.float64)
        feats[19] = float(n_strs)                           # str_count
        feats[20] = np.mean(str_lens)                        # str_len_mean
        feats[21] = np.max(str_lens)                         # str_len_max
        feats[22] = float(len(set(str_values))) / n_strs     # str_unique_ratio

        has_ip = False
        has_path = False
        has_error = False
        for s in str_values:
            if not has_ip and _RE_IP.search(s):
                has_ip = True
            if not has_path and _RE_PATH.search(s):
                has_path = True
            if not has_error and _RE_ERROR.search(s):
                has_error = True
            if has_ip and has_path and has_error:
                break
        feats[23] = 1.0 if has_ip else 0.0
        feats[24] = 1.0 if has_path else 0.0
        feats[25] = 1.0 if has_error else 0.0

    # ===== 类别 E: 类型分布 (索引 26~28) =====
    if total_param_items > 0:
        feats[26] = float(pure_num_count) / total_param_items   # num_ratio
        feats[27] = float(n_strs) / total_param_items           # str_ratio
    feats[28] = float(rows_empty) / max(rows_total, 1)          # empty_ratio

    return feats[:n_features]


# 保留旧函数名以兼容测试（内部转调新函数）
def _extract_numerical_params(params_list):
    """[兼容] 旧接口，返回数值列表。"""
    nums = []
    for params in params_list:
        if isinstance(params, list):
            for p in params:
                p_str = str(p)
                m = _RE_PURE_NUM.match(p_str)
                if m:
                    nums.append(float(m.group(1)))
                else:
                    m2 = _RE_LEADING_NUM.match(p_str)
                    if m2:
                        nums.append(float(m2.group(1)))
    return nums


def _extract_entropy_features(sequences: list, template_vocab: dict, global_counts: dict = None) -> np.ndarray:
    """对每组模板序列提取6维熵特征。

    Parameters
    ----------
    sequences : list[list[int]]
        每组的有序 TemplateId 列表。
    template_vocab : dict
        {template_id: index} 映射。
    global_counts : dict | None
        全局 {template_id: count}，用于 KL 散度。

    Returns
    -------
    np.ndarray : shape (n_groups, 6)
        [shannon_entropy, renyi_entropy_2, gini_simpson, unique_count,
         kl_divergence, perplexity]
    """
    n_groups = len(sequences)
    feats = np.zeros((n_groups, 6), dtype=np.float64)

    # 全局分布（用于 KL 散度）
    global_p = None
    if global_counts:
        total = sum(global_counts.values())
        if total > 0:
            n_vocab = len(template_vocab)
            global_p = np.zeros(n_vocab, dtype=np.float64)
            for tid, cnt in global_counts.items():
                if tid in template_vocab:
                    global_p[template_vocab[tid]] = cnt / total
            global_p = np.maximum(global_p, 1e-12)
            global_p /= global_p.sum()

    n_vocab = len(template_vocab)
    for i, seq in enumerate(sequences):
        if not seq:
            continue

        counter = Counter(seq)
        total = len(seq)

        # 组内分布
        p = np.zeros(n_vocab, dtype=np.float64)
        for tid, cnt in counter.items():
            if tid in template_vocab:
                p[template_vocab[tid]] = cnt / total

        nonzero = p > 0
        if not nonzero.any():
            continue

        p_nz = p[nonzero]

        # Shannon entropy: -Σ p·log₂(p)
        feats[i, 0] = -np.sum(p_nz * np.log2(p_nz))

        # Rényi entropy order 2: -log₂(Σ p²)
        sum_sq = np.sum(p_nz ** 2)
        feats[i, 1] = -np.log2(max(sum_sq, 1e-12))

        # Gini-Simpson: 1 - Σ p²
        feats[i, 2] = 1.0 - sum_sq

        # Unique template count
        feats[i, 3] = float(len(counter))

        # KL divergence: Σ p(t)·log₂(p(t)/q(t))
        if global_p is not None:
            p_full = np.maximum(p, 1e-12)
            p_full /= p_full.sum()
            kl = np.sum(p_full[nonzero] * np.log2(p_full[nonzero] / global_p[nonzero]))
            feats[i, 4] = max(kl, 0.0)

        # Perplexity: 2^H
        feats[i, 5] = 2.0 ** feats[i, 0]

    return feats


class LogVectorizer:
    """将日志模板序列转为特征矩阵，支持多种向量化方法。"""

    def __init__(self):
        self.template_vocab = {}
        self.ngram_vocab = {}
        self.method = 'window_count'
        self.window_size = 10
        self.step_size = 1
        self.ngram_n = 2
        self.idf = None
        self.use_param_features = False  # 默认不使用参数特征
        self.n_param_features = N_PARAM_FEATURES
        self.use_entropy_features = False  # 默认不使用序列熵特征
        self.use_seq_len_features = False  # 默认不使用序列长度特征
        self.decay = 0.2  # 位置加权衰减因子

    @staticmethod
    def _get_tid_mapping(template_vocab: dict) -> np.ndarray:
        """将模板ID到列索引的dict转为numpy映射数组，用于向量化查找。"""
        if not template_vocab:
            return np.array([], dtype=np.int32)
        max_tid = max(template_vocab.keys())
        mapping = np.full(max_tid + 1, -1, dtype=np.int32)
        for tid, idx in template_vocab.items():
            mapping[tid] = idx
        return mapping

    def transform(
        self,
        parsed_logs: pd.DataFrame,
        window_size: int = 10,
        step_size: int = 1,
        method: str = 'window_count',
        use_param_features: bool = False,
        progress_callback=None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """
        将 TemplateId 序列转为特征矩阵。

        Parameters
        ----------
        parsed_logs : DataFrame
            必须包含 TemplateId 列。
        window_size : int
            窗口大小。
        step_size : int
            步长。
        method : str
            向量化方法: 'window_count', 'ngram', 'tfidf'
        progress_callback : callable | None
            进度回调。
        """
        self.method = method
        self.window_size = window_size
        self.step_size = step_size
        self.use_param_features = use_param_features

        n = len(parsed_logs)

        if window_size < 1:
            raise ValueError(f"window_size 必须 >= 1，当前值: {window_size}")
        if window_size > n:
            raise ValueError(
                f"window_size ({window_size}) 不能大于数据行数 ({n})，"
                f"请减小窗口大小或增加数据量"
            )

        logger.info("=" * 60)
        logger.info(f"开始向量化 | 方法: {method}")
        logger.info(f"输入数据形状: {parsed_logs.shape}")
        logger.info(f"输入数据列名: {parsed_logs.columns.tolist()}")
        logger.info(f"窗口大小: {window_size}, 步长: {step_size}")
        if 'Parameters' in parsed_logs.columns:
            logger.info("检测到Parameters列，前3个示例:")
            for i, params in enumerate(parsed_logs['Parameters'].head(3).tolist()):
                logger.info(f"  第{i+1}行: {params}")
        else:
            logger.info("Parameters列: 不存在")
        logger.info("=" * 60)

        if method == 'ngram':
            return self._transform_ngram(parsed_logs, window_size, step_size, progress_callback)
        elif method == 'tfidf':
            return self._transform_tfidf(parsed_logs, window_size, step_size, progress_callback)
        elif method == 'window_count_weighted':
            return self._transform_window_count(parsed_logs, window_size, step_size, progress_callback)
        else:
            return self._transform_window_count(parsed_logs, window_size, step_size, progress_callback)

    def transform_by_group(
        self,
        parsed_logs: pd.DataFrame,
        method: str = 'window_count',
        use_param_features: bool = False,
        use_entropy_features: bool = False,
        decay: float = 0.2,
        progress_callback=None,
    ) -> dict | None:
        """按 GroupId 分组提取特征，替代 transform() 在分组模式下的角色。

        Returns
        -------
        dict | None
            {
                'features': np.ndarray,        # (n_groups, n_features) ML 用
                'group_ids': list[str],        # 每个组的 GroupId
                'labels': np.ndarray,          # (n_groups,) 每个组的标签
                'sequences': list[list[int]],  # 每组的有序 TemplateId 列表（DL 用）
            }
        """
        self.method = method
        self.use_param_features = use_param_features
        self.use_entropy_features = use_entropy_features
        self.decay = decay

        if 'GroupId' not in parsed_logs.columns:
            return None
        if 'TemplateId' not in parsed_logs.columns:
            return None

        logger.info("=" * 60)
        logger.info(f"开始分组向量化 | 方法: {method}, 参数特征: {use_param_features}, "
                    f"熵特征: {use_entropy_features}, decay: {decay}")
        logger.info(f"输入数据形状: {parsed_logs.shape}")
        logger.info("=" * 60)

        # 按 GroupId 分组，保持组内原始顺序
        groups = parsed_logs.groupby('GroupId', sort=False)
        group_ids = []
        sequences = []
        labels = []

        for gid, grp in groups:
            group_ids.append(str(gid))
            tids = grp['TemplateId'].dropna().values.astype(int)
            sequences.append(tids.tolist())
            if 'Label' in grp.columns:
                labels.append(int(grp['Label'].max()))
            else:
                labels.append(np.nan)

        labels_arr = np.array(labels, dtype=float)
        n_groups = len(sequences)
        logger.info(f"分组完成 | 组数={n_groups}, 平均组大小={sum(len(s) for s in sequences)/max(n_groups, 1):.1f}")

        # 构建/复用模板词表（训练时构建，检测时复用 set_config 恢复的）
        if not self.template_vocab:
            unique_ids = set()
            for seq in sequences:
                for tid in seq:
                    unique_ids.add(tid)
            sorted_ids = sorted(unique_ids)
            self.template_vocab = {tid: idx for idx, tid in enumerate(sorted_ids)}
        n_templates = len(self.template_vocab)

        if method == 'tfidf':
            features = self._build_tfidf_by_group(sequences, n_templates, n_groups)
        elif method == 'ngram':
            features = self._build_ngram_by_group(sequences, n_groups)
        elif method == 'window_count_weighted':
            features = self._build_window_count_weighted_by_group(sequences, n_templates, n_groups, decay)
        else:
            features = self._build_window_count_by_group(sequences, n_templates, n_groups)

        # 参数特征
        if use_param_features and 'Parameters' in parsed_logs.columns:
            n_pf = self.n_param_features
            param_feat = np.zeros((n_groups, n_pf), dtype=np.float64)
            for i, (gid, grp) in enumerate(groups):
                params_list = grp['Parameters'].values
                param_feat[i] = _extract_param_features(params_list, n_pf)
            features = np.hstack([features, param_feat])

        # 序列长度特征（1维）
        if self.use_seq_len_features:
            seq_len_feat = np.array([len(s) for s in sequences], dtype=np.float64).reshape(-1, 1)
            seq_len_feat = np.log1p(seq_len_feat)
            features = np.hstack([features, seq_len_feat])

        # 序列熵特征
        if use_entropy_features:
            if not self.template_vocab:
                global_counts = Counter()
            else:
                global_counts = Counter()
                for seq in sequences:
                    for tid in seq:
                        global_counts[tid] += 1
            entropy_feat = _extract_entropy_features(sequences, self.template_vocab, global_counts)
            features = np.hstack([features, entropy_feat])

        logger.info(f"分组向量化完成 | features shape={features.shape}")
        return {
            'features': features,
            'group_ids': group_ids,
            'labels': labels_arr,
            'sequences': sequences,
        }

    def _build_window_count_by_group(self, sequences, n_templates, n_groups):
        """组级 window_count 特征：模板计数向量（向量化路径）"""
        features = np.zeros((n_groups, n_templates), dtype=np.float64)
        if n_groups == 0 or n_templates == 0:
            return features

        total = sum(len(s) for s in sequences)
        if total == 0:
            return features

        mapping = self._get_tid_mapping(self.template_vocab)

        rows = np.empty(total, dtype=np.int32)
        cols = np.empty(total, dtype=np.int32)
        pos = 0
        for i, seq in enumerate(sequences):
            n = len(seq)
            if n == 0:
                continue
            rows[pos:pos + n] = i
            seq_arr = np.asarray(seq, dtype=np.int32)
            safe = np.clip(seq_arr, 0, mapping.size - 1)
            mapped = mapping[safe]
            mapped[(seq_arr < 0) | (seq_arr >= mapping.size)] = -1
            cols[pos:pos + n] = mapped
            pos += n

        valid = cols >= 0
        if not valid.any():
            return features

        rows_v = rows[valid].astype(np.int64)
        cols_v = cols[valid].astype(np.int64)
        flat = rows_v * n_templates + cols_v
        features = np.bincount(flat, minlength=n_groups * n_templates).reshape(
            n_groups, n_templates).astype(np.float64)
        return features

    def _build_ngram_by_group(self, sequences, n_groups):
        """组级 ngram 特征：bigram 计数（向量化路径，全量 bigram）。"""
        if not self.ngram_vocab:
            ngrams_all = []
            for seq in sequences:
                for i in range(len(seq) - 1):
                    ngrams_all.append((seq[i], seq[i + 1]))
            ngram_counts = Counter(ngrams_all)
            # 全量 bigram，按频率降序。模板数少时（如34→≤1156维）开销可控
            self.ngram_vocab = {ng: idx for idx, (ng, _) in enumerate(ngram_counts.most_common())}
        n_ngram = len(self.ngram_vocab)

        if n_ngram == 0 or n_groups == 0:
            return np.zeros((n_groups, 0), dtype=np.float64)

        total_ngrams = sum(max(0, len(s) - 1) for s in sequences)
        if total_ngrams == 0:
            return np.zeros((n_groups, n_ngram), dtype=np.float64)

        rows = np.empty(total_ngrams, dtype=np.int32)
        cols = np.empty(total_ngrams, dtype=np.int32)
        pos = 0
        for i, seq in enumerate(sequences):
            for j in range(len(seq) - 1):
                ng = (seq[j], seq[j + 1])
                idx = self.ngram_vocab.get(ng, -1)
                if idx >= 0:
                    rows[pos] = i
                    cols[pos] = idx
                    pos += 1

        if pos == 0:
            return np.zeros((n_groups, n_ngram), dtype=np.float64)

        rows_v = rows[:pos].astype(np.int64)
        cols_v = cols[:pos].astype(np.int64)
        flat = rows_v * n_ngram + cols_v
        features = np.bincount(flat, minlength=n_groups * n_ngram).reshape(
            n_groups, n_ngram).astype(np.float64)
        return features

    def _build_tfidf_by_group(self, sequences, n_templates, n_groups):
        """组级 TF-IDF：每个 group = 一个文档（训练时计算 IDF，检测时复用）"""
        if n_groups == 0 or n_templates == 0:
            return np.zeros((n_groups, n_templates), dtype=np.float64)

        total = sum(len(s) for s in sequences)
        if total == 0:
            return np.zeros((n_groups, n_templates), dtype=np.float64)

        # TF：扁平化 → bincount（复用 window_count 的向量化策略）
        mapping = self._get_tid_mapping(self.template_vocab)

        rows = np.empty(total, dtype=np.int32)
        cols = np.empty(total, dtype=np.int32)
        pos = 0
        for i, seq in enumerate(sequences):
            n = len(seq)
            if n == 0:
                continue
            rows[pos:pos + n] = i
            seq_arr = np.asarray(seq, dtype=np.int32)
            safe = np.clip(seq_arr, 0, mapping.size - 1)
            mapped = mapping[safe]
            mapped[(seq_arr < 0) | (seq_arr >= mapping.size)] = -1
            cols[pos:pos + n] = mapped
            pos += n

        valid = cols >= 0
        if valid.any():
            rows_v = rows[valid].astype(np.int64)
            cols_v = cols[valid].astype(np.int64)
            flat = rows_v * n_templates + cols_v
            tf = np.bincount(flat, minlength=n_groups * n_templates).reshape(
                n_groups, n_templates).astype(np.float64)
        else:
            tf = np.zeros((n_groups, n_templates), dtype=np.float64)

        # IDF（训练时计算，检测时复用 set_config 恢复的）
        if self.idf is None:
            df = np.zeros(n_templates, dtype=np.float64)
            for i, seq in enumerate(sequences):
                unique_tids = set(tid for tid in seq if tid in self.template_vocab)
                for tid in unique_tids:
                    df[self.template_vocab[tid]] += 1
            idf = np.log((n_groups + 1) / (df + 1)) + 1
            self.idf = idf
        else:
            idf = self.idf

        features = tf * idf
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        norms[norms == 0] = 1
        features = features / norms
        return features

    def _build_window_count_weighted_by_group(self, sequences, n_templates, n_groups, decay):
        """组级位置加权模板计数：靠后模板权重更高（向量化路径）。

        w(pos, seq_len) = exp(decay × (pos - seq_len + 1))
        """
        if n_groups == 0 or n_templates == 0:
            return np.zeros((n_groups, n_templates), dtype=np.float64)

        total = sum(len(s) for s in sequences)
        if total == 0:
            return np.zeros((n_groups, n_templates), dtype=np.float64)

        mapping = self._get_tid_mapping(self.template_vocab)

        rows = np.empty(total, dtype=np.int32)
        cols = np.empty(total, dtype=np.int32)
        weights = np.empty(total, dtype=np.float64)
        pos = 0
        for i, seq in enumerate(sequences):
            n = len(seq)
            if n == 0:
                continue
            rows[pos:pos + n] = i
            seq_arr = np.asarray(seq, dtype=np.int32)
            safe = np.clip(seq_arr, 0, mapping.size - 1)
            mapped = mapping[safe]
            mapped[(seq_arr < 0) | (seq_arr >= mapping.size)] = -1
            cols[pos:pos + n] = mapped
            weights[pos:pos + n] = np.exp(decay * (np.arange(n) - n + 1))
            pos += n

        valid = cols >= 0
        if not valid.any():
            return np.zeros((n_groups, n_templates), dtype=np.float64)

        rows_v = rows[valid].astype(np.int64)
        cols_v = cols[valid].astype(np.int64)
        w_v = weights[valid]
        flat = rows_v * n_templates + cols_v
        features = np.bincount(flat, weights=w_v,
                                minlength=n_groups * n_templates).reshape(
            n_groups, n_templates).astype(np.float64)
        return features

    def _transform_window_count(
        self,
        parsed_logs: pd.DataFrame,
        window_size: int,
        step_size: int,
        progress_callback,
    ):
        """滑动窗口 + 模板计数（可选参数特征）"""
        template_ids = parsed_logs['TemplateId'].values
        params_list = parsed_logs['Parameters'].values if 'Parameters' in parsed_logs.columns else np.array([[] for _ in range(len(parsed_logs))])
        n = len(template_ids)

        if not self.template_vocab:
            unique_ids = set()
            for tid in template_ids:
                if pd.notna(tid):
                    unique_ids.add(int(tid))
            sorted_ids = sorted(unique_ids)
            self.template_vocab = {tid: idx for idx, tid in enumerate(sorted_ids)}

        n_templates = len(self.template_vocab)
        n_pf = self.n_param_features if self.use_param_features else 0
        n_windows = (n - window_size) // step_size + 1
        if n_windows <= 0:
            return np.zeros((0, n_templates + n_pf), dtype=np.float64), np.array([], dtype=int)

        features = np.zeros((n_windows, n_templates + n_pf), dtype=np.float64)
        indices = np.zeros(n_windows, dtype=int)

        for w in range(n_windows):
            start = w * step_size
            end = start + window_size
            window = template_ids[start:end]
            counter = Counter()
            for tid in window:
                if pd.notna(tid):
                    tid_int = int(tid)
                    if tid_int in self.template_vocab:
                        counter[tid_int] += 1

            for tid, count in counter.items():
                features[w, self.template_vocab[tid]] = count

            if self.use_param_features:
                window_params = params_list[start:end]
                features[w, n_templates:n_templates + n_pf] = _extract_param_features(window_params, n_pf)

            indices[w] = start

            if progress_callback and w % 500 == 0:
                progress_callback(w + 1, n_windows)

        if progress_callback:
            progress_callback(n_windows, n_windows)

        if self.use_param_features:
            logger.info(f"window_count向量化完成 | shape={features.shape} (模板{n_templates}维 + 参数{n_pf}维)")
        else:
            logger.info(f"window_count向量化完成 | shape={features.shape} (仅模板{n_templates}维，参数特征已禁用)")
        return features, indices

    def _transform_ngram(
        self,
        parsed_logs: pd.DataFrame,
        window_size: int,
        step_size: int,
        progress_callback,
    ):
        """N-gram 序列特征（可选参数特征）"""
        template_ids = parsed_logs['TemplateId'].values
        params_list = parsed_logs['Parameters'].values if 'Parameters' in parsed_logs.columns else np.array([[] for _ in range(len(parsed_logs))])
        n = len(template_ids)

        if not self.template_vocab:
            unique_ids = set()
            for tid in template_ids:
                if pd.notna(tid):
                    unique_ids.add(int(tid))
            sorted_ids = sorted(unique_ids)
            self.template_vocab = {tid: idx for idx, tid in enumerate(sorted_ids)}

        n_windows = (n - window_size) // step_size + 1
        n_pf = self.n_param_features if self.use_param_features else 0

        if n_windows <= 0:
            if self.ngram_vocab:
                n_ngram_features = len(self.ngram_vocab)
                return np.zeros((0, n_ngram_features + n_pf), dtype=np.float64), np.array([], dtype=int)
            else:
                return np.zeros((0, 100 + n_pf), dtype=np.float64), np.array([], dtype=int)

        ngrams = []
        for i in range(n - self.ngram_n + 1):
            ng = tuple(template_ids[i:i + self.ngram_n])
            if all(pd.notna(t) for t in ng):
                ngrams.append(ng)

        ngram_counts = Counter(ngrams)
        # 全量 ngram，按频率降序
        self.ngram_vocab = {ng: idx for idx, (ng, _) in enumerate(ngram_counts.most_common())}

        n_ngram_features = len(self.ngram_vocab)
        features = np.zeros((n_windows, n_ngram_features + n_pf), dtype=np.float64)
        indices = np.zeros(n_windows, dtype=int)

        for w in range(n_windows):
            start = w * step_size
            end = start + window_size
            window = template_ids[start:end]

            window_ngrams = []
            for i in range(len(window) - self.ngram_n + 1):
                ng = tuple(window[i:i + self.ngram_n])
                if all(pd.notna(t) for t in ng):
                    window_ngrams.append(ng)

            ng_counter = Counter(window_ngrams)
            for ng, count in ng_counter.items():
                if ng in self.ngram_vocab:
                    features[w, self.ngram_vocab[ng]] = count

            if self.use_param_features:
                window_params = params_list[start:end]
                features[w, n_ngram_features:n_ngram_features + n_pf] = _extract_param_features(window_params, n_pf)

            indices[w] = start

            if progress_callback and w % 500 == 0:
                progress_callback(w + 1, n_windows)

        if progress_callback:
            progress_callback(n_windows, n_windows)

        if self.use_param_features:
            logger.info(f"N-gram向量化完成 | shape={features.shape} (ngram{n_ngram_features}维 + 参数{n_pf}维)")
        else:
            logger.info(f"N-gram向量化完成 | shape={features.shape} (仅ngram{n_ngram_features}维，参数特征已禁用)")
        return features, indices

    def _transform_tfidf(
        self,
        parsed_logs: pd.DataFrame,
        window_size: int,
        step_size: int,
        progress_callback,
    ):
        """TF-IDF 向量化（可选参数特征）"""
        template_ids = parsed_logs['TemplateId'].values
        params_list = parsed_logs['Parameters'].values if 'Parameters' in parsed_logs.columns else np.array([[] for _ in range(len(parsed_logs))])
        n = len(template_ids)

        if not self.template_vocab:
            unique_ids = set()
            for tid in template_ids:
                if pd.notna(tid):
                    unique_ids.add(int(tid))
            sorted_ids = sorted(unique_ids)
            self.template_vocab = {tid: idx for idx, tid in enumerate(sorted_ids)}

        n_templates = len(self.template_vocab)
        n_pf = self.n_param_features if self.use_param_features else 0
        n_windows = (n - window_size) // step_size + 1
        if n_windows <= 0:
            return np.zeros((0, n_templates + n_pf), dtype=np.float64), np.array([], dtype=int)

        tf = np.zeros((n_windows, n_templates), dtype=np.float64)
        param_features = np.zeros((n_windows, n_pf), dtype=np.float64)
        indices = np.zeros(n_windows, dtype=int)

        df = np.zeros(n_templates, dtype=np.float64)
        for w in range(n_windows):
            start = w * step_size
            end = start + window_size
            window = template_ids[start:end]
            counter = Counter()
            for tid in window:
                if pd.notna(tid):
                    tid_int = int(tid)
                    if tid_int in self.template_vocab:
                        counter[tid_int] += 1

            for tid, count in counter.items():
                tf[w, self.template_vocab[tid]] = count

            if self.use_param_features:
                window_params = params_list[start:end]
                param_features[w] = _extract_param_features(window_params, n_pf)

            indices[w] = start

            unique_in_window = set(counter.keys())
            for tid in unique_in_window:
                df[self.template_vocab[tid]] += 1

            if progress_callback and w % 500 == 0:
                progress_callback(w + 1, n_windows)

        if progress_callback:
            progress_callback(n_windows, n_windows)

        idf = np.log((n_windows + 1) / (df + 1)) + 1
        self.idf = idf

        features = tf * idf
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        norms[norms == 0] = 1
        features = features / norms

        if self.use_param_features:
            features = np.hstack([features, param_features])

        if self.use_param_features:
            logger.info(f"TF-IDF向量化完成 | shape={features.shape} (TF-IDF{n_templates}维 + 参数{n_pf}维)")
        else:
            logger.info(f"TF-IDF向量化完成 | shape={features.shape} (仅TF-IDF{n_templates}维，参数特征已禁用)")
        return features, indices

    def get_config(self) -> dict:
        """获取向量化器配置，用于保存（所有值均为 JSON 可序列化类型）"""
        # template_vocab: int key → str key, 确保 JSON 序列化后能正确恢复
        serializable_vocab = {str(k): v for k, v in self.template_vocab.items()}
        # ngram_vocab: tuple key → str key
        serializable_ngram = {str(k): v for k, v in self.ngram_vocab.items()}
        # idf: numpy array → list
        serializable_idf = self.idf.tolist() if self.idf is not None else None
        return {
            'method': self.method,
            'window_size': self.window_size,
            'step_size': self.step_size,
            'ngram_n': self.ngram_n,
            'template_vocab': serializable_vocab,
            'ngram_vocab': serializable_ngram,
            'idf': serializable_idf,
            'use_param_features': self.use_param_features,
            'n_param_features': self.n_param_features,
            'use_entropy_features': self.use_entropy_features,
            'use_seq_len_features': self.use_seq_len_features,
            'decay': self.decay,
        }

    def set_config(self, config: dict):
        """从配置恢复向量化器（兼容 pickle 和 JSON 两种来源的类型差异）"""
        import ast
        import numpy as np

        self.method = config.get('method', 'window_count')
        self.window_size = config.get('window_size', 10)
        self.step_size = config.get('step_size', 1)
        self.ngram_n = config.get('ngram_n', 2)

        # template_vocab: JSON 序列化后 key 变为 str，需转回 int
        raw_vocab = config.get('template_vocab', {})
        self.template_vocab = {}
        for k, v in raw_vocab.items():
            try:
                self.template_vocab[int(k)] = v
            except (ValueError, TypeError):
                self.template_vocab[k] = v

        # ngram_vocab: JSON 序列化后 tuple key 变为 str "(1, 2)"，需转回 tuple
        raw_ngram = config.get('ngram_vocab', {})
        self.ngram_vocab = {}
        for k, v in raw_ngram.items():
            if isinstance(k, str) and k.startswith('('):
                try:
                    self.ngram_vocab[ast.literal_eval(k)] = v
                except (ValueError, SyntaxError):
                    self.ngram_vocab[k] = v
            else:
                self.ngram_vocab[k] = v

        # idf: JSON 序列化后 numpy array → list，需转回 np.ndarray
        raw_idf = config.get('idf', None)
        if raw_idf is not None and not isinstance(raw_idf, np.ndarray):
            self.idf = np.array(raw_idf, dtype=np.float64)
        else:
            self.idf = raw_idf

        self.use_param_features = config.get('use_param_features', False)
        self.n_param_features = config.get('n_param_features', 5)  # 旧模型默认为5维
        self.use_entropy_features = config.get('use_entropy_features', False)
        self.use_seq_len_features = config.get('use_seq_len_features', False)
        self.decay = config.get('decay', 0.2)
