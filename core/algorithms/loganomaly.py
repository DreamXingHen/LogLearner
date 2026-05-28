"""LogAnomaly: 基于双向 LSTM + Attention 的日志序列异常检测。"""

import os
import pickle
import logging

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

from .base import BaseAlgorithm

logger = logging.getLogger(__name__)


def _build_trie(normal_sequences):
    """用正常序列构建前缀树（Trie），用嵌套 dict 表示。

    每个序列是 TemplateId 列表。'__end__' 键标记完整序列的终止节点。
    """
    root = {}
    for seq in normal_sequences:
        node = root
        for tid in seq:
            node = node.setdefault(tid, {})
        node['__end__'] = True
    return root


def _check_trie(trie_root, seq):
    """检查序列在前缀树中的状态。

    Returns:
        (is_truncated: bool, reason: str)
        - truncated: 序列是某个更长正常序列的前缀（到达非终止节点）
        - complete:  序列精确匹配某个正常序列（到达终止节点）
        - diverged:  序列包含不在正常路径中的模板（中途分叉）
    """
    node = trie_root
    for tid in seq:
        if tid not in node:
            return False, 'diverged'
        node = node[tid]
    if node.get('__end__'):
        return False, 'complete'
    else:
        return True, 'truncated'


def _iter_nodes(node):
    """递归遍历 Trie 所有节点，用于计数。"""
    yield node
    for key, child in node.items():
        if key != '__end__':
            yield from _iter_nodes(child)


class _AdditiveAttention(nn.Module):
    """加性注意力：对 LSTM 各时间步输出学习权重并加权求和。

    输入 (batch, seq_len, hidden_dim) → 输出 (batch, hidden_dim)。
    不依赖 max_token_len，比 logai 的 Attention 更灵活。
    """

    def __init__(self, hidden_dim):
        super().__init__()
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, lstm_output):
        scores = self.v(lstm_output).squeeze(-1)        # (batch, seq_len)
        weights = torch.softmax(scores, dim=1)           # (batch, seq_len)
        context = torch.bmm(weights.unsqueeze(1), lstm_output).squeeze(1)  # (batch, hidden)
        return context


class LogAnomalyAlgorithm(BaseAlgorithm):
    algorithm_type = 'dl'

    def train(self, data, params: dict, progress_callback=None, labels=None):
        """
        data: TemplateId 数组 (np.ndarray)
        """
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        window_size = params.get('window_size', 10)
        hidden_size = params.get('hidden_size', 64)
        num_layers = params.get('num_layers', 2)
        embedding_dim = params.get('embedding_dim', 32)
        dropout = params.get('dropout', 0.1)
        epochs = params.get('epochs', 100)
        batch_size = int(params.get('batch_size', '128'))
        learning_rate = params.get('learning_rate', 0.001)
        top_k = params.get('top_k', 10)
        optimizer_name = params.get('optimizer', 'adam')
        grad_clip = params.get('grad_clip', 1.0)
        patience = params.get('early_stop_patience', 15)
        num_directions = int(params.get('num_directions', 2))
        use_attention = params.get('use_attention', True)
        if isinstance(use_attention, str):
            use_attention = use_attention.lower() in ('true', '1', 'yes')

        # 校验
        if window_size < 1:
            raise ValueError("window_size 必须 >= 1")
        if len(data) < window_size:
            raise ValueError(f"数据量 ({len(data)}) 不足以训练 (需要 > {window_size} 条)")

        # 过滤 NaN TemplateId（异常值会污染训练目标）
        nan_mask = np.isnan(data)
        if nan_mask.any():
            logger.warning(f"数据中包含 {nan_mask.sum()} 个 NaN TemplateId，已过滤")
            data = data[~nan_mask]

        # 构建词汇表，预留 [UNK]=0
        unique_ids = sorted(set(int(x) for x in data if not np.isnan(x)))
        id_to_idx = {uid: idx + 1 for idx, uid in enumerate(unique_ids)}
        id_to_idx['UNK'] = 0
        idx_to_id = {v: k for k, v in id_to_idx.items() if k != 'UNK'}
        vocab_size = len(unique_ids)

        # 转换为内部索引
        indexed = np.array([id_to_idx.get(int(x), 0) if not np.isnan(x) else 0 for x in data])

        # 构建窗口序列
        sequences = []
        targets = []
        for i in range(len(indexed) - window_size):
            sequences.append(indexed[i:i + window_size])
            targets.append(indexed[i + window_size] - 1)  # 映射到 [0, vocab_size-1]，匹配 CrossEntropyLoss

        sequences = np.array(sequences)
        targets = np.array(targets)

        # 时序划分 80/20
        split = int(0.8 * len(sequences))
        train_seq, val_seq = sequences[:split], sequences[split:]
        train_tgt, val_tgt = targets[:split], targets[split:]

        # 预转换验证集 tensor，避免每个 epoch 重复 numpy→torch
        val_seq_t = torch.LongTensor(val_seq)
        val_tgt_t = torch.LongTensor(val_tgt)

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        lstm_hidden = hidden_size * num_directions
        embedding = nn.Embedding(vocab_size + 1, embedding_dim).to(device)
        lstm = nn.LSTM(embedding_dim, hidden_size, num_layers, batch_first=True,
                       bidirectional=(num_directions == 2),
                       dropout=dropout if num_layers > 1 else 0).to(device)
        attention = _AdditiveAttention(lstm_hidden).to(device) if use_attention else None
        fc = nn.Linear(lstm_hidden, vocab_size).to(device)

        criterion = nn.CrossEntropyLoss()
        params_list = list(embedding.parameters()) + list(lstm.parameters()) + list(fc.parameters())
        if attention is not None:
            params_list += list(attention.parameters())

        if optimizer_name == 'adam':
            optimizer = torch.optim.Adam(params_list, lr=learning_rate)
        elif optimizer_name == 'sgd':
            optimizer = torch.optim.SGD(params_list, lr=learning_rate)
        elif optimizer_name == 'adamw':
            optimizer = torch.optim.AdamW(params_list, lr=learning_rate)
        else:
            optimizer = torch.optim.Adam(params_list, lr=learning_rate)

        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6)

        # 训练
        train_ds = TensorDataset(
            torch.LongTensor(train_seq),
            torch.LongTensor(train_tgt),
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        best_hit_rate = 0.0
        best_val_loss = float('inf')
        best_state = None
        no_improve = 0

        for epoch in range(epochs):
            total_loss = 0
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                embeds = embedding(batch_x)
                lstm_out, _ = lstm(embeds)
                context = attention(lstm_out) if attention is not None else lstm_out[:, -1, :]
                logits = fc(context)
                loss = criterion(logits, batch_y)
                optimizer.zero_grad()
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(params_list, grad_clip)
                optimizer.step()
                total_loss += loss.item()

                if progress_callback and hasattr(progress_callback, '__self__'):
                    if hasattr(progress_callback.__self__, 'should_cancel') and progress_callback.__self__.should_cancel:
                        return None

            if progress_callback:
                progress_callback(epoch + 1, epochs)
                if hasattr(progress_callback, 'set_text'):
                    progress_callback.set_text(
                        f"Epoch {epoch + 1}/{epochs} | Loss: {total_loss / max(len(train_loader), 1):.4f}"
                    )
                if hasattr(progress_callback, '__self__') and hasattr(progress_callback.__self__, 'should_cancel'):
                    if progress_callback.__self__.should_cancel:
                        return None

            # 跳过 epoch 0 验证（随机初始化无意义），直接保存初始状态
            if epoch == 0:
                best_state = {
                    'embedding': {k: v.cpu().clone() for k, v in embedding.state_dict().items()},
                    'lstm': {k: v.cpu().clone() for k, v in lstm.state_dict().items()},
                    'fc': {k: v.cpu().clone() for k, v in fc.state_dict().items()},
                    'attention': {k: v.cpu().clone() for k, v in attention.state_dict().items()} if attention is not None else None,
                }
                continue

            # 验证（使用预转换的 tensor）
            embedding.eval()
            lstm.eval()
            fc.eval()
            if attention is not None:
                attention.eval()
            hit_count = 0
            total_count = 0
            val_loss = 0.0
            val_batches = 0
            if len(val_seq) > 0:
                with torch.no_grad():
                    for i in range(0, len(val_seq), batch_size):
                        batch_x = val_seq_t[i:i + batch_size].to(device)
                        batch_y = val_tgt_t[i:i + batch_size].to(device)
                        embeds = embedding(batch_x)
                        lstm_out, _ = lstm(embeds)
                        context = attention(lstm_out) if attention is not None else lstm_out[:, -1, :]
                        logits = fc(context)
                        val_loss += criterion(logits, batch_y).item()
                        val_batches += 1
                        _, top_k_idx = torch.topk(logits, min(top_k, vocab_size), dim=1)
                        for j in range(len(batch_y)):
                            if batch_y[j] in top_k_idx[j]:
                                hit_count += 1
                        total_count += len(batch_y)

            epoch_hit_rate = hit_count / total_count if total_count > 0 else 0.0
            epoch_val_loss = val_loss / max(val_batches, 1)

            old_lr = optimizer.param_groups[0]['lr']
            scheduler.step(epoch_val_loss)
            new_lr = optimizer.param_groups[0]['lr']
            if new_lr < old_lr:
                logger.info(f"学习率衰减: {old_lr:.2e} → {new_lr:.2e}")

            # 早停判断：Top-K 为主，Loss 为平局决胜
            is_better = False
            if epoch_hit_rate > best_hit_rate:
                is_better = True
            elif epoch_hit_rate == best_hit_rate and epoch_val_loss < best_val_loss:
                is_better = True

            if is_better:
                best_hit_rate = epoch_hit_rate
                best_val_loss = epoch_val_loss
                no_improve = 0
                best_state = {
                    'embedding': {k: v.cpu().clone() for k, v in embedding.state_dict().items()},
                    'lstm': {k: v.cpu().clone() for k, v in lstm.state_dict().items()},
                    'fc': {k: v.cpu().clone() for k, v in fc.state_dict().items()},
                    'attention': {k: v.cpu().clone() for k, v in attention.state_dict().items()} if attention is not None else None,
                }
                logger.info(f"Epoch {epoch+1}: 新的最佳模型，验证 Top-K={best_hit_rate:.2%}, Val Loss={best_val_loss:.4f}")
            else:
                no_improve += 1
                if hasattr(progress_callback, 'set_text'):
                    progress_callback.set_text(
                        f"Epoch {epoch + 1}/{epochs} | Loss: {total_loss / max(len(train_loader), 1):.4f}"
                        f" | Val Loss: {epoch_val_loss:.4f} | Val Top-K: {epoch_hit_rate:.2%} (best: {best_hit_rate:.2%}, 未提升{no_improve}轮)"
                    )

            # 恢复训练模式
            embedding.train()
            lstm.train()
            fc.train()
            if attention is not None:
                attention.train()

            # 真正早停
            if no_improve >= patience:
                logger.info(f"早停：验证指标连续 {patience} 轮未提升，在第 {epoch+1}/{epochs} 轮停止")
                break

        # 恢复最佳模型
        if best_state is not None:
            embedding.load_state_dict(best_state['embedding'])
            lstm.load_state_dict(best_state['lstm'])
            fc.load_state_dict(best_state['fc'])
            if best_state.get('attention') is not None and attention is not None:
                attention.load_state_dict(best_state['attention'])
            logger.info(f"训练完成，已恢复最佳模型（验证 Top-K: {best_hit_rate:.2%}, Val Loss: {best_val_loss:.4f})")
        elif len(val_seq) == 0:
            logger.warning("验证集为空（数据量不足），无法评估模型，请增加训练数据或增大 window_size")

        return {
            'embedding': embedding.cpu(),
            'lstm': lstm.cpu(),
            'fc': fc.cpu(),
            'attention': attention.cpu() if attention is not None else None,
            'id_to_idx': id_to_idx,
            'idx_to_id': idx_to_id,
            'vocab_size': vocab_size,
            'embedding_dim': embedding_dim,
            'hidden_size': hidden_size,
            'num_layers': num_layers,
            'num_directions': num_directions,
            'use_attention': use_attention,
            'window_size': window_size,
            'top_k': top_k,
            'hit_rate': best_hit_rate,
            'val_loss': best_val_loss,
            'normal_len_mean': 0.0,
            'normal_len_std': 1.0,
            'params': params,
        }

    def predict(self, model_dict: dict, data, params: dict = None, progress_callback=None):
        """
        data: TemplateId 数组
        """
        import torch
        import torch.nn as nn

        window_size = model_dict['window_size']
        top_k = model_dict['top_k']
        id_to_idx = model_dict['id_to_idx']
        vocab_size = model_dict['vocab_size']
        embedding = model_dict['embedding']
        lstm = model_dict['lstm']
        fc = model_dict['fc']
        attention = model_dict.get('attention')

        embedding.eval()
        lstm.eval()
        fc.eval()
        if attention is not None:
            attention.eval()

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        embedding = embedding.to(device)
        lstm = lstm.to(device)
        fc = fc.to(device)
        if attention is not None:
            attention = attention.to(device)

        n = len(data)
        predictions = np.zeros(n, dtype=int)
        scores = np.zeros(n, dtype=float)

        indexed = np.array([id_to_idx.get(int(x), 0) if not np.isnan(x) else 0 for x in data])

        num_windows = n - window_size
        logger.info(f"LogAnomaly预测 | 序列长度={n}, 窗口大小={window_size}")

        infer_batch_size = 1024

        with torch.no_grad():
            # 处理前 window_size 个位置（左填充零作为上下文），消除检测盲区
            first_n = min(window_size, n)
            if first_n > 1:
                padded_windows = np.zeros((first_n - 1, window_size), dtype=np.int64)
                for i in range(1, first_n):
                    context = indexed[:i]
                    padded_windows[i - 1, -len(context):] = context[-window_size:]

                x = torch.LongTensor(padded_windows).to(device)
                embeds = embedding(x)
                lstm_out, _ = lstm(embeds)
                context = attention(lstm_out) if attention is not None else lstm_out[:, -1, :]
                logits = fc(context)
                probs = torch.softmax(logits, dim=1)
                _, top_k_indices = torch.topk(probs, min(top_k, vocab_size), dim=1)

                for j in range(first_n - 1):
                    i = j + 1
                    actual_idx = indexed[i]
                    model_idx = actual_idx - 1
                    if actual_idx == 0 or model_idx < 0 or model_idx >= vocab_size:
                        predictions[i] = 1
                        scores[i] = model_dict.get('params', {}).get('unk_score', 0.9)
                    elif model_idx not in top_k_indices[j]:
                        predictions[i] = 1
                        scores[i] = 1.0 - probs[j][model_idx].item()
                    else:
                        predictions[i] = 0
                        scores[i] = 1.0 - probs[j][model_idx].item()

            if num_windows <= 0:
                return predictions, scores

            for batch_start in range(0, num_windows, infer_batch_size):
                batch_end = min(batch_start + infer_batch_size, num_windows)
                batch_windows = np.array([indexed[i:i + window_size] for i in range(batch_start, batch_end)])

                x = torch.LongTensor(batch_windows).to(device)
                embeds = embedding(x)
                lstm_out, _ = lstm(embeds)
                context = attention(lstm_out) if attention is not None else lstm_out[:, -1, :]
                logits = fc(context)
                probs = torch.softmax(logits, dim=1)
                _, top_k_indices = torch.topk(probs, min(top_k, vocab_size), dim=1)

                for j in range(batch_end - batch_start):
                    i = window_size + batch_start + j
                    actual_idx = indexed[i]
                    model_idx = actual_idx - 1

                    if actual_idx == 0 or model_idx < 0 or model_idx >= vocab_size:
                        predictions[i] = 1
                        scores[i] = model_dict.get('params', {}).get('unk_score', 0.9)
                    elif model_idx not in top_k_indices[j]:
                        predictions[i] = 1
                        scores[i] = 1.0 - probs[j][model_idx].item()
                    else:
                        predictions[i] = 0
                        scores[i] = 1.0 - probs[j][model_idx].item()

                if progress_callback:
                    progress_callback(batch_end, num_windows)
                    if hasattr(progress_callback, '__self__') and hasattr(progress_callback.__self__, 'should_cancel'):
                        if progress_callback.__self__.should_cancel:
                            return None

        return predictions, scores

    def train_by_group(self, sequences, labels, window_size: int, params: dict,
                       progress_callback=None):
        """组级训练：组内子窗口 + 短序列 safe_patterns。

        sequences: list[list[int]], 每个组的有序 TemplateId 列表
        labels: np.ndarray, 每个组的标签 (1=异常, 0=正常)
        """
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        # 硬过滤：异常组绝对不进入训练（词汇表/training/safe_patterns 全用正常组）
        normal_mask = labels == 0
        n_total = len(sequences)
        sequences = [seq for seq, keep in zip(sequences, normal_mask) if keep]
        labels = labels[normal_mask]
        if n_total > len(sequences):
            logger.info(f"LogAnomaly 训练入口过滤: {n_total} 组 → {len(sequences)} 正常组 "
                        f"(排除 {n_total - len(sequences)} 异常组)")

        hidden_size = params.get('hidden_size', 64)
        num_layers = params.get('num_layers', 2)
        embedding_dim = params.get('embedding_dim', 32)
        dropout = params.get('dropout', 0.1)
        epochs = params.get('epochs', 100)
        batch_size = int(params.get('batch_size', '128'))
        learning_rate = params.get('learning_rate', 0.001)
        top_k = params.get('top_k', 10)
        optimizer_name = params.get('optimizer', 'adam')
        grad_clip = params.get('grad_clip', 1.0)
        patience = params.get('early_stop_patience', 15)
        num_directions = int(params.get('num_directions', 2))
        use_attention = params.get('use_attention', True)
        if isinstance(use_attention, str):
            use_attention = use_attention.lower() in ('true', '1', 'yes')

        # 仅从正常序列收集词汇表（跳过异常序列）。
        # 异常专属模板不进入词汇表 → 预测时映射为 UNK → 异常分数=1.0，信号不被稀释。
        unique_ids = set()
        for seq, label in zip(sequences, labels):
            if label == 1:
                continue
            for tid in seq:
                unique_ids.add(tid)
        unique_ids = sorted(unique_ids)
        id_to_idx = {uid: idx + 1 for idx, uid in enumerate(unique_ids)}
        id_to_idx['UNK'] = 0
        idx_to_id = {v: k for k, v in id_to_idx.items() if k != 'UNK'}
        vocab_size = len(unique_ids)

        # 训练数据构建：正常组提取子窗口，短序列保存到 safe_patterns
        safe_patterns = set()
        group_windows = []   # list[list[list[int]]]: 每个正常组的子窗口序列列表
        group_targets_list = []  # list[list[int]]: 每个正常组的target列表

        for seq, label in zip(sequences, labels):
            if label == 1:
                continue
            idx_seq = [id_to_idx.get(tid, 0) for tid in seq]
            if len(idx_seq) >= window_size + 1:
                wins = []
                tgts = []
                for i in range(len(idx_seq) - window_size):
                    wins.append(idx_seq[i:i + window_size])
                    tgts.append(idx_seq[i + window_size] - 1)
                group_windows.append(wins)
                group_targets_list.append(tgts)
            elif len(idx_seq) >= 2:
                safe_patterns.add(tuple(idx_seq))

        # 收集正常序列结束模式（用于截断检测）
        ending_ngrams = set()
        for seq in sequences:
            if len(seq) >= 3:
                ending_ngrams.add(tuple(seq[-3:]))

        logger.info(f"截断检测信号: ending_ngrams={len(ending_ngrams)}")

        # 正常组序列长度统计（用于多尺度评分中的长度离群度）
        normal_lens = [len(wins) + window_size for wins in group_windows]
        normal_len_mean = float(np.mean(normal_lens)) if normal_lens else 0.0
        normal_len_std = float(np.std(normal_lens)) if len(normal_lens) >= 2 else 1.0
        logger.info(f"正常组序列长度: mean={normal_len_mean:.1f}, std={normal_len_std:.1f}, n={len(normal_lens)}")

        # 构建前缀树（Trie）用于截断检测
        trie_root = _build_trie(sequences)
        trie_nodes = sum(1 for _ in _iter_nodes(trie_root))
        logger.info(f"前缀树构建完成: {trie_nodes} 节点, {len(sequences)} 个正常序列")

        n_normal_groups = len(group_windows)
        if n_normal_groups == 0:
            logger.warning("组级训练：无足够长度的正常序列，仅保存 safe_patterns")
            lstm_hidden = hidden_size * num_directions
            return {
                'id_to_idx': id_to_idx,
                'idx_to_id': idx_to_id,
                'vocab_size': vocab_size,
                'embedding_dim': embedding_dim,
                'hidden_size': hidden_size,
                'num_layers': num_layers,
                'num_directions': num_directions,
                'use_attention': use_attention,
                'window_size': window_size,
                'top_k': top_k,
                'hit_rate': 0.0,
                'safe_patterns': safe_patterns,
                'ending_ngrams': ending_ngrams,
                'trie_root': trie_root,
                'normal_len_mean': normal_len_mean,
                'normal_len_std': normal_len_std,
                'params': params,
                'training_mode': 'group',
                'embedding': nn.Embedding(vocab_size + 1, embedding_dim),
                'lstm': nn.LSTM(embedding_dim, hidden_size, num_layers, batch_first=True,
                                bidirectional=(num_directions == 2)),
                'fc': nn.Linear(lstm_hidden, vocab_size),
                'attention': _AdditiveAttention(lstm_hidden) if use_attention else None,
            }

        # 按组划分 80/20，确保同组子窗口不跨训练/验证集（杜绝数据泄露）
        split = max(1, int(0.8 * n_normal_groups))

        train_seq_list = []
        train_tgt_list = []
        for wins, tgts in zip(group_windows[:split], group_targets_list[:split]):
            train_seq_list.extend(wins)
            train_tgt_list.extend(tgts)

        val_seq_list = []
        val_tgt_list = []
        for wins, tgts in zip(group_windows[split:], group_targets_list[split:]):
            val_seq_list.extend(wins)
            val_tgt_list.extend(tgts)

        train_seq_data = np.array(train_seq_list)
        train_tgt_data = np.array(train_tgt_list)
        val_seq_data = np.array(val_seq_list)
        val_tgt_data = np.array(val_tgt_list)

        val_seq_t = torch.LongTensor(val_seq_data)
        val_tgt_t = torch.LongTensor(val_tgt_data)

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        lstm_hidden = hidden_size * num_directions
        embedding = nn.Embedding(vocab_size + 1, embedding_dim).to(device)
        lstm = nn.LSTM(embedding_dim, hidden_size, num_layers, batch_first=True,
                       bidirectional=(num_directions == 2),
                       dropout=dropout if num_layers > 1 else 0).to(device)
        attention = _AdditiveAttention(lstm_hidden).to(device) if use_attention else None
        fc = nn.Linear(lstm_hidden, vocab_size).to(device)

        criterion = nn.CrossEntropyLoss()
        params_list = list(embedding.parameters()) + list(lstm.parameters()) + list(fc.parameters())
        if attention is not None:
            params_list += list(attention.parameters())

        if optimizer_name == 'adam':
            optimizer = torch.optim.Adam(params_list, lr=learning_rate)
        elif optimizer_name == 'sgd':
            optimizer = torch.optim.SGD(params_list, lr=learning_rate)
        elif optimizer_name == 'adamw':
            optimizer = torch.optim.AdamW(params_list, lr=learning_rate)
        else:
            optimizer = torch.optim.Adam(params_list, lr=learning_rate)

        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6)

        train_ds = TensorDataset(
            torch.LongTensor(train_seq_data),
            torch.LongTensor(train_tgt_data),
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        best_hit_rate = 0.0
        best_val_loss = float('inf')
        best_state = None
        no_improve = 0

        for epoch in range(epochs):
            total_loss = 0
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                embeds = embedding(batch_x)
                lstm_out, _ = lstm(embeds)
                context = attention(lstm_out) if attention is not None else lstm_out[:, -1, :]
                logits = fc(context)
                loss = criterion(logits, batch_y)
                optimizer.zero_grad()
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(params_list, grad_clip)
                optimizer.step()
                total_loss += loss.item()

                if progress_callback and hasattr(progress_callback, '__self__'):
                    if hasattr(progress_callback.__self__, 'should_cancel') and progress_callback.__self__.should_cancel:
                        return None

            if progress_callback:
                progress_callback(epoch + 1, epochs)
                if hasattr(progress_callback, 'set_text'):
                    progress_callback.set_text(
                        f"Epoch {epoch + 1}/{epochs} | Loss: {total_loss / max(len(train_loader), 1):.4f}"
                    )

            if epoch == 0:
                best_state = {
                    'embedding': {k: v.cpu().clone() for k, v in embedding.state_dict().items()},
                    'lstm': {k: v.cpu().clone() for k, v in lstm.state_dict().items()},
                    'fc': {k: v.cpu().clone() for k, v in fc.state_dict().items()},
                    'attention': {k: v.cpu().clone() for k, v in attention.state_dict().items()} if attention is not None else None,
                }
                continue

            embedding.eval()
            lstm.eval()
            fc.eval()
            if attention is not None:
                attention.eval()
            hit_count = 0
            total_count = 0
            val_loss = 0.0
            val_batches = 0
            if len(val_seq_data) > 0:
                with torch.no_grad():
                    for i in range(0, len(val_seq_data), batch_size):
                        batch_x = val_seq_t[i:i + batch_size].to(device)
                        batch_y = val_tgt_t[i:i + batch_size].to(device)
                        embeds = embedding(batch_x)
                        lstm_out, _ = lstm(embeds)
                        context = attention(lstm_out) if attention is not None else lstm_out[:, -1, :]
                        logits = fc(context)
                        val_loss += criterion(logits, batch_y).item()
                        val_batches += 1
                        _, top_k_idx = torch.topk(logits, min(top_k, vocab_size), dim=1)
                        for j in range(len(batch_y)):
                            if batch_y[j] in top_k_idx[j]:
                                hit_count += 1
                        total_count += len(batch_y)

            epoch_hit_rate = hit_count / total_count if total_count > 0 else 0.0
            epoch_val_loss = val_loss / max(val_batches, 1)

            old_lr = optimizer.param_groups[0]['lr']
            scheduler.step(epoch_val_loss)
            new_lr = optimizer.param_groups[0]['lr']
            if new_lr < old_lr:
                logger.info(f"学习率衰减: {old_lr:.2e} → {new_lr:.2e}")

            # 早停判断：Top-K 为主，Loss 为平局决胜
            is_better = False
            if epoch_hit_rate > best_hit_rate:
                is_better = True
            elif epoch_hit_rate == best_hit_rate and epoch_val_loss < best_val_loss:
                is_better = True

            if is_better:
                best_hit_rate = epoch_hit_rate
                best_val_loss = epoch_val_loss
                no_improve = 0
                best_state = {
                    'embedding': {k: v.cpu().clone() for k, v in embedding.state_dict().items()},
                    'lstm': {k: v.cpu().clone() for k, v in lstm.state_dict().items()},
                    'fc': {k: v.cpu().clone() for k, v in fc.state_dict().items()},
                    'attention': {k: v.cpu().clone() for k, v in attention.state_dict().items()} if attention is not None else None,
                }
                logger.info(f"Epoch {epoch+1}: 新的最佳模型，验证 Top-K={best_hit_rate:.2%}, Val Loss={best_val_loss:.4f}")
            else:
                no_improve += 1
                if hasattr(progress_callback, 'set_text'):
                    progress_callback.set_text(
                        f"Epoch {epoch + 1}/{epochs} | Loss: {total_loss / max(len(train_loader), 1):.4f}"
                        f" | Val Loss: {epoch_val_loss:.4f} | Val Top-K: {epoch_hit_rate:.2%} (best: {best_hit_rate:.2%}, 未提升{no_improve}轮)"
                    )

            embedding.train()
            lstm.train()
            fc.train()
            if attention is not None:
                attention.train()

            if no_improve >= patience:
                logger.info(f"早停：验证指标连续 {patience} 轮未提升，在第 {epoch+1}/{epochs} 轮停止")
                break

        if best_state is not None:
            embedding.load_state_dict(best_state['embedding'])
            lstm.load_state_dict(best_state['lstm'])
            fc.load_state_dict(best_state['fc'])
            if best_state.get('attention') is not None and attention is not None:
                attention.load_state_dict(best_state['attention'])
            logger.info(f"训练完成，已恢复最佳模型（验证 Top-K: {best_hit_rate:.2%}, Val Loss: {best_val_loss:.4f})")

        # Top-K 自动校准：扫描 K=min_k..min(20,vocab_size)，选最小满足≥95%命中率的K
        if len(val_seq_data) > 0:
            embedding.eval()
            lstm.eval()
            fc.eval()
            if attention is not None:
                attention.eval()
            max_k = min(20, vocab_size)
            with torch.no_grad():
                val_probs_list = []
                for i in range(0, len(val_seq_data), batch_size):
                    batch_x = val_seq_t[i:i + batch_size].to(device)
                    embeds = embedding(batch_x)
                    lstm_out, _ = lstm(embeds)
                    context = attention(lstm_out) if attention is not None else lstm_out[:, -1, :]
                    logits = fc(context)
                    probs = torch.softmax(logits, dim=1)
                    val_probs_list.append(probs.cpu())
                val_all_probs = torch.cat(val_probs_list, dim=0)

                calibrated_k = top_k
                best_k_hit = 0.0
                best_k_for_hit = top_k
                min_k = 3  # K 下限，避免极端K值导致正常窗口误判率过高
                for k in range(min_k, max_k + 1):
                    _, top_k_idx = torch.topk(val_all_probs, k, dim=1)
                    hit = 0
                    for j in range(len(val_tgt_data)):
                        if val_tgt_data[j].item() in top_k_idx[j]:
                            hit += 1
                    k_hit_rate = hit / len(val_tgt_data)
                    if k_hit_rate > best_k_hit:
                        best_k_hit = k_hit_rate
                        best_k_for_hit = k
                    if k_hit_rate >= 0.95:
                        calibrated_k = k
                        logger.info(f"Top-K 自动校准: {top_k} → {k} (验证命中率 {k_hit_rate:.2%} ≥ 95%)")
                        break
                else:
                    # 没有K达到95%，使用命中率最高的K（至少≥min_k）
                    calibrated_k = best_k_for_hit
                    logger.info(f"Top-K 自动校准: {top_k} → {calibrated_k} "
                                f"(无K达95%阈值，使用最佳命中率 {best_k_hit:.2%})")
                top_k = calibrated_k

        return {
            'embedding': embedding.cpu(),
            'lstm': lstm.cpu(),
            'fc': fc.cpu(),
            'attention': attention.cpu() if attention is not None else None,
            'id_to_idx': id_to_idx,
            'idx_to_id': idx_to_id,
            'vocab_size': vocab_size,
            'embedding_dim': embedding_dim,
            'hidden_size': hidden_size,
            'num_layers': num_layers,
            'num_directions': num_directions,
            'use_attention': use_attention,
            'window_size': window_size,
            'top_k': top_k,
            'hit_rate': best_hit_rate,
            'val_loss': best_val_loss,
            'safe_patterns': safe_patterns,
            'ending_ngrams': ending_ngrams,
            'trie_root': trie_root,
            'normal_len_mean': normal_len_mean,
            'normal_len_std': normal_len_std,
            'params': params,
            'training_mode': 'group',
        }

    def predict_by_group(self, model_dict: dict, sequences):
        """组级预测：长序列用 LSTM 批量推理，短序列查 safe_patterns。

        检测逻辑：
        - 每个窗口计算异常分数 sc = 1 - P(target | context)
        - 组内多尺度聚合：最大分数 + Top3均值 + 方差 + 长度离群度
        - 组合分数 > anomaly_rate_threshold → 整组异常

        sequences: list[list[int]], 每个组的有序 TemplateId 列表
        Returns: (predictions: np.ndarray, scores: np.ndarray), 每个元素对应一个组
        """
        import torch
        import torch.nn as nn

        window_size = model_dict['window_size']
        anomaly_rate_threshold = model_dict.get('anomaly_rate_threshold', 0.3)
        id_to_idx = model_dict['id_to_idx']
        vocab_size = model_dict['vocab_size']
        safe_patterns = model_dict.get('safe_patterns', set())
        normal_len_mean = model_dict.get('normal_len_mean', 0.0)
        normal_len_std = model_dict.get('normal_len_std', 1.0)
        embedding = model_dict['embedding']
        lstm = model_dict['lstm']
        fc = model_dict['fc']
        attention = model_dict.get('attention')

        embedding.eval()
        lstm.eval()
        fc.eval()
        if attention is not None:
            attention.eval()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        embedding = embedding.to(device)
        lstm = lstm.to(device)
        fc = fc.to(device)
        if attention is not None:
            attention = attention.to(device)

        n_groups = len(sequences)
        predictions = np.zeros(n_groups, dtype=int)
        scores = np.zeros(n_groups, dtype=float)

        # 第一遍：处理短序列 + 收集所有长序列的子窗口
        all_windows = []       # 子窗口列表
        all_targets = []       # 每个子窗口的真实目标模板索引 (0-based, -1=UNK)
        window_to_group = []   # 子窗口 → 组索引映射

        for gi, seq in enumerate(sequences):
            idx_seq = [id_to_idx.get(tid, 0) for tid in seq]

            if len(idx_seq) >= window_size + 1:
                for i in range(len(idx_seq) - window_size):
                    all_windows.append(idx_seq[i:i + window_size])
                    target = idx_seq[i + window_size] - 1
                    all_targets.append(target if 0 <= target < vocab_size else -1)
                    window_to_group.append(gi)
            elif len(idx_seq) >= 2:
                if tuple(idx_seq) in safe_patterns:
                    scores[gi] = 0.0
                    predictions[gi] = 0
                else:
                    scores[gi] = 1.0
                    predictions[gi] = 1
            else:
                scores[gi] = 0.0
                predictions[gi] = 0

        # 第二遍：批量 LSTM 推理 + 多尺度组分数聚合
        # 异常模板的出现概率(P≈0.0001)远低于任何罕见正常转移(P≈0.01)，
        # 取组内最大异常分数即可保留最强异常信号。
        # 同时用 Top3 均值捕获持续性异常，方差捕获不稳定性，长度离群度捕获截断/超长异常。
        if all_windows:
            infer_batch_size = 1024
            from collections import defaultdict
            group_scores = defaultdict(list)  # gi → 窗口异常分数列表

            with torch.no_grad():
                for batch_start in range(0, len(all_windows), infer_batch_size):
                    batch_end = min(batch_start + infer_batch_size, len(all_windows))
                    batch_windows = np.array(all_windows[batch_start:batch_end])
                    batch_targets = all_targets[batch_start:batch_end]
                    batch_groups = window_to_group[batch_start:batch_end]

                    x = torch.LongTensor(batch_windows).to(device)
                    embeds = embedding(x)
                    lstm_out, _ = lstm(embeds)
                    context = attention(lstm_out) if attention is not None else lstm_out[:, -1, :]
                    logits = fc(context)
                    probs = torch.softmax(logits, dim=1)

                    for j in range(batch_end - batch_start):
                        gi = batch_groups[j]
                        target = batch_targets[j]
                        sc = 1.0 if target < 0 else float(1.0 - probs[j][target].item())
                        group_scores[gi].append(sc)

            for gi, sc_list in group_scores.items():
                sc_sorted = sorted(sc_list, reverse=True)
                n = len(sc_list)

                max_score = sc_sorted[0]
                top3_mean = sum(sc_sorted[:3]) / min(3, n)
                mean_score = sum(sc_list) / n
                score_std = (sum((s - mean_score) ** 2 for s in sc_list) / n) ** 0.5
                score_std_norm = min(1.0, score_std * 2.0)  # [0,0.5] → [0,1]

                seq_len = len(sequences[gi])
                if normal_len_std > 0:
                    len_z = abs(seq_len - normal_len_mean) / normal_len_std
                    len_novelty = min(1.0, len_z / 4.0)
                else:
                    len_novelty = 0.0

                scores[gi] = 0.5 * max_score + 0.25 * top3_mean + 0.15 * score_std_norm + 0.1 * len_novelty
                
                predictions[gi] = 1 if scores[gi] > 0.5 else 0

        # 第三遍：截断检测 — 末尾 N-gram
        ending_ngrams = model_dict.get('ending_ngrams', set())

        if ending_ngrams:
            n_truncated = 0
            for gi, seq in enumerate(sequences):
                # 仅检查长序列（短序列已由 safe_patterns 处理）
                if len(seq) < window_size + 1:
                    continue
                # 已被 LSTM 以满分标记的跳过
                if scores[gi] >= 1.0:
                    continue

                # 末尾 N-gram：序列最后3个模板是否像正常结束
                if len(seq) >= 3 and tuple(seq[-3:]) not in ending_ngrams:
                    scores[gi] = 1.0
                    predictions[gi] = 1
                    n_truncated += 1

            if n_truncated > 0:
                logger.info(f"截断检测: {n_truncated} 组被末尾N-gram标记为异常")

        # 第四遍：前缀树截断检测 — 检测属于更长正常序列前缀的截断序列
        trie_root = model_dict.get('trie_root', None)

        if trie_root is not None:
            n_trie = 0
            for gi, seq in enumerate(sequences):
                if predictions[gi] != 0:
                    continue
                if len(seq) < 2:
                    continue
                is_truncated, reason = _check_trie(trie_root, list(seq))
                if is_truncated:
                    scores[gi] = 1.0
                    predictions[gi] = 1
                    n_trie += 1

            if n_trie > 0:
                logger.info(f"前缀树截断检测: {n_trie} 组被标记为异常")

        return predictions, scores

    def save_model(self, model_dict: dict, dir_path: str):
        import torch
        os.makedirs(dir_path, exist_ok=True)
        # 保存 PyTorch 组件
        torch.save({
            'embedding': model_dict['embedding'].state_dict(),
            'lstm': model_dict['lstm'].state_dict(),
            'fc': model_dict['fc'].state_dict(),
            'attention': model_dict['attention'].state_dict() if model_dict.get('attention') is not None else None,
        }, os.path.join(dir_path, 'model_weights.pth'))

        # 保存元数据
        meta = {k: v for k, v in model_dict.items()
                if k not in ('embedding', 'lstm', 'fc', 'attention')}
        with open(os.path.join(dir_path, 'model_meta.pkl'), 'wb') as f:
            pickle.dump(meta, f)

    def load_model(self, dir_path: str) -> dict:
        import torch
        import torch.nn as nn

        with open(os.path.join(dir_path, 'model_meta.pkl'), 'rb') as f:
            meta = pickle.load(f)

        embedding_dim = meta['embedding_dim']
        hidden_size = meta['hidden_size']
        num_layers = meta['num_layers']
        num_directions = meta.get('num_directions', 1)
        use_attention = meta.get('use_attention', False)
        vocab_size = meta['vocab_size']

        lstm_hidden = hidden_size * num_directions
        embedding = nn.Embedding(vocab_size + 1, embedding_dim)
        lstm = nn.LSTM(embedding_dim, hidden_size, num_layers, batch_first=True,
                       bidirectional=(num_directions == 2))
        fc = nn.Linear(lstm_hidden, vocab_size)

        weights = torch.load(os.path.join(dir_path, 'model_weights.pth'), map_location='cpu')
        embedding.load_state_dict(weights['embedding'])
        lstm.load_state_dict(weights['lstm'])
        fc.load_state_dict(weights['fc'])

        attention = None
        if use_attention and weights.get('attention') is not None:
            attention = _AdditiveAttention(lstm_hidden)
            attention.load_state_dict(weights['attention'])

        model_dict = dict(meta)
        model_dict['embedding'] = embedding
        model_dict['lstm'] = lstm
        model_dict['fc'] = fc
        model_dict['attention'] = attention

        return model_dict

    def get_default_params(self) -> dict:
        return {
            "name": "LogAnomaly (BiLSTM+Attention)",
            "algorithm_type": "dl",
            "params": [
                {"name": "window_size", "label": "窗口大小 (window_size)", "type": "int", "default": 10, "min": 2, "max": 100,
                 "description": "历史序列长度，模型根据前N个模板预测下一个模板。HDFS日志推荐10~20，窗口越大上下文越丰富，但训练数据需求越多。"},
                {"name": "hidden_size", "label": "隐藏层维度 (hidden_size)", "type": "int", "default": 64, "min": 16, "max": 512,
                 "description": "LSTM隐藏层神经元数量。推荐64~128，越大模型越复杂、训练越慢。数据量少时用较小值防止过拟合。"},
                {"name": "num_layers", "label": "LSTM层数 (num_layers)", "type": "int", "default": 2, "min": 1, "max": 5,
                 "description": "LSTM堆叠层数。推荐2，数据量大(百万级以上)可尝试3。层数越多越深，但训练时间和过拟合风险均增加。"},
                {"name": "embedding_dim", "label": "嵌入维度 (embedding_dim)", "type": "int", "default": 32, "min": 8, "max": 256,
                 "description": "模板ID嵌入向量的维度。推荐32~64，建议不超过模板数量的一半。越大表达能力越强但参数量增加。"},
                {"name": "num_directions", "label": "LSTM方向 (num_directions)", "type": "select", "default": "2",
                 "options": ["1", "2"],
                 "description": "1=单向LSTM(DeepLog模式)，2=双向LSTM(LogAnomaly模式)。双向能捕获前后上下文，检测能力更强，但训练时间约1.5~1.8倍。"},
                {"name": "use_attention", "label": "注意力机制 (use_attention)", "type": "bool", "default": True,
                 "description": "对所有时间步的LSTM输出加权求和，而非仅取最后一步。增强长程依赖捕获，推荐开启。"},
                {"name": "dropout", "label": "Dropout (dropout)", "type": "float", "default": 0.1, "min": 0.0, "max": 0.5,
                 "description": "Dropout比例，防止过拟合。推荐0.1~0.3，训练数据少或模型大时适当增大。"},
                {"name": "epochs", "label": "训练轮数 (epochs)", "type": "int", "default": 100, "min": 1, "max": 500,
                 "description": "最大训练轮数。配合LR衰减和早停使用，设大一些无妨，LR衰减需要足够轮数。"},
                {"name": "batch_size", "label": "批大小 (batch_size)", "type": "select", "default": "128",
                 "options": ["16", "32", "64", "128", "256", "512"],
                 "description": "每次参数更新的样本数。GPU推荐128~256，CPU推荐32~64。越大训练越快但显存占用高，太小则训练不稳定。"},
                {"name": "top_k", "label": "Top-K (top_k)", "type": "int", "default": 10, "min": 1, "max": 50,
                 "description": "预测时，如果真实模板不在模型预测的前K个候选内，则该窗口异常。K越大越宽容（漏检多），K越小越严格（误报多）。推荐5~15。"},
                {"name": "learning_rate", "label": "学习率 (learning_rate)", "type": "float", "default": 0.001, "min": 0.0001,
                 "max": 0.1,
                 "description": "梯度下降步长。Adam优化器推荐0.001，SGD推荐0.01。太大不收敛，太小训练慢。"},
                {"name": "optimizer", "label": "优化器 (optimizer)", "type": "select", "default": "adam",
                 "options": ["adam", "sgd", "adamw"],
                 "description": "参数优化算法。推荐Adam(通用最佳)，AdamW(权重衰减，适合较大数据)，SGD(需要精细调参)。"},
                {"name": "grad_clip", "label": "梯度裁剪 (grad_clip)", "type": "float", "default": 1.0, "min": 0.1, "max": 10.0,
                 "description": "梯度裁剪阈值，防止梯度爆炸。推荐1.0，训练不稳定时可降至0.5。设0表示不裁剪（不推荐）。"},
                {"name": "early_stop_patience", "label": "早停耐心 (early_stop_patience)", "type": "int", "default": 15, "min": 1, "max": 50,
                 "description": "验证指标连续未提升N轮后提前停止训练。配合LR衰减使用，建议15~25，LR衰减需要时间生效。"},
                {"name": "unk_score", "label": "UNK异常分数 (unk_score)", "type": "float", "default": 0.9, "min": 0.0, "max": 1.0,
                 "description": "训练集未见过的新模板(UNK)的异常分数。高分=更异常。推荐0.8~0.95，0=视为完全正常，1=视为绝对异常。"},
            ],
        }
