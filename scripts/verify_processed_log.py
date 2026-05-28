"""
验证 processed log 是否满足要求：
1. 异常标签文件中的每个异常 block 都保留在新 log 中
2. 原 log 随机抽取 100 个正常 block，新 log 中有模板序列和长度相同的正常 block

比对使用同一 Drain3 实例确保模板一致性。
"""

import sys
import os
import csv
import random
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.log_reader import extract_block_id
from core.drain_parser import DrainParser
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_anomaly_labels(label_file: str) -> dict[str, bool]:
    labels = {}
    with open(label_file, 'r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            labels[row['BlockId']] = row['Label'].lower() == 'anomaly'
    return labels


def extract_all_blk_ids(log_file: str) -> set[str]:
    """快速提取文件中所有 blk_id（仅 regex，不涉及 Drain3）。"""
    blk_ids = set()
    with open(log_file, 'r', encoding='utf-8') as f:
        for line in f:
            bid = extract_block_id(line)
            if bid:
                blk_ids.add(bid)
    return blk_ids


def collect_block_templates(
    log_file: str,
    parser: DrainParser,
    target_blk_ids: set[str] | None = None,
) -> dict[str, tuple]:
    """用已初始化的 DrainParser 逐行解析，返回 (templates_tuple, length)。

    若 target_blk_ids 非 None，仅收集指定 block 的序列；
    否则收集全部 block。
    """
    blk_templates: dict[str, list[str]] = defaultdict(list)

    with open(log_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            stripped = line.rstrip('\n\r')
            bid = extract_block_id(stripped)
            if not bid:
                continue
            if target_blk_ids is not None and bid not in target_blk_ids:
                # 仍喂给 Drain3 以维持模板聚类状态
                parser._process_line(stripped)
                continue

            result = parser._process_line(stripped)
            template = result['Template']
            blk_templates[bid].append(template)

            if (i + 1) % 500000 == 0:
                logger.info(f"  解析进度: {i + 1} 行, 已收集 {len(blk_templates)} block")

    out = {}
    for bid, templates in blk_templates.items():
        out[bid] = (tuple(templates), len(templates))
    return out


def main():
    base_dir = Path(__file__).parent.parent
    original_log = str(base_dir / "日志数据集" / "HDFS.log")
    label_file = str(base_dir / "日志数据集" / "preprocessed" / "anomaly_label.csv")

    dataset_dir = base_dir / "日志数据集"
    processed_files = sorted(dataset_dir.glob("HDFS_processed_*.log"))
    if not processed_files:
        logger.error("未找到 processed log 文件")
        return
    processed_log = str(processed_files[-1])
    logger.info(f"待验证文件: {processed_log}")

    # 加载标签
    labels = load_anomaly_labels(label_file)
    anomaly_ids = {bid for bid, is_ano in labels.items() if is_ano}
    logger.info(f"标签: {len(labels)} 个 block (异常: {len(anomaly_ids)})")

    # ========== 验证一：异常 block 全保留（仅 regex，不涉及 Drain3）==========
    logger.info("=" * 60)
    logger.info("验证一：检查异常 block 是否全部保留")
    logger.info("=" * 60)

    processed_blks = extract_all_blk_ids(processed_log)
    logger.info(f"处理后文件 block 数: {len(processed_blks)}")

    missing_anomaly = anomaly_ids - processed_blks
    if missing_anomaly:
        logger.error(f"❌ 缺失异常 block: {len(missing_anomaly)}")
    else:
        logger.info(f"✓ 所有 {len(anomaly_ids)} 个异常 block 均已保留")

    # ========== 验证二：正常 block 去重正确 ==========
    logger.info("=" * 60)
    logger.info("验证二：随机抽取 100 个正常 block，检查新 log 中有匹配")
    logger.info("=" * 60)

    # 快速提取原 log 所有 blk_id，抽样正常 block
    logger.info("提取原 log 的 block 列表...")
    original_blks = extract_all_blk_ids(original_log)
    normal_original_ids = [bid for bid in original_blks if labels.get(bid) is False]
    logger.info(f"原 log 正常 block: {len(normal_original_ids)}")

    sample_size = min(100, len(normal_original_ids))
    sampled_ids = set(random.sample(normal_original_ids, sample_size))
    logger.info(f"随机抽样: {sample_size} 个")

    # 用同一 DrainParser 依次解析两个文件，保证模板字符串一致
    parser = DrainParser(sim_th=0.4, depth=4, max_children=100)
    parser._ensure_miner()

    # 先解析处理后 log，收集全部正常 block 的模板序列
    logger.info("Drain3 解析处理后 log...")
    processed_seqs = collect_block_templates(processed_log, parser, target_blk_ids=None)
    processed_normal_seqs = set()
    for bid, seq in processed_seqs.items():
        is_ano = labels.get(bid)
        if is_ano is None or is_ano is False:
            processed_normal_seqs.add(seq)
    logger.info(f"处理后正常 block: {len(processed_normal_seqs)} 个唯一序列")

    # 继续解析原 log，仅收集抽样 block 的模板序列（其余行喂给 Drain3 但不收集）
    logger.info("Drain3 解析原 log（仅收集抽样 block）...")
    sampled_seqs = collect_block_templates(original_log, parser, target_blk_ids=sampled_ids)
    logger.info(f"收集到 {len(sampled_seqs)} 个抽样 block 的序列")

    # 逐一比对
    matched = 0
    unmatched = []
    for bid in sampled_ids:
        seq = sampled_seqs.get(bid)
        if seq is None:
            unmatched.append((bid, None))
            continue
        if seq in processed_normal_seqs:
            matched += 1
        else:
            unmatched.append((bid, seq))

    logger.info(f"匹配: {matched}/{sample_size}")
    logger.info(f"未匹配: {len(unmatched)}")

    if unmatched:
        logger.warning(f"❌ 未匹配详情:")
        for bid, seq in unmatched[:10]:
            if seq is None:
                logger.warning(f"    {bid}: 未收集到模板序列")
            else:
                templates, length = seq
                in_processed = bid in processed_blks
                logger.warning(f"    {bid}: len={length}, 在新log中={in_processed}")
    else:
        logger.info(f"✓ 全部 {sample_size} 个抽样正常 block 均有匹配")

    # ========== 总结 ==========
    logger.info("=" * 60)
    if not missing_anomaly and len(unmatched) == 0:
        logger.info("✓ 验证通过！processed log 符合要求")
    else:
        logger.error("❌ 验证未通过")


if __name__ == "__main__":
    main()
