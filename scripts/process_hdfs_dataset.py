"""
HDFS数据集处理脚本
功能：
1. 按blk_id分组日志
2. 保留所有异常标签的分组
3. 正常分组去重：模板序列和长度相同的只保留一个（使用Drain3解析模板）
4. 输出新的日志文件，不影响源文件
"""

import sys
import os
import csv
import logging
from collections import defaultdict
from pathlib import Path

# 确保项目根目录在 path 中
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.log_reader import extract_block_id
from core.drain_parser import DrainParser

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_anomaly_labels(label_file: str) -> dict[str, bool]:
    """加载异常标签，返回 blk_id -> is_anomaly 的映射。"""
    labels = {}
    with open(label_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            blk_id = row['BlockId']
            labels[blk_id] = row['Label'].lower() == 'anomaly'
    return labels


def process_log_file(log_file: str, label_file: str, output_file: str) -> None:
    """处理日志文件：逐行 Drain3 解析 → 分组 → 去重 → 输出。

    单遍读取：边读边解析边分组，不存储全部原始行到内存。
    """
    import os
    logger.info(f"开始处理: {log_file}")

    # 1. 加载异常标签
    logger.info("加载异常标签...")
    labels = load_anomaly_labels(label_file)
    logger.info(f"已加载 {len(labels)} 个标签 (异常: {sum(labels.values())})")

    # 2. 初始化 Drain3 解析器
    parser = DrainParser(sim_th=0.4, depth=4, max_children=100)
    parser._ensure_miner()

    # 3. 单遍扫描：逐行读取 → 提取 blk_id → Drain3 解析 → 分组
    logger.info("逐行解析并分组...")
    blk_groups: dict[str, list[str]] = defaultdict(list)
    total_lines = 0
    unknown_blk_count = 0
    file_size = os.path.getsize(log_file)
    bytes_read = 0

    with open(log_file, 'r', encoding='utf-8') as f:
        for line in f:
            total_lines += 1
            stripped = line.rstrip('\n\r')
            bytes_read += len(line.encode('utf-8'))

            blk_id = extract_block_id(stripped)
            if not blk_id:
                unknown_blk_count += 1
                continue

            # 统一使用 DrainParser._process_line 进行解析
            result = parser._process_line(stripped)
            template = result['Template']
            blk_groups[blk_id].append(template)

            if total_lines % 100000 == 0:
                pct = bytes_read / file_size * 100 if file_size else 0
                logger.info(f"  解析进度: {total_lines} 行, {len(blk_groups)} block, {pct:.0f}%")

    n_templates = len(parser._miner.drain.clusters)
    logger.info(f"解析完成: {total_lines} 行, {len(blk_groups)} block, "
                f"{unknown_blk_count} 行无 block_id, {n_templates} 个模板")

    # 4. 分离异常/正常，正常分组去重
    logger.info("去重处理...")
    anomaly_blks: set[str] = set()
    normal_groups: dict[tuple, list[str]] = defaultdict(list)
    unknown_label_count = 0

    for blk_id, templates in blk_groups.items():
        is_anomaly = labels.get(blk_id)

        if is_anomaly is None:
            unknown_label_count += 1
            is_anomaly = False

        if is_anomaly:
            anomaly_blks.add(blk_id)
        else:
            key = (tuple(templates), len(templates))
            normal_groups[key].append(blk_id)

    if unknown_label_count > 0:
        logger.warning(f"{unknown_label_count} 个 block 不在标签文件中，已按正常数据处理")

    dup_normal_count = sum(len(ids) for ids in normal_groups.values())
    unique_normal_count = len(normal_groups)
    logger.info(f"异常 block: {len(anomaly_blks)}")
    logger.info(f"正常 block: {dup_normal_count} (去重前) → {unique_normal_count} (去重后)")
    logger.info(f"去除重复正常 block: {dup_normal_count - unique_normal_count}")

    # 5. 构建保留集合
    keep_blks = set(anomaly_blks)
    for blk_ids_list in normal_groups.values():
        keep_blks.add(blk_ids_list[0])

    logger.info(f"最终保留 block: {len(keep_blks)}")

    # 6. 写入输出文件
    logger.info(f"写入输出文件: {output_file}")

    with open(log_file, 'r', encoding='utf-8') as in_f, \
         open(output_file, 'w', encoding='utf-8') as out_f:

        written_lines = 0
        total_out = 0
        for line in in_f:
            total_out += 1
            blk_id = extract_block_id(line)
            if blk_id and blk_id in keep_blks:
                out_f.write(line)
                written_lines += 1

            if total_out % 100000 == 0:
                logger.info(f"  写入进度: {total_out} 行, 保留 {written_lines} 行")

    logger.info(f"处理完成!")
    logger.info(f"  输入: {total_lines} 行, {len(blk_groups)} 个 block")
    logger.info(f"  输出: {written_lines} 行, {len(keep_blks)} 个 block")
    logger.info(f"  输出文件: {output_file}")


def main():
    base_dir = Path(__file__).parent.parent
    log_file = base_dir / "日志数据集" / "HDFS.log"
    label_file = base_dir / "日志数据集" / "preprocessed" / "anomaly_label.csv"

    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = base_dir / "日志数据集" / f"HDFS_processed_{timestamp}.log"

    process_log_file(str(log_file), str(label_file), str(output_file))


if __name__ == "__main__":
    main()
