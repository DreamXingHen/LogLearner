"""多格式日志读取与标签处理。"""

import os
import re
import json
import ast
import logging
from pathlib import Path

import chardet
import pandas as pd

logger = logging.getLogger(__name__)

_TIMESTAMP_PATTERNS = [
    # ISO 8601: 2024-01-15T10:30:00 or 2024-01-15 10:30:00.123
    re.compile(r'(\d{4}[-/]\d{1,2}[-/]\d{1,2}[T ]\d{1,2}:\d{2}:\d{2}(?:[.,]\d{3,})?(?:Z|[+-]\d{2}:?\d{2})?)'),
    # syslog: Jan 15 10:30:00
    re.compile(r'([A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})'),
]

CONTENT_KEYS_PRIORITY = ['message', 'content', 'log', 'msg', 'text', 'body']


def detect_encoding(file_path: str, sample_size: int = 102400) -> str:
    """检测文件编码。"""
    with open(file_path, 'rb') as f:
        raw = f.read(sample_size)
    result = chardet.detect(raw)
    if result['confidence'] and result['confidence'] >= 0.5:
        return result['encoding']
    return 'utf-8'


def _read_txt(file_path: str) -> pd.DataFrame:
    """读取纯文本日志（.txt, .log）。"""
    encoding = detect_encoding(file_path)
    lines = []
    with open(file_path, 'r', encoding=encoding, errors='replace') as f:
        for i, line in enumerate(f, 1):
            stripped = line.rstrip('\n\r')
            if stripped:
                lines.append({'LineId': i, 'RawContent': stripped})
    return pd.DataFrame(lines)


def _read_csv(file_path: str) -> pd.DataFrame:
    """读取 CSV 日志。智能寻找日志内容列。"""
    encoding = detect_encoding(file_path)
    dtype_hints = {
        'Template': str, 'Parameters': str, 'GroupId': str,
        'RawContent': str, 'Content': str,
    }
    df = pd.read_csv(file_path, encoding=encoding, dtype=dtype_hints)
    # 智能寻找内容列
    content_col = None
    for col in df.columns:
        if col.lower() in ('content', 'message', 'log', 'msg', 'text', 'body', 'rawcontent', 'raw_content'):
            content_col = col
            break
    if content_col is None:
        # 取第一个字符串列
        for col in df.columns:
            if df[col].dtype == object:
                content_col = col
                break
    if content_col is None:
        raise ValueError("CSV 文件中未找到可用的日志内容列")
    result = pd.DataFrame({
        'LineId': range(1, len(df) + 1),
        'RawContent': df[content_col].astype(str),
    })
    # 保留其他有用的列
    for col in df.columns:
        col_lower = col.lower()
        if col_lower == 'label':
            result['Label'] = pd.to_numeric(df[col], errors='coerce')
        elif col_lower in ('timestamp', 'time', 'datetime', 'date'):
            result['Timestamp'] = pd.to_datetime(df[col], errors='coerce')
        elif col_lower == 'templateid':
            result['TemplateId'] = pd.to_numeric(df[col], errors='coerce')
        elif col_lower == 'template':
            result['Template'] = df[col].astype(str)
        elif col_lower == 'groupid':
            result['GroupId'] = df[col].astype(str)
        elif col_lower == 'parameters':
            # 尝试反序列化为列表
            def parse_params(s):
                if pd.isna(s):
                    return []
                try:
                    return ast.literal_eval(s)
                except (SyntaxError, ValueError):
                    return []
            result['Parameters'] = df[col].apply(parse_params).tolist()
    return result


def _read_json(file_path: str) -> pd.DataFrame:
    """读取 JSON 日志。"""
    encoding = detect_encoding(file_path)
    with open(file_path, 'r', encoding=encoding, errors='replace') as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError:
            f.seek(0)
            data = [json.loads(line) for line in f if line.strip()]
    if isinstance(data, dict):
        data = [data]
    lines = []
    for i, item in enumerate(data, 1):
        content = ''
        if isinstance(item, dict):
            for key in CONTENT_KEYS_PRIORITY:
                if key in item:
                    content = str(item[key])
                    break
            if not content:
                content = str(item)
        else:
            content = str(item)
        lines.append({'LineId': i, 'RawContent': content})
    return pd.DataFrame(lines)


def _read_jsonl(file_path: str) -> pd.DataFrame:
    """读取 JSONL 日志。"""
    encoding = detect_encoding(file_path)
    lines = []
    with open(file_path, 'r', encoding=encoding, errors='replace') as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                content = ''
                if isinstance(item, dict):
                    for key in CONTENT_KEYS_PRIORITY:
                        if key in item:
                            content = str(item[key])
                            break
                    if not content:
                        content = str(item)
                else:
                    content = str(item)
                lines.append({'LineId': i, 'RawContent': content})
            except json.JSONDecodeError:
                lines.append({'LineId': i, 'RawContent': line})
    return pd.DataFrame(lines)


def extract_block_id(log_line: str) -> str | None:
    """从日志行中提取 block ID (如 blk_-1608999687919862906)。"""
    import re
    match = re.search(r'(blk_-?\d+)', str(log_line))
    return match.group(1) if match else None


def extract_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """从 RawContent 提取时间戳。"""
    timestamps = []
    for raw in df['RawContent']:
        ts = None
        for pat in _TIMESTAMP_PATTERNS:
            m = pat.search(str(raw))
            if m:
                try:
                    ts = pd.to_datetime(m.group(1))
                except Exception:
                    pass
                break
        timestamps.append(ts)
    df['Timestamp'] = timestamps
    return df


def read_log_files(file_paths: list[str], label_config: dict | None = None) -> pd.DataFrame:
    """
    读取日志文件，返回统一格式的 DataFrame。

    Parameters
    ----------
    file_paths : list[str]
        文件路径列表。
    label_config : dict | None
        标签配置，包含 'mode' 和对应参数。

    Returns
    -------
    pd.DataFrame
        包含列: LineId, RawContent, Timestamp(可选), Label(可选)
    """
    all_dfs = []
    for fp in file_paths:
        ext = Path(fp).suffix.lower()
        if ext in ('.txt', '.log'):
            df = _read_txt(fp)
        elif ext == '.csv':
            df = _read_csv(fp)
        elif ext == '.json':
            df = _read_json(fp)
        elif ext == '.jsonl':
            df = _read_jsonl(fp)
        else:
            logger.warning(f"不支持的文件格式: {ext}")
            continue
        all_dfs.append(df)

    if not all_dfs:
        raise ValueError("没有成功读取任何文件")

    result = pd.concat(all_dfs, ignore_index=True)
    result['LineId'] = range(1, len(result) + 1)

    # 有 TemplateId 说明已 Drain 解析过，无需提取时间戳
    if 'Timestamp' not in result.columns and 'TemplateId' not in result.columns:
        result = extract_timestamps(result)

    # 标签处理
    if label_config and label_config.get('mode') != 'none':
        mode = label_config['mode']
        if mode == 'file_line':
            label_fp = label_config.get('file_path', '').strip()
            if not label_fp:
                raise ValueError("请选择标签文件路径")
            label_df = pd.read_csv(label_fp, header=None, names=['LineId', 'Label'])
            if label_df['LineId'].isna().any():
                bad_count = label_df['LineId'].isna().sum()
                logger.warning(f"标签文件中有 {bad_count} 行 LineId 无效（可能是 header 行），已跳过")
                label_df = label_df.dropna(subset=['LineId'])
                label_df['LineId'] = label_df['LineId'].astype(int)
            label_df['Label'] = pd.to_numeric(label_df['Label'], errors='coerce')
            result = result.merge(label_df, on='LineId', how='left')
            if result['Label'].notna().sum() == 0:
                logger.warning("标签合并后无匹配行，请检查标签文件 LineId 是否与日志 LineId 对应")
        elif mode == 'file_blockid':
            label_fp = label_config.get('file_path', '').strip()
            if not label_fp:
                raise ValueError("请选择标签文件路径")
            label_df = pd.read_csv(label_fp)
            label_df.columns = [c.strip() for c in label_df.columns]
            blk_col = None
            for c in label_df.columns:
                if 'block' in c.lower() or 'blk' in c.lower():
                    blk_col = c
                    break
            label_col = None
            for c in label_df.columns:
                if 'label' in c.lower():
                    label_col = c
                    break
            if blk_col is None or label_col is None:
                raise ValueError(f"标签文件必须包含 BlockId 和 Label 列，当前列: {list(label_df.columns)}")
            def _normalize_label(x):
                s = str(x).strip().lower()
                if s in ('anomaly', '1', 'abnormal', 'error', 'true', 'yes'):
                    return 1
                return 0
            label_df['Label'] = label_df[label_col].apply(_normalize_label)
            result['BlockId'] = result['RawContent'].apply(extract_block_id)
            result = result.merge(label_df[[blk_col, 'Label']], 
                                  left_on='BlockId', right_on=blk_col, how='left')
            result = result.drop(columns=['BlockId', blk_col], errors='ignore')
        elif mode == 'csv_col':
            col_name = label_config.get('column', '')
            if not col_name:
                raise ValueError("CSV列模式需要指定列名")
            if col_name not in result.columns:
                raise ValueError(f"CSV中不存在列 '{col_name}'，可用列: {list(result.columns)}")
            result['Label'] = pd.to_numeric(result[col_name], errors='coerce')
        elif mode == 'embedded':
            pattern = label_config.get('pattern', '').strip()
            if not pattern:
                raise ValueError("内嵌规则模式需要输入正则表达式")
            result['Label'] = result['RawContent'].apply(
                lambda x: 1 if re.search(pattern, str(x)) else 0
            )

    return result


def read_text_input(text: str) -> pd.DataFrame:
    """从粘贴文本创建 DataFrame。"""
    lines = [l for l in text.split('\n') if l.strip()]
    df = pd.DataFrame({
        'LineId': range(1, len(lines) + 1),
        'RawContent': lines,
    })
    df = extract_timestamps(df)
    return df
