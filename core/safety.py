"""安全与原子化文件操作。"""

import os
import logging

logger = logging.getLogger(__name__)


def atomic_save(data, target_path: str, save_func):
    """
    原子化保存：先写临时文件，再重命名。

    Parameters
    ----------
    data : 待保存数据。
    target_path : str
        目标文件路径。
    save_func : callable
        (data, path) -> None 的保存函数。
    """
    tmp_path = target_path + '.tmp'
    try:
        save_func(data, tmp_path)
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def cleanup_tmp_files(dir_path: str):
    """清理目录下所有 .tmp 文件。"""
    if not os.path.isdir(dir_path):
        return
    for fname in os.listdir(dir_path):
        if fname.endswith('.tmp'):
            try:
                os.remove(os.path.join(dir_path, fname))
                logger.info(f"清理临时文件: {fname}")
            except OSError:
                pass
