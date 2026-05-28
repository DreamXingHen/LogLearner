"""Drain3 日志模板解析封装。"""

import json
import os

import logging

import pandas as pd

logger = logging.getLogger(__name__)


class DrainParser:
    """Drain3 封装，提供简单的解析接口。"""

    def __init__(self, sim_th: float = 0.4, depth: int = 4, max_children: int = 100):
        self.sim_th = sim_th
        self.depth = depth
        self.max_children = max_children
        self._miner = None

    def _ensure_miner(self):
        if self._miner is not None:
            return
        from drain3 import TemplateMiner
        from drain3.template_miner_config import TemplateMinerConfig

        config = TemplateMinerConfig()
        config.drain_sim_th = self.sim_th
        config.drain_depth = self.depth
        config.drain_max_children = self.max_children
        
        # 添加 masking 规则，让 Drain3 更好地识别变量部分
        # 参考 Drain3 的默认配置和 logpai 的做法
        try:
            from drain3.masking import MaskingInstruction
            # 顺序重要：特定模式在前，通用模式在后，避免重叠匹配
            config.masking_instructions = [
                MaskingInstruction(pattern=r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", mask_with="*"),
                MaskingInstruction(pattern=r"\b0x[0-9a-fA-F]+\b", mask_with="*"),
                MaskingInstruction(pattern=r"/\S+", mask_with="*"),
                MaskingInstruction(pattern=r"blk_[-\w]+", mask_with="*"),
                MaskingInstruction(pattern=r"\b\d+\b", mask_with="*"),
            ]
            logger.info("已加载 Drain3 masking 规则")
        except ImportError:
            logger.warning("Drain3 MaskingInstruction 不可用，使用基础解析模式")
        
        self._miner = TemplateMiner(config=config)

    def pre_check(self, lines: list[str], sample_size: int = 100) -> dict:
        """预解析验证：取前 N 行测试模板质量。"""
        from drain3 import TemplateMiner
        from drain3.template_miner_config import TemplateMinerConfig

        config = TemplateMinerConfig()
        config.drain_sim_th = self.sim_th
        config.drain_depth = self.depth
        config.drain_max_children = self.max_children
        
        # 同样添加 masking 规则
        try:
            from drain3.masking import MaskingInstruction
            config.masking_instructions = [
                MaskingInstruction(pattern=r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", mask_with="*"),
                MaskingInstruction(pattern=r"\b0x[0-9a-fA-F]+\b", mask_with="*"),
                MaskingInstruction(pattern=r"/\S+", mask_with="*"),
                MaskingInstruction(pattern=r"blk_[-\w]+", mask_with="*"),
                MaskingInstruction(pattern=r"\b\d+\b", mask_with="*"),
            ]
        except ImportError:
            pass
        
        test_miner = TemplateMiner(config=config)

        total = min(sample_size, len(lines))
        variable_count = 0
        for i in range(total):
            try:
                result = test_miner.add_log_message(lines[i])
                if isinstance(result, dict):
                    template = result.get('template_mined', '')
                else:
                    template = result.get_template()
                if '<*>' in template:
                    variable_count += 1
            except Exception as e:
                logger.warning(f"预解析第 {i+1} 行出错: {e}")

        ratio = variable_count / total if total > 0 else 0
        clusters = len(test_miner.drain.clusters)
        return {
            'sample_size': total,
            'variable_ratio': ratio,
            'cluster_count': clusters,
            'is_good': ratio > 0.1 and clusters >= 2,
        }

    def _process_line(self, line_str: str) -> dict:
        """处理单行日志，返回 {TemplateId, Template, Parameters}。"""
        result = self._miner.add_log_message(line_str)
        if isinstance(result, dict):
            template = result.get('template_mined', '')
            cluster_id = result.get('cluster_id', -1)
        else:
            template = result.get_template()
            cluster_id = result.cluster_id
        # 使用 Drain3 内置的参数提取，与 masking 规则紧密集成
        # exact_matching=True: 用 MaskingInstruction 的原始正则精确匹配，
        # 且 mask_name="*" 会触发 L278 兜底 .+?，确保不丢失参数
        extracted = self._miner.extract_parameters(template, line_str, exact_matching=True)
        params = [p.value for p in extracted] if extracted is not None else []
        return {'TemplateId': cluster_id, 'Template': template, 'Parameters': params}

    def parse(self, lines: list[str], progress_callback=None) -> pd.DataFrame:
        """解析日志行列表，返回包含 TemplateId, Template, Parameters 的 DataFrame。"""
        self._miner = None
        self._ensure_miner()
        logger.info(f"Drain Miner 已初始化 | sim_th={self.sim_th}, depth={self.depth}, max_children={self.max_children}")
        records = []
        for i, line in enumerate(lines):
            try:
                records.append(self._process_line(str(line)))
            except Exception as e:
                logger.error(f"解析第 {i+1} 行时出错: {str(line)[:100]}... 错误: {e}")
                records.append({'TemplateId': -1, 'Template': '', 'Parameters': []})
            if progress_callback and i % 500 == 0:
                progress_callback(i + 1, len(lines))
                if hasattr(progress_callback, '__self__') and hasattr(progress_callback.__self__, 'should_cancel'):
                    if progress_callback.__self__.should_cancel:
                        return None

        if progress_callback:
            progress_callback(len(lines), len(lines))
        return pd.DataFrame(records)

    def parse_file(self, file_path: str, progress_callback=None) -> pd.DataFrame:
        """逐行读取并解析日志文件，避免一次性加载全部行到内存。

        适用于大文件（如 HDFS 完整数据集）。
        返回与 parse() 相同格式的 DataFrame。
        progress_callback 接收 (lines_processed, None) — total 传 None 表示未知。
        """
        from core.log_reader import detect_encoding

        file_size = os.path.getsize(file_path)
        encoding = detect_encoding(file_path)
        logger.info(f"Drain3 逐行解析文件 | 大小: {file_size / 1024**2:.1f} MB, 编码: {encoding}")
        self._miner = None
        self._ensure_miner()

        records = []
        with open(file_path, 'r', encoding=encoding, errors='replace') as f:
            for i, line in enumerate(f):
                stripped = line.rstrip('\n\r')
                if not stripped:
                    continue
                try:
                    records.append(self._process_line(stripped))
                except Exception as e:
                    logger.error(f"解析第 {i+1} 行时出错: {stripped[:100]}... 错误: {e}")
                    records.append({'TemplateId': -1, 'Template': '', 'Parameters': []})
                if progress_callback and i % 5000 == 0:
                    progress_callback(i + 1, None)

        if progress_callback:
            progress_callback(len(records), len(records))
        logger.info(f"Drain3 解析完成: {len(records)} 行, "
                    f"{len(self._miner.drain.clusters)} 个模板")
        return pd.DataFrame(records)

    def save_model(self, dir_path: str):
        """保存 Drain 模型和配置元数据。"""
        self._ensure_miner()
        os.makedirs(dir_path, exist_ok=True)
        # 保存模型
        model_path = os.path.join(dir_path, 'drain_model.bin')
        with open(model_path, 'wb') as f:
            f.write(self._miner.save_state())

        # 保存配置元数据
        config_path = os.path.join(dir_path, 'drain_config.json')
        config_data = {
            'sim_th': self.sim_th,
            'depth': self.depth,
            'max_children': self.max_children,
            'cluster_count': len(self._miner.drain.clusters),
        }
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config_data, f, ensure_ascii=False, indent=2)

    def load_model(self, dir_path: str, check_config: bool = True) -> dict:
        """加载 Drain 模型。"""
        config_path = os.path.join(dir_path, 'drain_config.json')
        if check_config and os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                saved_config = json.load(f)
            if (abs(saved_config['sim_th'] - self.sim_th) > 0.001 or
                    saved_config['depth'] != self.depth or
                    saved_config['max_children'] != self.max_children):
                raise ValueError(
                    f"Drain 配置不匹配: 保存={saved_config}, 当前=(sim_th={self.sim_th}, "
                    f"depth={self.depth}, max_children={self.max_children})"
                )

        self._ensure_miner()
        model_path = os.path.join(dir_path, 'drain_model.bin')
        with open(model_path, 'rb') as f:
            self._miner.load_state(f.read())

        return {'cluster_count': len(self._miner.drain.clusters)}
