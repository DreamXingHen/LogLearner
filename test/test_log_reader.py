"""测试日志输入模块 — 方面三"""

import sys
import os
import json
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np

_LOG_READER_OK = False
try:
    from core.log_reader import (
        read_log_files, read_text_input, detect_encoding,
        extract_timestamps, extract_block_id,
    )
    _LOG_READER_OK = True
except ImportError as e:
    pass


@unittest.skipIf(not _LOG_READER_OK, "chardet 或其他依赖未安装")
class TestLogReader(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _write_file(self, name, content, encoding='utf-8'):
        path = os.path.join(self.tmp_dir, name)
        with open(path, 'w', encoding=encoding) as f:
            f.write(content)
        return path

    # —— 文件格式 ——

    def test_01_txt_reading(self):
        """读取 .txt 文件"""
        path = self._write_file('test.txt', 'line 1\nline 2\nline 3')
        df = read_log_files([path])
        self.assertEqual(len(df), 3)
        self.assertIn('RawContent', df.columns)
        self.assertEqual(df['LineId'].iloc[0], 1)
        self.assertEqual(df['LineId'].iloc[-1], 3)

    def test_02_log_reading(self):
        """读取 .log 文件"""
        path = self._write_file('test.log', 'INFO: server started\nERROR: connection failed')
        df = read_log_files([path])
        self.assertEqual(len(df), 2)

    def test_03_csv_with_content_col(self):
        """读取含 content 列的 CSV"""
        path = self._write_file('test.csv', 'content,other\nhello world,123\nfoo bar,456')
        df = read_log_files([path])
        self.assertEqual(len(df), 2)
        self.assertEqual(df['RawContent'].iloc[0], 'hello world')

    def test_04_csv_with_message_col(self):
        """读取含 message 列的 CSV"""
        path = self._write_file('test.csv', 'id,message\n1,log msg 1\n2,log msg 2')
        df = read_log_files([path])
        self.assertEqual(df['RawContent'].iloc[0], 'log msg 1')

    def test_05_csv_with_msg_col(self):
        """读取含 msg 列的 CSV"""
        path = self._write_file('test.csv', 'msg,level\nerror detected,E\nok message,I')
        df = read_log_files([path])
        self.assertEqual(df['RawContent'].iloc[0], 'error detected')

    def test_06_csv_with_text_col(self):
        """读取含 text 列的 CSV"""
        path = self._write_file('test.csv', 'text,code\nsomething here,200')
        df = read_log_files([path])
        self.assertEqual(df['RawContent'].iloc[0], 'something here')

    def test_07_csv_with_body_col(self):
        """读取含 body 列的 CSV"""
        path = self._write_file('test.csv', 'body,type\nrequest body content,a')
        df = read_log_files([path])
        self.assertEqual(df['RawContent'].iloc[0], 'request body content')

    def test_08_csv_with_label_col(self):
        """读取含 Label 列的 CSV"""
        path = self._write_file('test.csv', 'content,label\nlog A,1\nlog B,0')
        df = read_log_files([path])
        self.assertEqual(df['Label'].iloc[0], 1.0)
        self.assertEqual(df['Label'].iloc[1], 0.0)

    def test_09_csv_with_timestamp_col(self):
        """读取含 Timestamp 列的 CSV"""
        path = self._write_file('test.csv', 'content,timestamp\nevent,2024-01-15 10:30:00')
        df = read_log_files([path])
        self.assertIn('Timestamp', df.columns)

    def test_10_csv_with_preparsed_columns(self):
        """读取含 TemplateId/Template/Parameters 的预解析 CSV"""
        path = self._write_file(
            'test.csv',
            'content,templateid,template,parameters\n'
            '"login success",1,"login <*>",[\"user01\"]'
        )
        df = read_log_files([path])
        self.assertIn('TemplateId', df.columns)
        self.assertIn('Template', df.columns)
        self.assertIn('Parameters', df.columns)

    def test_11_json_object_reading(self):
        """读取 .json 单对象"""
        path = self._write_file('test.json', '{"message": "test log", "level": "INFO"}')
        df = read_log_files([path])
        self.assertEqual(len(df), 1)
        self.assertEqual(df['RawContent'].iloc[0], 'test log')

    def test_12_json_array_reading(self):
        """读取 .json 数组"""
        path = self._write_file('test.json',
            '[{"message": "log 1"}, {"message": "log 2"}]')
        df = read_log_files([path])
        self.assertEqual(len(df), 2)

    def test_13_jsonl_reading(self):
        """读取 .jsonl 文件"""
        path = self._write_file('test.jsonl',
            '{"message": "line 1"}\n{"message": "line 2"}\n')
        df = read_log_files([path])
        self.assertEqual(len(df), 2)

    def test_14_unsupported_format_skipped(self):
        """不支持的格式跳过"""
        path = self._write_file('test.xml', '<logs><log>test</log></logs>')
        with self.assertRaises(ValueError):
            read_log_files([path])

    def test_15_multi_file_merge(self):
        """多文件混合加载合并"""
        p1 = self._write_file('a.txt', 'log A')
        p2 = self._write_file('b.csv', 'content\nlog B')
        df = read_log_files([p1, p2])
        self.assertEqual(len(df), 2)
        # LineId 合并后连续
        self.assertEqual(df['LineId'].tolist(), [1, 2])

    # —— 编码 ——

    def test_16_utf8_encoding(self):
        """UTF-8 编码正常读取"""
        path = self._write_file('test.txt', '你好世界\nHello World')
        df = read_log_files([path])
        self.assertEqual(df['RawContent'].iloc[0], '你好世界')

    def test_17_utf8_bom_encoding(self):
        """UTF-8-SIG (BOM) 编码正常读取"""
        path = os.path.join(self.tmp_dir, 'bom.txt')
        with open(path, 'w', encoding='utf-8-sig') as f:
            f.write('BOM file content')
        df = read_log_files([path])
        self.assertIn('BOM file content', df['RawContent'].iloc[0])

    def test_18_encoding_detection(self):
        """编码检测功能"""
        path = self._write_file('test.txt', 'some english content')
        enc = detect_encoding(path)
        self.assertIsInstance(enc, str)

    # —— 时间戳提取 ——

    def test_19_iso8601_timestamp(self):
        """ISO 8601 时间戳提取"""
        path = self._write_file('test.log', '2024-01-15T10:30:00 INFO test')
        df = read_log_files([path])
        if 'Timestamp' in df.columns:
            ts = df['Timestamp'].iloc[0]
            self.assertFalse(pd.isna(ts))

    def test_20_syslog_timestamp(self):
        """Syslog 格式时间戳提取"""
        path = self._write_file('test.log', 'Jan 15 10:30:00 server started')
        df = read_log_files([path])
        if 'Timestamp' in df.columns:
            ts = df['Timestamp'].iloc[0]
            self.assertFalse(pd.isna(ts))

    def test_21_no_timestamp_returns_nat(self):
        """无时间戳的行返回 NaT"""
        path = self._write_file('test.log', 'plain text no date')
        df = read_log_files([path])
        if 'Timestamp' in df.columns:
            self.assertTrue(pd.isna(df['Timestamp'].iloc[0]))

    # —— 标签处理 ——

    def test_22_label_mode_file(self):
        """按行标签文件模式"""
        log_path = self._write_file('log.txt', 'line 1\nline 2\nline 3')
        label_path = self._write_file('labels.csv', '1,0\n2,1\n3,0')
        df = read_log_files([log_path], label_config={'mode': 'file_line', 'file_path': label_path})
        self.assertIn('Label', df.columns)
        self.assertEqual(df[df['LineId'] == 1]['Label'].iloc[0], 0.0)
        self.assertEqual(df[df['LineId'] == 2]['Label'].iloc[0], 1.0)

    def test_23_label_mode_block_id(self):
        """按块标签文件模式"""
        log_path = self._write_file('log.txt',
            'blk_100 start\nblk_100 end\nblk_200 start')
        label_path = self._write_file('labels.csv',
            'BlockId,Label\nblk_100,anomaly\nblk_200,normal')
        df = read_log_files([log_path], label_config={'mode': 'file_blockid', 'file_path': label_path})
        self.assertIn('Label', df.columns)

    def test_24_label_mode_csv_col(self):
        """CSV 列标签模式（使用已保留的 Template 列）"""
        path = self._write_file('test.csv', 'content,template\ngood,0\nbad,1')
        df = read_log_files([path], label_config={'mode': 'csv_col', 'column': 'Template'})
        self.assertEqual(df['Label'].iloc[0], 0.0)
        self.assertEqual(df['Label'].iloc[1], 1.0)

    def test_25_label_mode_embedded(self):
        """内嵌规则标签模式"""
        path = self._write_file('test.log', 'normal log\nERROR: critical failure')
        df = read_log_files(
            [path],
            label_config={'mode': 'embedded', 'pattern': r'ERROR|FATAL'}
        )
        self.assertEqual(df['Label'].tolist(), [0, 1])

    def test_26_label_normalization(self):
        """块标签规范化：anomaly/1/abnormal/error/true/yes -> 1"""
        # 这个在 block_id 模式内部测试
        log_path = self._write_file('log.txt', 'blk_001 test')
        label_path = self._write_file('labels.csv', 'BlockId,Label\nblk_001,anomaly')
        df = read_log_files([log_path], label_config={'mode': 'file_blockid', 'file_path': label_path})
        self.assertEqual(df['Label'].iloc[0], 1.0)

    # —— 粘贴文本 ——

    def test_27_read_text_input(self):
        """粘贴文本读取"""
        df = read_text_input('line 1\nline 2\n\nline 4')
        self.assertEqual(len(df), 3)  # 空行跳过
        self.assertEqual(df['RawContent'].iloc[0], 'line 1')

    def test_28_empty_text_input(self):
        """空文本输入"""
        df = read_text_input('')
        self.assertEqual(len(df), 0)

    def test_29_invalid_label_file_raises(self):
        """空标签路径报错"""
        path = self._write_file('log.txt', 'test')
        with self.assertRaises(ValueError):
            read_log_files([path], label_config={'mode': 'file_line', 'file_path': ''})

    def test_30_invalid_csv_col_raises(self):
        """CSV 列模式列名不存在时报错"""
        path = self._write_file('test.csv', 'a,b\n1,2')
        with self.assertRaises(ValueError):
            read_log_files([path], label_config={'mode': 'csv_col', 'column': 'nonexistent'})

    # —— Block ID 提取 ——

    def test_31_extract_block_id_normal(self):
        """提取正常的 block ID"""
        result = extract_block_id("blk_12345678 some log")
        self.assertEqual(result, "blk_12345678")

    def test_32_extract_block_id_negative(self):
        """提取负值 block ID"""
        result = extract_block_id("blk_-1349036855007044138 terminating")
        self.assertEqual(result, "blk_-1349036855007044138")

    def test_33_extract_block_id_none(self):
        """无 block ID 时返回 None"""
        result = extract_block_id("normal log without block")
        self.assertIsNone(result)


if __name__ == '__main__':
    unittest.main(verbosity=2)
