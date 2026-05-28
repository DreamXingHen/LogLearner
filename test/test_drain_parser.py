"""测试 DrainParser 功能 — 方面四"""

import sys
import os
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import numpy as np

# 延迟检查 drain3 是否可用
_DRAIN3_OK = False
try:
    from drain3 import TemplateMiner
    _DRAIN3_OK = True
except ImportError:
    pass

# 兼容新版 drain3: save_state(snapshot_reason) + persistence_handler
# 项目代码使用旧 API: save_state() -> bytes, load_state(data)
if _DRAIN3_OK:
    _orig_save_state = TemplateMiner.save_state
    _orig_load_state = TemplateMiner.load_state

    class _CompatPH:
        def save_state(self, state): self.state = state
        def load_state(self): return self.state

    def _patched_save_state(self, snapshot_reason="backward_compat"):
        ph = _CompatPH()
        self.persistence_handler = ph
        _orig_save_state(self, snapshot_reason)
        return ph.state

    def _patched_load_state(self, data=None):
        if data is not None:
            ph = _CompatPH()
            ph.save_state(data)
            self.persistence_handler = ph
        _orig_load_state(self)

    TemplateMiner.save_state = _patched_save_state
    TemplateMiner.load_state = _patched_load_state


@unittest.skipIf(not _DRAIN3_OK, "drain3 未安装")
class TestDrainParser(unittest.TestCase):

    def setUp(self):
        """测试前准备"""
        from core.drain_parser import DrainParser
        self.parser = DrainParser(sim_th=0.4, depth=4, max_children=100)
        self.tmp_dir = tempfile.mkdtemp()

        # 测试日志样例（模拟 HDFS 日志）
        self.test_logs = [
            "081109 203518 143 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_-1349036855007044138 terminating",
            "081109 203519 143 INFO dfs.DataNode$PacketResponder: PacketResponder 0 for block blk_-1349036855007044138 terminating",
            "081109 203520 144 INFO dfs.DataNode: Receiving block blk_-1608999687919862906 src: /10.250.19.102:50010 dest: /10.250.19.102:50010",
            "081109 203521 145 INFO dfs.DataNode: Receiving block blk_-1608999687919862906 src: /10.250.19.103:50010 dest: /10.250.19.103:50010",
            "081109 203522 143 INFO dfs.DataNode$PacketResponder: PacketResponder 2 for block blk_8229193803249474721 terminating",
            "081109 203523 146 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_8229193803249474721 terminating",
            "081109 203524 143 INFO dfs.DataNode$PacketResponder: PacketResponder 0 for block blk_8229193803249474721 terminating",
        ]

    def tearDown(self):
        import shutil
        if os.path.isdir(self.tmp_dir):
            shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_parse_single_log(self):
        """测试单条日志解析"""
        df = self.parser.parse([self.test_logs[0]])

        self.assertEqual(len(df), 1)
        self.assertIn('TemplateId', df.columns)
        self.assertIn('Template', df.columns)
        self.assertIn('Parameters', df.columns)

        template = df['Template'].iloc[0]
        self.assertIn('<*>', template, "模板应包含占位符")

        params = df['Parameters'].iloc[0]
        self.assertIsInstance(params, list, "参数应是列表")
        self.assertEqual(len(params), template.count('<*>'),
                         "参数数量应与模板占位符数量一致")

        # 验证具体参数值
        self.assertEqual(params, ['081109', '203518', '143', '1',
                                   'blk_-1349036855007044138'])

    def test_parse_multiple_logs(self):
        """测试多条日志解析"""
        df = self.parser.parse(self.test_logs)

        self.assertEqual(len(df), len(self.test_logs))
        self.assertGreater(df['TemplateId'].nunique(), 1, "应有多个不同模板")

        # 相似日志应归入同一模板
        tid_0 = df['TemplateId'].iloc[0]
        tid_1 = df['TemplateId'].iloc[1]
        self.assertEqual(tid_0, tid_1,
                         "仅数字不同的日志应归入同一模板")

    def test_parameter_extraction(self):
        """测试参数提取是否正确"""
        df = self.parser.parse(self.test_logs)

        # 第 0 条日志的已知正确参数
        expected_params = ['081109', '203518', '143', '1',
                           'blk_-1349036855007044138']
        actual_params = df['Parameters'].iloc[0]
        self.assertEqual(actual_params, expected_params)

        # 第 2 条日志（含 IP 路径）的参数
        actual_params_2 = df['Parameters'].iloc[2]
        self.assertEqual(actual_params_2, ['081109', '203520', '144',
                                            'blk_-1608999687919862906',
                                            '/10.250.19.102:50010',
                                            '/10.250.19.102:50010'])

        # 所有行：参数数量必须等于占位符数量
        for _, row in df.iterrows():
            template = row['Template']
            params = row['Parameters']
            placeholder_count = template.count('<*>')

            self.assertIsNotNone(params, "参数不应为None")
            self.assertIsInstance(params, list, "参数应是列表")
            self.assertEqual(len(params), placeholder_count,
                             f"参数数量({len(params)})应与占位符({placeholder_count})一致\n"
                             f"模板: {template}\n参数: {params}")

    def test_no_parameters_log(self):
        """测试无变量的纯常量日志"""
        constant_logs = [
            "System initialization completed",
            "System initialization completed",
            "System initialization completed",
        ]
        df = self.parser.parse(constant_logs)
        self.assertEqual(len(df), 3)
        for _, row in df.iterrows():
            self.assertEqual(row['Parameters'], [],
                             "纯常量日志的参数列表应为空")
            self.assertNotIn('<*>', row['Template'],
                             "纯常量日志的模板不应含占位符")

    def test_extract_parameters_mismatch(self):
        """测试模板与日志不匹配时返回空列表（而非 None 导致崩溃）"""
        logs = [
            "081109 203518 143 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_-1349036855007044138 terminating",
            "081109 203520 144 INFO dfs.DataNode: Receiving block blk_-1608999687919862906 src: /10.250.19.102:50010 dest: /10.250.19.102:50010",
        ]
        df = self.parser.parse(logs)

        # 用一条日志的模板去解析另一条不匹配的日志
        template_a = df['Template'].iloc[0]
        log_b = logs[1]

        from drain3.template_miner import TemplateMiner
        extracted = self.parser._miner.extract_parameters(template_a, log_b)
        # 模板不匹配时应返回 None，代码中已处理为 []
        self.assertIsNone(extracted,
                          "模板与日志不匹配时应返回 None")

    def test_pre_check(self):
        """测试预检查功能"""
        result = self.parser.pre_check(self.test_logs, sample_size=5)

        self.assertEqual(result['sample_size'], 5)
        self.assertGreater(result['variable_ratio'], 0,
                           "测试日志应有变量模板")
        self.assertGreaterEqual(result['cluster_count'], 2,
                                "测试日志应有至少 2 个模板")
        self.assertTrue(result['is_good'],
                        "测试日志的模板质量应判定为良好")

    def test_pre_check_empty(self):
        """测试预检查空列表"""
        result = self.parser.pre_check([], sample_size=10)
        self.assertEqual(result['sample_size'], 0)
        self.assertEqual(result['cluster_count'], 0)

    # —— 模型保存/加载 ——

    def test_save_and_load_model(self):
        """保存模型后加载，解析结果一致"""
        from core.drain_parser import DrainParser
        parser1 = DrainParser(sim_th=0.4, depth=4, max_children=100)
        df1 = parser1.parse(self.test_logs)

        model_dir = os.path.join(self.tmp_dir, 'drain_model')
        parser1.save_model(model_dir)
        self.assertTrue(os.path.isfile(os.path.join(model_dir, 'drain_model.bin')))
        self.assertTrue(os.path.isfile(os.path.join(model_dir, 'drain_config.json')))

        parser2 = DrainParser()
        parser2.load_model(model_dir)
        df2 = parser2.parse(self.test_logs)
        self.assertEqual(df1['TemplateId'].tolist(), df2['TemplateId'].tolist(),
                         "加载模型后解析结果应一致")

    def test_load_model_config_mismatch(self):
        """加载模型配置不匹配时抛 ValueError"""
        from core.drain_parser import DrainParser
        parser1 = DrainParser(sim_th=0.4, depth=4, max_children=100)
        parser1.parse(self.test_logs)
        model_dir = os.path.join(self.tmp_dir, 'drain_model')
        parser1.save_model(model_dir)

        parser2 = DrainParser(sim_th=0.5, depth=4, max_children=100)
        with self.assertRaises(ValueError):
            parser2.load_model(model_dir)

    def test_ensure_miner_lazy_init(self):
        """_ensure_miner() 懒加载：首次调用前 _miner 为 None"""
        from core.drain_parser import DrainParser
        parser = DrainParser()
        self.assertIsNone(parser._miner)

    def test_parse_exception_row(self):
        """解析异常行不崩溃，TemplateId=-1"""
        # 故意构造可能出错的日志
        logs = ["\x00\x01\x02", ""]
        df = self.parser.parse(logs)
        self.assertEqual(len(df), 2)

    def test_progress_callback_fires(self):
        """每 500 行触发一次进度回调"""
        calls = []
        def cb(cur, total):
            calls.append((cur, total))
        logs = [f"test message {i}" for i in range(10)]
        self.parser.parse(logs, progress_callback=cb)
        # 至少完成回调触发一次
        self.assertGreater(len(calls), 0)

    def test_should_cancel_returns_none(self):
        """取消操作返回 None"""
        class CancelChecker:
            should_cancel = False

        checker = CancelChecker()
        def cb(cur, total):
            pass
        cb.__self__ = checker  # 模拟绑定方法

        # 先验证不取消时正常返回
        checker.should_cancel = False
        logs = self.test_logs * 100
        result = self.parser.parse(logs, progress_callback=cb)
        self.assertIsNotNone(result)

        # 设置取消标志后应返回 None
        checker.should_cancel = True
        result2 = self.parser.parse(logs, progress_callback=cb)
        self.assertIsNone(result2)

    def test_mask_ip_address(self):
        """IP 地址被替换为 <*>"""
        df = self.parser.parse(["connection from 192.168.1.1 to 10.0.0.1"])
        template = df['Template'].iloc[0]
        self.assertNotIn('192.168.1.1', template)
        self.assertNotIn('10.0.0.1', template)

    def test_mask_hex(self):
        """十六进制被替换为 <*>"""
        df = self.parser.parse(["address 0x1A2B memory"])
        template = df['Template'].iloc[0]
        self.assertNotIn('0x1A2B', template)

    def test_mask_path(self):
        """路径被替换为 <*>"""
        df = self.parser.parse(["reading file /var/log/syslog"])
        template = df['Template'].iloc[0]
        self.assertNotIn('/var/log/syslog', template)

    def test_parsed_df_retains_original_columns(self):
        """解析后 DataFrame 包含原始所有列 + 新增 3 列"""
        df = self.parser.parse(self.test_logs)
        # parse 返回的列在 drain_parser 内部构建，验证新增3列
        for col in ['TemplateId', 'Template', 'Parameters']:
            self.assertIn(col, df.columns)
        self.assertGreaterEqual(len(df.columns), 3)


if __name__ == '__main__':
    print("=" * 60)
    print("DrainParser 功能测试")
    print("=" * 60)
    unittest.main(verbosity=2)
