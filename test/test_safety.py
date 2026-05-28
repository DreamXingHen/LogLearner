"""测试安全与文件操作 — 方面十二"""

import sys
import os
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.safety import atomic_save, cleanup_tmp_files


class TestSafety(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        if os.path.isdir(self.tmp_dir):
            shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _dummy_save(self, data, path):
        with open(path, 'w', encoding='utf-8') as f:
            f.write(str(data))

    def _failing_save(self, data, path):
        raise IOError("模拟写入失败")

    def test_01_atomic_save_creates_target(self):
        """atomic_save 创建目标文件"""
        target = os.path.join(self.tmp_dir, 'test.json')
        atomic_save({"key": "value"}, target, self._dummy_save)
        self.assertTrue(os.path.isfile(target))

    def test_02_atomic_save_writes_tmp_first(self):
        """atomic_save 先写 .tmp 临时文件再重命名"""
        target = os.path.join(self.tmp_dir, 'test.json')
        tmp_path = target + '.tmp'
        atomic_save({"key": "value"}, target, self._dummy_save)
        self.assertTrue(os.path.isfile(target))
        self.assertFalse(os.path.isfile(tmp_path), ".tmp 文件应在成功后被删除")

    def test_03_atomic_save_content_correct(self):
        """atomic_save 写入内容正确"""
        target = os.path.join(self.tmp_dir, 'test.json')
        data = {"a": 1, "b": [2, 3]}
        import json

        def json_save(d, p):
            with open(p, 'w', encoding='utf-8') as f:
                json.dump(d, f)

        atomic_save(data, target, json_save)
        with open(target, 'r', encoding='utf-8') as f:
            loaded = json.load(f)
        self.assertEqual(loaded, data)

    def test_04_atomic_save_cleans_tmp_on_failure(self):
        """写入失败时删除 .tmp 文件"""
        target = os.path.join(self.tmp_dir, 'test.json')
        tmp_path = target + '.tmp'
        with self.assertRaises(IOError):
            atomic_save("data", target, self._failing_save)
        self.assertFalse(os.path.isfile(tmp_path), ".tmp 文件应在失败后被清理")
        self.assertFalse(os.path.isfile(target))

    def test_05_atomic_save_propagates_exception(self):
        """异常正确传播到调用方"""
        target = os.path.join(self.tmp_dir, 'test.json')
        with self.assertRaises(IOError):
            atomic_save("data", target, self._failing_save)

    def test_06_cleanup_tmp_files_removes_tmp(self):
        """cleanup_tmp_files 清理 .tmp 文件"""
        for i in range(3):
            with open(os.path.join(self.tmp_dir, f'test_{i}.tmp'), 'w') as f:
                f.write('temp')
        with open(os.path.join(self.tmp_dir, 'keep.txt'), 'w') as f:
            f.write('keep')
        cleanup_tmp_files(self.tmp_dir)
        for i in range(3):
            self.assertFalse(os.path.isfile(os.path.join(self.tmp_dir, f'test_{i}.tmp')))
        self.assertTrue(os.path.isfile(os.path.join(self.tmp_dir, 'keep.txt')))

    def test_07_cleanup_tmp_files_dir_not_exist(self):
        """目录不存在时不报错"""
        cleanup_tmp_files('/nonexistent/directory/path')

    def test_08_overwrite_existing_file(self):
        """覆盖已有文件"""
        target = os.path.join(self.tmp_dir, 'test.json')
        with open(target, 'w') as f:
            f.write('old')
        atomic_save("new content", target, self._dummy_save)
        with open(target, 'r') as f:
            self.assertEqual(f.read(), 'new content')


if __name__ == '__main__':
    unittest.main(verbosity=2)
