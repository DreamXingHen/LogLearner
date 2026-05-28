"""测试项目结构与依赖完整性 — 方面一"""

import sys
import os
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestProjectStructure(unittest.TestCase):

    def test_01_all_python_files_no_syntax_error(self):
        """所有 .py 文件语法编译通过"""
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        py_files = []
        for root, dirs, files in os.walk(project_root):
            dirs[:] = [d for d in dirs if d != '__pycache__' and not d.startswith('.')]
            for f in files:
                if f.endswith('.py'):
                    py_files.append(os.path.join(root, f))
        self.assertGreater(len(py_files), 0, "应存在 .py 文件")
        failed = []
        for fp in py_files:
            try:
                with open(fp, 'r', encoding='utf-8') as fh:
                    compile(fh.read(), fp, 'exec')
            except SyntaxError as e:
                failed.append(f"{os.path.relpath(fp, project_root)}: {e}")
        self.assertEqual(len(failed), 0, f"语法错误:\n" + "\n".join(failed))

    def test_02_core_init_imports(self):
        """core/__init__.py 可导入且暴露 DataManager"""
        from core import DataManager
        self.assertIsNotNone(DataManager)

    def test_03_core_algorithms_init_imports(self):
        """core/algorithms/__init__.py 包可导入"""
        import core.algorithms
        self.assertIsNotNone(core.algorithms)

    def test_04_ui_init_imports(self):
        """ui/__init__.py 包可导入"""
        import ui
        self.assertIsNotNone(ui)

    def test_05_ui_components_init_imports(self):
        """ui/components/__init__.py 包可导入"""
        import ui.components
        self.assertIsNotNone(ui.components)

    def test_06_algorithm_files_exist(self):
        """core/algorithms/ 下 5 个算法相关文件完整"""
        algo_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'core', 'algorithms')
        expected = ['base.py', 'deeplog.py', 'extended_if.py', 'isolation_forest.py', 'lof.py', '__init__.py']
        actual = os.listdir(algo_dir)
        for name in expected:
            self.assertIn(name, actual, f"缺少算法文件: {name}")

    def test_07_ui_component_files_exist(self):
        """ui/components/ 下 3 个组件文件完整"""
        comp_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'ui', 'components')
        expected = ['progress.py', 'result_table.py', 'timeline.py', '__init__.py']
        actual = os.listdir(comp_dir)
        for name in expected:
            self.assertIn(name, actual, f"缺少组件文件: {name}")

    def test_08_requirements_exists(self):
        """requirements.txt 存在且非空"""
        req_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'requirements.txt')
        self.assertTrue(os.path.isfile(req_path), "requirements.txt 不存在")
        with open(req_path, 'r', encoding='utf-8') as f:
            lines = [l.strip() for l in f if l.strip() and not l.startswith('#')]
        self.assertGreater(len(lines), 0, "requirements.txt 为空")

    def test_09_main_py_exists(self):
        """main.py 存在且可执行编译"""
        main_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'main.py')
        self.assertTrue(os.path.isfile(main_path), "main.py 不存在")
        with open(main_path, 'r', encoding='utf-8') as f:
            compile(f.read(), main_path, 'exec')

    def test_10_key_dependencies_importable(self):
        """关键依赖库可导入（核心库必装，ML库可选）"""
        required = [
            ('pandas', 'pd'),
            ('numpy', 'np'),
        ]
        optional = [
            ('chardet', 'chardet'),
            ('sklearn.ensemble', 'IsolationForest'),
        ]
        failed_required = []
        for mod_name, attr in required:
            try:
                __import__(mod_name, fromlist=[attr])
            except ImportError as e:
                failed_required.append(f"{mod_name}: {e}")
        if failed_required:
            self.fail("缺少核心依赖:\n" + "\n".join(failed_required))
        for mod_name, attr in optional:
            try:
                __import__(mod_name, fromlist=[attr])
            except ImportError:
                pass  # 可选依赖，不强制要求

    def test_11_eif_optional_dependency(self):
        """eif 库可选安装，未安装时 Extended IF 应报 ImportError"""
        try:
            import eif
            eif_available = True
        except ImportError:
            eif_available = False
        from core.algorithms.extended_if import ExtendedIFAlgorithm
        algo = ExtendedIFAlgorithm()
        import numpy as np
        data = np.random.rand(20, 3)
        if not eif_available:
            with self.assertRaises(ImportError, msg="eif 未安装时应抛出 ImportError"):
                algo.train(data, {})
        else:
            model = algo.train(data, {})
            self.assertIn('model', model)

    def test_12_drain3_api_compatibility(self):
        """drain3 API 兼容性检查"""
        try:
            from drain3 import TemplateMiner
            import drain3
            self.assertIsNotNone(TemplateMiner)
        except ImportError:
            self.skipTest("drain3 未安装")

    def test_13_matplotlib_pyqt5_backend(self):
        """matplotlib PyQt5 后端可用"""
        try:
            import matplotlib
            matplotlib.use('Agg')  # 非 GUI 后端用于测试
            from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
            self.assertIsNotNone(FigureCanvasQTAgg)
        except ImportError:
            self.skipTest("matplotlib 或 PyQt5 未安装")


if __name__ == '__main__':
    unittest.main(verbosity=2)
