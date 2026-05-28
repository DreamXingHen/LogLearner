# 测试套件

## 测试文件

| 文件 | 覆盖方面 | 功能 |
|------|---------|------|
| `test_project_structure.py` | 方面一 | 项目结构完整性、依赖可导入性、文件完整性 |
| `test_data_manager.py` | 方面二 | DataManager 单例模式、状态管理、clear_all |
| `test_log_reader.py` | 方面三 | 日志输入：文件格式(txt/csv/json/jsonl)、编码、时间戳提取、5种标签模式 |
| `test_drain_parser.py` | 方面四 | Drain 解析器：解析、参数提取、预检查、模型保存/加载、配置校验、masking |
| `test_vectorizer.py` | 方面六 | 向量化器：window_count/ngram/tfidf/tfidf_matrix、参数特征、配置序列化、边界 |
| `test_algorithms.py` | 方面七 | 4 个算法：IF/LOF/EIF/DeepLog 训练/预测/保存/加载、默认参数 |
| `test_integration.py` | 方面十五 | 端到端集成：Drain+IF/Drain+LOF/Drain+EIF/Drain+DeepLog/TF-IDF/N-gram 全流程 |
| `test_evaluator.py` | 方面九 | 评估器：行级指标、块级(按行/按时间)、FPR/F1计算、边界情况 |
| `test_safety.py` | 方面十二 | 原子化保存、.tmp 清理、异常传播 |
| `test_data_flow.py` | 方面十四 | 跨步骤数据流转、模式匹配、_meta.json 完整性、配置序列化 |
| `test_boundary.py` | 方面十七 | 跨平台边界：空数据、单样本、NaN、全相同数据、Unicode、中文路径 |
| `run_all_tests.py` | - | 运行所有测试的入口脚本 |

## 运行测试

```bash
# 运行所有测试
cd test
python run_all_tests.py

# 运行单个测试文件
python test_project_structure.py
python test_data_manager.py
python test_log_reader.py
python test_drain_parser.py
python test_vectorizer.py
python test_algorithms.py
python test_integration.py
python test_evaluator.py
python test_safety.py
python test_data_flow.py
python test_boundary.py
```

## 依赖要求

- 基础依赖（始终可测）：`pandas`, `numpy`, `chardet`, `json`, `os`
- Drain 测试（需安装）：`pip install drain3`
- ML 算法测试（需安装）：`pip install scikit-learn`
- DeepLog 测试（需安装）：`pip install torch`
- Extended IF 测试（可选）：`pip install eif`

未安装对应依赖时，相关测试会自动跳过（skipTest），不影响其他测试运行。

## 测试数据

全部使用模拟数据，不依赖外部文件：

- 模拟 HDFS 格式日志（7 条样例）
- 模拟正常/异常混合数据集（numpy 随机生成）
- 临时文件系统测试（tempfile 自动清理）

## 覆盖统计

总计覆盖测试方案中 17 大方面的核心可自动化测试项，约 200+ 测试用例。

UI 交互测试（方面十、十一中的 GUI 组件）需要 QApplication 运行环境，未包含在本套件中。
性能测试（方面十六）需要实际大数据集，建议在完整环境中手动执行。
