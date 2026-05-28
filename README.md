# LogLearner

通过训练机器学习/深度学习模型，自动学习正常日志模式，识别异常日志。

LogLearner 提供一个完整的 5 步可视化流程：加载日志 → Drain 模板解析 → 训练模型 → 异常检测 → 结果评估。支持 10 种算法（Isolation Forest、LOF、DeepLog LSTM、LogAnomaly BiLSTM+Attention 等），既可窗口级检测也可按自然分组（如 HDFS block）检测，并提供行级与块级双轨评估。

## 功能

- **5 步检测流程**：日志输入 → Drain 解析 → 模型训练 → 异常检测 → 结果验证
- **10 种算法**：Isolation Forest、COPOD、ECOD、Extended IF、KMeans、LOF、DeepLog (LSTM)、LogAnomaly (BiLSTM+Attention)、CatBoost、XGBoost
- **4 种向量化方法**：窗口计数、N-gram、TF-IDF、加权窗口
- **双轨评估**：行级 + 块级（按时间/按行/按自然分组）

## 安装

```bash
pip install -r requirements.txt
```

## 运行

```bash
python main.py
```

## 运行测试

```bash
cd test
python run_all_tests.py
```

## 项目结构

```
LogLearner/
├── main.py                  # 入口
├── core/
│   ├── data_manager.py      # 全局数据管理
│   ├── drain_parser.py      # Drain 模板解析
│   ├── log_reader.py        # 日志文件读取
│   ├── vectorizer.py        # 特征向量化
│   ├── detector.py          # 检测调度
│   ├── evaluator.py         # 评估引擎
│   ├── safety.py            # 原子化文件操作
│   └── algorithms/          # 10 种算法实现
├── ui/                      # PyQt5 界面
├── test/                    # 测试套件 (200+ 用例)
├── scripts/                 # 辅助脚本
└── dataset/                 # 数据集说明
```

## 许可证

MIT License
