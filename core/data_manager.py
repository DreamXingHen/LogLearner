class DataManager:
    """全局数据单例，维护跨步骤的中间数据和状态标志。"""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._init()
        return cls._instance

    def _init(self):
        import pandas as pd
        self.raw_logs = None          # type: pd.DataFrame | None
        self.parsed_logs = None       # type: pd.DataFrame | None
        self.detection_results = None  # type: pd.DataFrame | None
        self.is_parsed = False
        self.is_ml_trained = False
        self.is_detected = False
        self.has_labels = False
        self.has_timestamp = False
        self.threshold = 0.5
        self.label_mode = None  # 步骤一的标签模式: 'none'/'file_line'/'file_blockid'/'embedded'/'csv_col'
        self.grouping_mode = None  # 步骤二的分组模式: None/'fixed'/'hdfs'
        self.is_group_result = False  # detection_results 是否为组级

    def clear_all(self):
        """重置所有下游状态，step1 重新加载数据时调用。"""
        import gc
        old_raw = self.raw_logs
        self.parsed_logs = None
        self.detection_results = None
        self.is_parsed = False
        self.is_ml_trained = False
        self.is_detected = False
        self.has_labels = False
        self.has_timestamp = False
        self.threshold = 0.5
        self.label_mode = None
        self.grouping_mode = None
        self.is_group_result = False
        self.raw_logs = None
        gc.collect()
