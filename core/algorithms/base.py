"""算法抽象基类。"""

import abc


class BaseAlgorithm(abc.ABC):
    """所有算法插件必须遵守的契约。"""

    algorithm_type: str = ''  # 'ml' or 'dl'

    @abc.abstractmethod
    def train(self, data, params: dict, progress_callback=None, labels=None):
        """训练模型。

        labels: 可选，有监督算法（XGBoost/CatBoost）使用，无监督算法忽略。
        """
        ...

    @abc.abstractmethod
    def predict(self, model_dict: dict, data, params: dict = None, progress_callback=None):
        """预测。返回 (predictions, scores)。"""
        ...

    @abc.abstractmethod
    def save_model(self, model_dict: dict, dir_path: str):
        """保存模型到目录。"""
        ...

    @abc.abstractmethod
    def load_model(self, dir_path: str) -> dict:
        """从目录加载模型，返回 model_dict。"""
        ...

    @abc.abstractmethod
    def get_default_params(self) -> dict:
        """返回默认参数规格字典。"""
        ...

    @staticmethod
    def resolve_sample_size(value, n_data: int) -> int:
        """将 int_or_float 参数统一转为绝对采样数量。

        int → 绝对数量（上限为数据总量）
        float ∈ (0,1] → 按比例换算
        """
        if isinstance(value, float) and 0.0 < value <= 1.0:
            return max(int(n_data * value), 1)
        return min(int(value), n_data)
