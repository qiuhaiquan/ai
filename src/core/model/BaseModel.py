from abc import ABC, abstractmethod

import numpy as np


class BaseModel(ABC):
    @abstractmethod
    def __init__(self):
        pass

    @abstractmethod
    def forward(self, x: np.ndarray) -> np.ndarray:
        """前向传播，返回模型输出"""
        pass

    @abstractmethod
    def backward(self, x: np.ndarray, y: np.ndarray, learning_rate: float) -> None:
        """反向传播，更新模型参数"""
        pass

    @property
    @abstractmethod
    def parameters(self) -> dict:
        """返回模型参数，用于查看或保存"""
        pass