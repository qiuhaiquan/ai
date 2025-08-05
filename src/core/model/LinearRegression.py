import numpy as np
from src.core.model.BaseModel import BaseModel
from abc import ABC, abstractmethod


class LinearRegression(BaseModel):
    def __init__(self, input_dim: int, output_dim: int = 1):
        """
        线性回归模型
        :param input_dim: 输入特征维度
        :param output_dim: 输出维度，默认1
        """
        self.input_dim = input_dim
        self.output_dim = output_dim
        # 初始化权重和偏置
        self.weights = np.random.randn(input_dim, output_dim) * 0.01  # 更小的初始权重
        self.bias = np.zeros((1, output_dim))

    def forward(self, x: np.ndarray) -> np.ndarray:
        """前向传播：y = X·W + b"""
        self.x = x  # 保存输入用于反向传播
        self.output = np.dot(x, self.weights) + self.bias
        return self.output

    def backward(self, x: np.ndarray, y: np.ndarray, learning_rate: float) -> None:
        """反向传播更新参数"""
        y = y.reshape(-1, 1) if self.output_dim == 1 else y
        m = x.shape[0]  # 样本数量

        # 计算梯度
        dw = np.dot(x.T, (self.output - y)) / m
        db = np.sum(self.output - y, axis=0, keepdims=True) / m

        # 更新参数
        self.weights -= learning_rate * dw
        self.bias -= learning_rate * db

    @property
    def parameters(self) -> dict:
        return {
            'weights': self.weights,
            'bias': self.bias,
            'model_type': 'LinearRegression'
        }