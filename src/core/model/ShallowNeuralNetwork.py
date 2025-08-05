import numpy as np
from src.core.model.BaseModel import BaseModel


class ShallowNeuralNetwork(BaseModel):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int = 1, activation: str = 'relu'):
        """
        浅层神经网络（1个隐藏层）
        :param input_dim: 输入特征维度
        :param hidden_dim: 隐藏层维度
        :param output_dim: 输出维度，默认1
        :param activation: 激活函数，支持'relu'或'sigmoid'
        """
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.activation = activation

        # 初始化权重和偏置
        self.weights1 = np.random.randn(input_dim, hidden_dim) * np.sqrt(2. / input_dim)
        self.bias1 = np.zeros((1, hidden_dim))
        self.weights2 = np.random.randn(hidden_dim, output_dim) * np.sqrt(2. / hidden_dim)
        self.bias2 = np.zeros((1, output_dim))

        # 保存中间结果
        self.z1 = None
        self.a1 = None
        self.z2 = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """前向传播"""
        # 隐藏层
        self.z1 = np.dot(x, self.weights1) + self.bias1
        if self.activation == 'relu':
            self.a1 = self.relu(self.z1)
        elif self.activation == 'sigmoid':
            self.a1 = self.sigmoid(self.z1)
        else:
            raise ValueError("不支持的激活函数，可选'relu'或'sigmoid'")

        # 输出层
        self.z2 = np.dot(self.a1, self.weights2) + self.bias2
        return self.z2

    def backward(self, x: np.ndarray, y: np.ndarray, learning_rate: float) -> None:
        """反向传播更新参数"""
        y = y.reshape(-1, 1) if self.output_dim == 1 else y
        m = x.shape[0]

        # 输出层梯度
        dz2 = (self.z2 - y) / m
        dw2 = np.dot(self.a1.T, dz2)
        db2 = np.sum(dz2, axis=0, keepdims=True)

        # 隐藏层梯度
        if self.activation == 'relu':
            dz1 = np.dot(dz2, self.weights2.T) * self.relu_derivative(self.z1)
        else:  # sigmoid
            dz1 = np.dot(dz2, self.weights2.T) * self.sigmoid_derivative(self.z1)

        dw1 = np.dot(x.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # 更新参数
        self.weights1 -= learning_rate * dw1
        self.bias1 -= learning_rate * db1
        self.weights2 -= learning_rate * dw2
        self.bias2 -= learning_rate * db2

    @property
    def parameters(self) -> dict:
        return {
            'weights1': self.weights1,
            'bias1': self.bias1,
            'weights2': self.weights2,
            'bias2': self.bias2,
            'activation': self.activation,
            'model_type': 'ShallowNeuralNetwork'
        }

    # 激活函数及其导数
    @staticmethod
    def relu(x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)

    @staticmethod
    def relu_derivative(x: np.ndarray) -> np.ndarray:
        return (x > 0).astype(float)

    @staticmethod
    def sigmoid(x: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-x))

    @staticmethod
    def sigmoid_derivative(x: np.ndarray) -> np.ndarray:
        s = 1 / (1 + np.exp(-x))
        return s * (1 - s)