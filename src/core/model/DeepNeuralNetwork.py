import numpy as np
from src.core.model.BaseModel import BaseModel


class DeepNeuralNetwork(BaseModel):
    def __init__(self, input_dim: int, hidden_dims: list, output_dim: int = 1, activation: str = 'relu'):
        """
        深度神经网络（多个隐藏层）
        :param input_dim: 输入特征维度
        :param hidden_dims: 隐藏层维度列表，如[64, 32, 16]
        :param output_dim: 输出维度，默认1
        :param activation: 激活函数，支持'relu'或'sigmoid'
        """
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.activation = activation
        self.num_layers = len(hidden_dims) + 1  # 隐藏层+输出层

        # 初始化各层参数
        self.parameters = {}
        prev_dim = input_dim

        # 隐藏层
        for i, dim in enumerate(hidden_dims):
            self.parameters[f'weights{i + 1}'] = np.random.randn(prev_dim, dim) * np.sqrt(2. / prev_dim)
            self.parameters[f'bias{i + 1}'] = np.zeros((1, dim))
            prev_dim = dim

        # 输出层
        self.parameters[f'weights{self.num_layers}'] = np.random.randn(prev_dim, output_dim) * np.sqrt(2. / prev_dim)
        self.parameters[f'bias{self.num_layers}'] = np.zeros((1, output_dim))

        # 保存前向传播中间结果
        self.cache = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        """前向传播"""
        self.cache['a0'] = x  # 输入层输出
        a_prev = x

        # 隐藏层
        for i in range(1, self.num_layers):
            z = np.dot(a_prev, self.parameters[f'weights{i}']) + self.parameters[f'bias{i}']
            self.cache[f'z{i}'] = z

            if self.activation == 'relu':
                a = self.relu(z)
            elif self.activation == 'sigmoid':
                a = self.sigmoid(z)
            else:
                raise ValueError("不支持的激活函数，可选'relu'或'sigmoid'")

            self.cache[f'a{i}'] = a
            a_prev = a

        # 输出层
        z = np.dot(a_prev, self.parameters[f'weights{self.num_layers}']) + self.parameters[f'bias{self.num_layers}']
        self.cache[f'z{self.num_layers}'] = z
        output = z  # 输出层无激活函数

        return output

    def backward(self, x: np.ndarray, y: np.ndarray, learning_rate: float) -> None:
        """反向传播更新参数"""
        y = y.reshape(-1, 1) if self.output_dim == 1 else y
        m = x.shape[0]
        output = self.cache[f'z{self.num_layers}']

        # 输出层梯度
        dz = (output - y) / m
        dw = np.dot(self.cache[f'a{self.num_layers - 1}'].T, dz)
        db = np.sum(dz, axis=0, keepdims=True)

        self.parameters[f'weights{self.num_layers}'] -= learning_rate * dw
        self.parameters[f'bias{self.num_layers}'] -= learning_rate * db

        # 隐藏层梯度（从后往前）
        current_dz = dz
        for i in range(self.num_layers - 1, 0, -1):
            # 计算当前层梯度
            if self.activation == 'relu':
                current_dz = np.dot(current_dz, self.parameters[f'weights{i + 1}'].T) * self.relu_derivative(
                    self.cache[f'z{i}'])
            else:  # sigmoid
                current_dz = np.dot(current_dz, self.parameters[f'weights{i + 1}'].T) * self.sigmoid_derivative(
                    self.cache[f'z{i}'])

            # 计算权重和偏置梯度
            dw = np.dot(self.cache[f'a{i - 1}'].T, current_dz)
            db = np.sum(current_dz, axis=0, keepdims=True)

            # 更新参数
            self.parameters[f'weights{i}'] -= learning_rate * dw
            self.parameters[f'bias{i}'] -= learning_rate * db




    # 激活函数及其导数（与浅层网络相同）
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

    @property
    def parameters(self) -> dict:
        return self._parameters
    @parameters.setter
    def parameters(self, value):
        self._parameters = value

