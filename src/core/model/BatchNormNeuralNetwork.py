import numpy as np

from src.core.model.DeepNeuralNetwork import DeepNeuralNetwork


class BatchNormNeuralNetwork(DeepNeuralNetwork):
    def __init__(self, input_dim: int, hidden_dims: list, output_dim: int = 1,
                 activation: str = 'relu', momentum: float = 0.9):
        """
        带批量归一化的深度神经网络
        :param momentum: 移动平均动量，用于计算运行均值和方差
        """
        super().__init__(input_dim, hidden_dims, output_dim, activation)
        self.momentum = momentum

        # 初始化批量归一化参数
        prev_dim = input_dim
        for i, dim in enumerate(hidden_dims):
            self.parameters[f'gamma{i + 1}'] = np.ones((1, dim))  # 缩放参数
            self.parameters[f'beta{i + 1}'] = np.zeros((1, dim))  # 偏移参数
            self.parameters[f'running_mean{i + 1}'] = np.zeros((1, dim))  # 运行均值
            self.parameters[f'running_var{i + 1}'] = np.ones((1, dim))  # 运行方差
            prev_dim = dim

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        """前向传播，带批量归一化"""
        self.cache['a0'] = x
        a_prev = x

        # 隐藏层（带批量归一化）
        for i in range(1, self.num_layers):
            z = np.dot(a_prev, self.parameters[f'weights{i}']) + self.parameters[f'bias{i}']
            self.cache[f'z{i}'] = z

            # 批量归一化
            if training:
                # 训练模式：使用当前批次的均值和方差
                mean = np.mean(z, axis=0, keepdims=True)
                var = np.var(z, axis=0, keepdims=True)
                # 更新运行均值和方差
                self.parameters[f'running_mean{i}'] = (self.momentum * self.parameters[f'running_mean{i}'] +
                                                       (1 - self.momentum) * mean)
                self.parameters[f'running_var{i}'] = (self.momentum * self.parameters[f'running_var{i}'] +
                                                      (1 - self.momentum) * var)
            else:
                # 推理模式：使用运行均值和方差
                mean = self.parameters[f'running_mean{i}']
                var = self.parameters[f'running_var{i}']

            # 归一化
            epsilon = 1e-5
            z_norm = (z - mean) / np.sqrt(var + epsilon)
            # 缩放和平移
            z_norm = self.parameters[f'gamma{i}'] * z_norm + self.parameters[f'beta{i}']

            # 激活函数
            if self.activation == 'relu':
                a = self.relu(z_norm)
            else:
                a = self.sigmoid(z_norm)

            self.cache[f'a{i}'] = a
            a_prev = a

        # 输出层
        z = np.dot(a_prev, self.parameters[f'weights{self.num_layers}']) + self.parameters[f'bias{self.num_layers}']
        self.cache[f'z{self.num_layers}'] = z

        return z

    def backward(self, x: np.ndarray, y: np.ndarray, learning_rate: float) -> None:
        """反向传播，包含批量归一化的梯度计算"""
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
            # 批量归一化的梯度计算
            z = self.cache[f'z{i}']
            mean = np.mean(z, axis=0, keepdims=True)
            var = np.var(z, axis=0, keepdims=True)
            epsilon = 1e-5
            z_norm = (z - mean) / np.sqrt(var + epsilon)

            # 激活函数导数
            if self.activation == 'relu':
                da = current_dz * self.relu_derivative(self.cache[f'a{i}'])
            else:
                da = current_dz * self.sigmoid_derivative(self.cache[f'a{i}'])

            # 批量归一化参数梯度
            dgamma = np.sum(da * z_norm, axis=0, keepdims=True)
            dbeta = np.sum(da, axis=0, keepdims=True)

            # 批量归一化反向传播
            dz_norm = da * self.parameters[f'gamma{i}']
            dvar = np.sum(dz_norm * (z - mean) * (-0.5) * (var + epsilon) ** (-1.5), axis=0, keepdims=True)
            dmean = np.sum(dz_norm * (-1 / np.sqrt(var + epsilon)), axis=0, keepdims=True) + \
                    dvar * np.mean(-2 * (z - mean), axis=0, keepdims=True) / m
            dz = dz_norm / np.sqrt(var + epsilon) + dvar * 2 * (z - mean) / m + dmean / m

            # 权重和偏置梯度
            dw = np.dot(self.cache[f'a{i - 1}'].T, dz)
            db = np.sum(dz, axis=0, keepdims=True)

            # 更新参数
            self.parameters[f'weights{i}'] -= learning_rate * dw
            self.parameters[f'bias{i}'] -= learning_rate * db
            self.parameters[f'gamma{i}'] -= learning_rate * dgamma
            self.parameters[f'beta{i}'] -= learning_rate * dbeta

    @property
    def parameters(self) -> dict:
        return {**self._parameters,
                'activation': self.activation,
                'model_type': 'BatchNormNeuralNetwork',
                'hidden_dims': self.hidden_dims,
                'momentum': self.momentum}