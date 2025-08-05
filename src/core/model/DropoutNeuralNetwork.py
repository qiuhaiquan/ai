import numpy as np

from src.core.model.DeepNeuralNetwork import DeepNeuralNetwork


class DropoutNeuralNetwork(DeepNeuralNetwork):
    def __init__(self, input_dim: int, hidden_dims: list, output_dim: int = 1,
                 activation: str = 'relu', dropout_rate: float = 0.2):
        """
        带Dropout的深度神经网络
        :param dropout_rate: Dropout概率，0-1之间
        """
        super().__init__(input_dim, hidden_dims, output_dim, activation)
        self.dropout_rate = dropout_rate
        self.masks = {}  # 保存dropout掩码

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        """前向传播，支持训练/推理模式"""
        self.cache['a0'] = x
        a_prev = x

        # 隐藏层（带Dropout）
        for i in range(1, self.num_layers):
            z = np.dot(a_prev, self.parameters[f'weights{i}']) + self.parameters[f'bias{i}']
            self.cache[f'z{i}'] = z

            if self.activation == 'relu':
                a = self.relu(z)
            else:
                a = self.sigmoid(z)

            # 训练时应用Dropout
            if training:
                mask = (np.random.rand(*a.shape) > self.dropout_rate) / (1 - self.dropout_rate)
                self.masks[f'mask{i}'] = mask
                a *= mask  # 应用掩码

            self.cache[f'a{i}'] = a
            a_prev = a

        # 输出层
        z = np.dot(a_prev, self.parameters[f'weights{self.num_layers}']) + self.parameters[f'bias{self.num_layers}']
        self.cache[f'z{self.num_layers}'] = z

        return z

    @property
    def parameters(self) -> dict:
        return {**self._parameters,
                'activation': self.activation,
                'model_type': 'DropoutNeuralNetwork',
                'hidden_dims': self.hidden_dims,
                'dropout_rate': self.dropout_rate}
