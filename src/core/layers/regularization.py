import numpy as np


class Dropout:
    """Dropout正则化层"""

    def __init__(self, rate=0.5):
        """
        初始化Dropout层
        :param rate: 丢弃概率
        """
        self.rate = rate  # 丢弃概率
        self.mask = None  # 掩码，用于记录哪些神经元被保留

    def forward(self, x, training=True):
        """前向传播"""
        if not training:
            return x

        # 计算保留概率，生成掩码
        keep_prob = 1 - self.rate
        self.mask = np.random.rand(*x.shape) < keep_prob
        # 应用掩码并缩放
        return (x * self.mask) / keep_prob

    def backward(self, dout):
        """反向传播"""
        return dout * self.mask / (1 - self.rate)


class BatchNormalization:
    """批归一化层"""

    def __init__(self, epsilon=1e-5, momentum=0.9):
        """
        初始化批归一化层
        :param epsilon: 防止除以零的小值
        :param momentum: 移动平均的动量
        """
        self.epsilon = epsilon
        self.momentum = momentum
        self.gamma = None  # 缩放参数
        self.beta = None  # 偏移参数
        self.cache = {}  # 缓存中间结果
        # 移动平均和方差（用于推理阶段）
        self.running_mean = None
        self.running_var = None

    def initialize(self, input_shape):
        """初始化参数"""
        # 假设输入形状为 (m, ..., channels)
        if len(input_shape) == 4:  # 卷积层输出 (m, h, w, c)
            self.gamma = np.ones((1, 1, 1, input_shape[-1]))
            self.beta = np.zeros((1, 1, 1, input_shape[-1]))
        else:  # 全连接层输出 (m, d)
            self.gamma = np.ones((1, input_shape[-1]))
            self.beta = np.zeros((1, input_shape[-1]))

        self.running_mean = np.zeros_like(self.gamma)
        self.running_var = np.ones_like(self.gamma)

    def forward(self, x, training=True):
        """前向传播"""
        if self.gamma is None:
            self.initialize(x.shape)

        if training:
            # 计算批次均值和方差
            if len(x.shape) == 4:  # 卷积层
                mean = np.mean(x, axis=(0, 1, 2), keepdims=True)
                var = np.var(x, axis=(0, 1, 2), keepdims=True)
            else:  # 全连接层
                mean = np.mean(x, axis=0, keepdims=True)
                var = np.var(x, axis=0, keepdims=True)

            # 更新移动平均和方差
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mean
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var

            # 标准化
            x_norm = (x - mean) / np.sqrt(var + self.epsilon)
            self.cache['x'] = x
            self.cache['x_norm'] = x_norm
            self.cache['mean'] = mean
            self.cache['var'] = var
        else:
            # 推理阶段使用移动平均和方差
            x_norm = (x - self.running_mean) / np.sqrt(self.running_var + self.epsilon)

        # 缩放和平移
        out = self.gamma * x_norm + self.beta
        return out

    def backward(self, dout):
        """反向传播 - 修复梯度形状计算"""
        x = self.cache['x']
        x_norm = self.cache['x_norm']
        mean = self.cache['mean']
        var = self.cache['var']
        m = x.shape[0]

        # 根据输入维度确定求和轴
        if len(x.shape) == 4:  # 卷积层 (m, h, w, c)
            # 对批次、高度、宽度维度求和，保持通道维度
            sum_axes = (0, 1, 2)
        else:  # 全连接层 (m, d)
            # 只对批次维度求和
            sum_axes = 0

        # 计算gamma和beta的梯度（修复形状不匹配问题）
        dgamma = np.sum(dout * x_norm, axis=sum_axes, keepdims=True)
        dbeta = np.sum(dout, axis=sum_axes, keepdims=True)

        if len(x.shape) == 4:  # 卷积层
            dx_norm = dout * self.gamma
            dvar = np.sum(dx_norm * (x - mean) * (-0.5) * (var + self.epsilon) ** (-1.5),
                          axis=sum_axes, keepdims=True)
            dmean = np.sum(dx_norm * (-1) / np.sqrt(var + self.epsilon),
                           axis=sum_axes, keepdims=True) + dvar * np.mean(-2 * (x - mean), axis=sum_axes,
                                                                           keepdims=True)
            dx = dx_norm / np.sqrt(var + self.epsilon) + dvar * 2 * (x - mean) / m + dmean / m
        else:  # 全连接层
            dx_norm = dout * self.gamma
            dvar = np.sum(dx_norm * (x - mean) * (-0.5) * (var + self.epsilon) ** (-1.5), axis=sum_axes, keepdims=True)
            dmean = np.sum(dx_norm * (-1) / np.sqrt(var + self.epsilon), axis=sum_axes, keepdims=True) + dvar * np.mean(
                -2 * (x - mean), axis=sum_axes, keepdims=True)
            dx = dx_norm / np.sqrt(var + self.epsilon) + dvar * 2 * (x - mean) / m + dmean / m

        # 保存梯度供参数更新
        self.cache['dgamma'] = dgamma
        self.cache['dbeta'] = dbeta

        return dx

    def update_parameters(self, learning_rate):
        """更新参数"""
        self.gamma -= learning_rate * self.cache['dgamma']
        self.beta -= learning_rate * self.cache['dbeta']


class L1Regularizer:
    """L1正则化"""

    def __init__(self, lambda_=0.01):
        self.lambda_ = lambda_  # 统一使用lambda_作为正则化强度参数

    def compute_loss(self, parameters: dict) -> float:
        """计算L1正则化损失，只处理NumPy数组类型的权重参数"""
        loss = 0.0
        for name, param in parameters.items():
            # 只处理NumPy数组类型的权重参数（排除偏置和字符串元数据）
            if isinstance(param, np.ndarray) and param.ndim > 1 and name.startswith('W'):
                loss += self.lambda_ * np.sum(np.abs(param))
        return loss

    def compute_gradient(self, param, name):
        """计算L1正则化梯度"""
        if isinstance(param, np.ndarray) and param.ndim > 1 and name.startswith('W'):
            return self.lambda_ * np.sign(param)
        return 0


class L2Regularizer:
    """L2正则化"""

    def __init__(self, lambda_=0.01):
        self.lambda_ = lambda_  # 统一使用lambda_作为正则化强度参数

    def compute_loss(self, parameters: dict) -> float:
        """计算L2正则化损失，只处理NumPy数组类型的权重参数"""
        loss = 0.0
        for name, param in parameters.items():
            # 只处理NumPy数组类型的权重参数（排除偏置和字符串元数据）
            if isinstance(param, np.ndarray) and param.ndim > 1 and name.startswith('W'):
                loss += 0.5 * self.lambda_ * np.sum(param ** 2)
        return loss

    def compute_gradient(self, param, name):
        """计算L2正则化梯度"""
        if isinstance(param, np.ndarray) and param.ndim > 1 and name.startswith('W'):
            return self.lambda_ * param
        return 0
