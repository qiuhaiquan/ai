import numpy as np
from src.core.model.BaseModel import BaseModel
from src.core.layers.pooling import PoolingLayer
from src.core.layers.regularization import Dropout, BatchNormalization, L1Regularizer, L2Regularizer
from src.core.layers.attention import SpatialAttention


class ConvolutionalNetwork(BaseModel):
    def __init__(self, input_shape: tuple, num_classes: int,
                 filters: list = [32, 64], kernel_sizes: list = [(3, 3), (3, 3)],
                 pool_sizes: list = [(2, 2), (2, 2)], pool_types: list = ['max', 'max'],
                 activation: str = 'relu', use_batchnorm: bool = True,
                 dropout_rates: list = [0.25, 0.5], regularization: str = None,
                 reg_strength: float = 0.01, use_spatial_attention: bool = False):
        """
        增强版卷积神经网络，集成多种池化、正则化和注意力机制
        :param input_shape: 输入形状 (height, width, channels)
        :param num_classes: 类别数量
        :param filters: 卷积层滤波器数量列表
        :param kernel_sizes: 卷积核大小列表
        :param pool_sizes: 池化层大小列表
        :param pool_types: 池化类型列表，每个元素可以是'max', 'avg', 'global_max', 'global_avg', 'stochastic'
        :param activation: 激活函数
        :param use_batchnorm: 是否使用批归一化
        :param dropout_rates: Dropout比率列表
        :param regularization: 正则化类型，'l1', 'l2' 或 None
        :param reg_strength: 正则化强度
        :param use_spatial_attention: 是否使用空间注意力机制
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.filters = filters
        self.kernel_sizes = kernel_sizes
        self.pool_sizes = pool_sizes
        self.pool_types = pool_types
        self.activation = activation
        self.use_batchnorm = use_batchnorm
        self.dropout_rates = dropout_rates
        self.num_conv_layers = len(filters)

        # 初始化正则化器
        if regularization == 'l1':
            self.regularizer = L1Regularizer(reg_strength)
        elif regularization == 'l2':
            self.regularizer = L2Regularizer(reg_strength)
        else:
            self.regularizer = None

        # 初始化层
        self.pool_layers = [PoolingLayer(pool_size=pool_sizes[i], pool_type=pool_types[i])
                            for i in range(self.num_conv_layers)]

        self.dropout_layers = [Dropout(rate=dropout_rates[i])
                               for i in range(min(self.num_conv_layers, len(dropout_rates)))]

        self.batchnorm_layers = [BatchNormalization()
                                 for _ in range(self.num_conv_layers)] if use_batchnorm else None

        # 注意力机制 - 修复：初始化时确保参数形状正确
        self.use_spatial_attention = use_spatial_attention
        self.attention_layers = [SpatialAttention()
                                 for _ in range(self.num_conv_layers)] if use_spatial_attention else None

        # 初始化参数
        self.parameters = self._initialize_parameters()
        self.cache = {}  # 存储中间结果

    def _initialize_parameters(self) -> dict:
        """初始化卷积层和全连接层参数"""
        params = {}
        h, w, c = self.input_shape

        # 卷积层参数
        prev_channels = c
        for i in range(self.num_conv_layers):
            k_h, k_w = self.kernel_sizes[i]
            params[f'W{i + 1}'] = np.random.randn(k_h, k_w, prev_channels, self.filters[i]) * 0.01
            params[f'b{i + 1}'] = np.zeros((1, 1, 1, self.filters[i]))
            prev_channels = self.filters[i]

            # 计算池化后尺寸
            if not self.pool_types[i].startswith('global'):
                p_h, p_w = self.pool_sizes[i]
                h = (h + 2 * 1 - k_h) // 1 + 1  # 卷积后的高度
                w = (w + 2 * 1 - k_w) // 1 + 1  # 卷积后的宽度
                h = (h - p_h) // 2 + 1  # 池化后的高度
                w = (w - p_w) // 2 + 1  # 池化后的宽度
            else:
                h, w = 1, 1  # 全局池化后尺寸为1x1

        # 全连接层参数
        flatten_dim = h * w * prev_channels
        params['W_fc'] = np.random.randn(flatten_dim, self.num_classes) * 0.01
        params['b_fc'] = np.zeros((1, self.num_classes))

        # 初始化批归一化层
        if self.use_batchnorm:
            current_shape = self.input_shape
            for i in range(self.num_conv_layers):
                k_h, k_w = self.kernel_sizes[i]
                # 计算卷积后形状
                conv_h = (current_shape[0] + 2 * 1 - k_h) // 1 + 1
                conv_w = (current_shape[1] + 2 * 1 - k_w) // 1 + 1
                conv_shape = (None, conv_h, conv_w, self.filters[i])
                self.batchnorm_layers[i].initialize(conv_shape)
                current_shape = (conv_h, conv_w, self.filters[i])

        return params

    def _conv2d(self, x: np.ndarray, W: np.ndarray, b: np.ndarray, stride: int = 1, pad: int = 1) -> np.ndarray:
        """2D卷积操作"""
        m, h, w, c = x.shape
        k_h, k_w, _, f = W.shape

        # 计算输出尺寸
        out_h = (h + 2 * pad - k_h) // stride + 1
        out_w = (w + 2 * pad - k_w) // stride + 1

        # 填充输入
        x_pad = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode='constant')
        z = np.zeros((m, out_h, out_w, f))

        # 卷积计算
        for i in range(out_h):
            for j in range(out_w):
                x_slice = x_pad[:, i * stride:i * stride + k_h, j * stride:j * stride + k_w, :]
                z[:, i, j, :] = np.sum(x_slice[:, :, :, :, np.newaxis] * W, axis=(1, 2, 3)) + b

        return z

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        """前向传播"""
        self.cache['x'] = x
        a_prev = x

        # 卷积和池化层
        for i in range(self.num_conv_layers):
            # 卷积
            z = self._conv2d(a_prev, self.parameters[f'W{i + 1}'], self.parameters[f'b{i + 1}'])
            self.cache[f'z{i + 1}'] = z

            # 批归一化
            if self.use_batchnorm:
                z = self.batchnorm_layers[i].forward(z, training)
                self.cache[f'z_bn{i + 1}'] = z

            # 激活
            if self.activation == 'relu':
                a = np.maximum(0, z)
            else:
                a = 1 / (1 + np.exp(-z))  # sigmoid
            self.cache[f'a{i + 1}'] = a

            # 空间注意力
            if self.use_spatial_attention:
                a = self.attention_layers[i].forward(a)
                self.cache[f'a_attn{i + 1}'] = a

            # 池化
            a_pool = self.pool_layers[i].forward(a, training)
            self.cache[f'a_pool{i + 1}'] = a_pool
            a_prev = a_pool

            # Dropout
            if i < len(self.dropout_layers) and self.dropout_rates[i] > 0:
                a_prev = self.dropout_layers[i].forward(a_prev, training)
                self.cache[f'a_drop{i + 1}'] = a_prev

        # 展平
        m = a_prev.shape[0]
        a_flat = a_prev.reshape(m, -1)
        self.cache['a_flat'] = a_flat

        # 全连接层
        z_fc = np.dot(a_flat, self.parameters['W_fc']) + self.parameters['b_fc']
        self.cache['z_fc'] = z_fc

        return z_fc

    def compute_loss(self, y_pred, y_true):
        """计算损失，包括正则化损失"""
        m = y_true.shape[0]
        y_true = y_true.reshape(-1, self.num_classes)

        # 交叉熵损失
        exp_scores = np.exp(y_pred)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        loss = -np.mean(np.sum(y_true * np.log(probs + 1e-8), axis=1))

        # 添加正则化损失
        if self.regularizer:
            loss += self.regularizer.compute_loss(self.parameters)

        return loss

    def backward(self, x: np.ndarray, y: np.ndarray, learning_rate: float) -> None:
        """反向传播"""
        m = x.shape[0]
        y = y.reshape(-1, self.num_classes)

        # 全连接层梯度
        exp_scores = np.exp(self.cache['z_fc'])
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        dz_fc = (probs - y) / m
        dW_fc = np.dot(self.cache['a_flat'].T, dz_fc)
        db_fc = np.sum(dz_fc, axis=0, keepdims=True)

        # 添加正则化梯度
        if self.regularizer:
            dW_fc += self.regularizer.compute_gradient(self.parameters['W_fc'], 'W_fc')

        # 反向展平
        da_flat = np.dot(dz_fc, self.parameters['W_fc'].T)
        a_pool_last = self.cache[f'a_pool{self.num_conv_layers}']
        if len(self.dropout_layers) > 0 and self.dropout_layers[-1].rate > 0:
            a_pool_last = self.cache[f'a_drop{self.num_conv_layers}']
            da_flat = self.dropout_layers[-1].backward(da_flat.reshape(a_pool_last.shape)).reshape(da_flat.shape)

        da_prev = da_flat.reshape(a_pool_last.shape)

        # 卷积层反向传播
        for i in range(self.num_conv_layers, 0, -1):
            # 池化层反向
            a_pool = self.cache[f'a_pool{i}']
            da_pool = self.pool_layers[i - 1].backward(da_prev)

            # Dropout反向
            if (i - 1) < len(self.dropout_layers) and self.dropout_layers[i - 1].rate > 0:
                a_drop = self.cache[f'a_drop{i}']
                da_pool = self.dropout_layers[i - 1].backward(da_pool.reshape(a_drop.shape))

            # 注意力机制反向 - 修复：确保梯度形状与参数匹配
            if self.use_spatial_attention:
                a_attn = self.cache[f'a_attn{i}']
                attn_grads, da_pool = self.attention_layers[i - 1].backward(da_pool)
                # 更新注意力参数
                for param_name, grad in attn_grads.items():
                    # 调整梯度形状以匹配参数形状
                    param_shape = self.attention_layers[i - 1].parameters[param_name].shape
                    if grad.shape != param_shape:
                        # 对于偏置，去除多余的维度
                        grad = np.squeeze(grad, axis=3) if param_name == 'b' else grad
                    self.attention_layers[i - 1].parameters[param_name] -= learning_rate * grad

            # 激活函数反向
            a = self.cache[f'a{i}']
            if self.activation == 'relu':
                dz = da_pool * (a > 0)
            else:
                s = a  # 对于sigmoid，a就是sigmoid(z)
                dz = da_pool * s * (1 - s)

            # 批归一化反向
            if self.use_batchnorm:
                dz = self.batchnorm_layers[i - 1].backward(dz)
                # 更新批归一化参数
                self.batchnorm_layers[i - 1].update_parameters(learning_rate)

            # 卷积层梯度
            a_prev = self.cache[f'a{i - 1}'] if i > 1 else self.cache['x']
            dW = np.zeros_like(self.parameters[f'W{i}'])
            db = np.sum(dz, axis=(0, 1, 2), keepdims=True)

            # 计算权重梯度
            k_h, k_w = self.kernel_sizes[i - 1]
            x_pad = np.pad(a_prev, ((0, 0), (1, 1), (1, 1), (0, 0)), mode='constant')
            for j in range(dz.shape[1]):
                for k in range(dz.shape[2]):
                    x_slice = x_pad[:, j:j + k_h, k:k + k_w, :]
                    dz_slice = dz[:, i, j, :][:, np.newaxis, np.newaxis, np.newaxis, :]
                    dW += np.sum(x_slice[:, :, :, :, np.newaxis] * dz_slice, axis=0)

            dW /= m

            # 添加正则化梯度
            if self.regularizer:
                dW += self.regularizer.compute_gradient(self.parameters[f'W{i}'], f'W{i}')

            # 计算前一层的梯度
            da_prev = self._conv_backward(dz, self.parameters[f'W{i}'])

            # 更新卷积层参数
            self.parameters[f'W{i}'] -= learning_rate * dW
            self.parameters[f'b{i}'] -= learning_rate * db

        # 更新全连接层参数
        self.parameters['W_fc'] -= learning_rate * dW_fc
        self.parameters['b_fc'] -= learning_rate * db_fc

    def _conv_backward(self, dz: np.ndarray, W: np.ndarray) -> np.ndarray:
        """卷积反向传播辅助函数"""
        m, h, w, f = dz.shape
        k_h, k_w, c, _ = W.shape

        da_prev = np.zeros((m, h + k_h - 1, w + k_w - 1, c))
        W_rot = np.rot90(W, 2, axes=(0, 1))  # 旋转180度

        for i in range(h):
            for j in range(w):
                for k in range(c):
                    dz_slice = dz[:, i, j, :][:, np.newaxis, np.newaxis, :]
                    da_prev[:, i:i + k_h, j:j + k_w, k] += np.sum(
                        W_rot[:, :, k, :] * dz_slice, axis=3)

        # 移除填充
        return da_prev[:, 1:-1, 1:-1, :]

    @property
    def parameters(self) -> dict:
        params = {**self._parameters,
                  'model_type': 'ConvolutionalNetwork',
                  'input_shape': self.input_shape,
                  'num_classes': self.num_classes,
                  'filters': self.filters,
                  'kernel_sizes': self.kernel_sizes,
                  'pool_types': self.pool_types,
                  'activation': self.activation,
                  'use_batchnorm': self.use_batchnorm,
                  'dropout_rates': self.dropout_rates}

        # 添加注意力机制参数
        if self.use_spatial_attention:
            for i, attn in enumerate(self.attention_layers):
                params.update({f'attn_{i}_{k}': v for k, v in attn.parameters.items()})

        # 添加批归一化参数
        if self.use_batchnorm:
            for i, bn in enumerate(self.batchnorm_layers):
                params.update({f'bn_{i}_gamma': bn.gamma, f'bn_{i}_beta': bn.beta,
                               f'bn_{i}_mean': bn.running_mean, f'bn_{i}_var': bn.running_var})

        return params

    @parameters.setter
    def parameters(self, value):
        self._parameters = {k: v for k, v in value.items() if not k.startswith(('attn_', 'bn_'))}

        # 恢复注意力机制参数
        if self.use_spatial_attention:
            for i, attn in enumerate(self.attention_layers):
                attn_params = {k.split('_', 2)[2]: v for k, v in value.items()
                               if k.startswith(f'attn_{i}_')}
                attn.parameters.update(attn_params)

        # 恢复批归一化参数
        if self.use_batchnorm:
            for i, bn in enumerate(self.batchnorm_layers):
                if f'bn_{i}_gamma' in value:
                    bn.gamma = value[f'bn_{i}_gamma']
                    bn.beta = value[f'bn_{i}_beta']
                    bn.running_mean = value[f'bn_{i}_mean']
                    bn.running_var = value[f'bn_{i}_var']
