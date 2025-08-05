import numpy as np


class SelfAttention:
    """自注意力机制"""

    def __init__(self, input_dim, attention_dim=None):
        """
        初始化自注意力层
        :param input_dim: 输入特征维度
        :param attention_dim: 注意力空间维度，默认为input_dim
        """
        self.input_dim = input_dim
        self.attention_dim = attention_dim if attention_dim else input_dim

        # 初始化参数
        self.parameters = {
            'W_q': np.random.randn(self.attention_dim, input_dim) * 0.01,  # 查询权重
            'W_k': np.random.randn(self.attention_dim, input_dim) * 0.01,  # 键权重
            'W_v': np.random.randn(self.attention_dim, input_dim) * 0.01,  # 值权重
            'W_o': np.random.randn(input_dim, self.attention_dim) * 0.01  # 输出权重
        }
        self.cache = {}  # 缓存中间结果

    def forward(self, x, mask=None):
        """
        前向传播
        :param x: 输入序列，形状为 (seq_len, batch_size, input_dim)
        :param mask: 掩码，用于掩盖填充位置，形状为 (seq_len, seq_len, batch_size)
        :return: 注意力输出，形状为 (seq_len, batch_size, input_dim)
        """
        seq_len, batch_size, _ = x.shape

        # 计算查询、键、值
        Q = np.dot(self.parameters['W_q'], x.transpose(1, 2, 0)).transpose(2, 0,
                                                                           1)  # (seq_len, batch_size, attention_dim)
        K = np.dot(self.parameters['W_k'], x.transpose(1, 2, 0)).transpose(2, 0,
                                                                           1)  # (seq_len, batch_size, attention_dim)
        V = np.dot(self.parameters['W_v'], x.transpose(1, 2, 0)).transpose(2, 0,
                                                                           1)  # (seq_len, batch_size, attention_dim)

        # 计算注意力分数
        scores = np.matmul(Q, K.transpose(0, 2, 1)) / np.sqrt(self.attention_dim)  # (seq_len, batch_size, seq_len)

        # 应用掩码（如果提供）
        if mask is not None:
            scores = scores + (mask * -1e9)

        # 计算注意力权重
        attn_weights = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)  # (seq_len, batch_size, seq_len)

        # 加权求和
        output = np.matmul(attn_weights, V)  # (seq_len, batch_size, attention_dim)

        # 线性变换得到最终输出
        output = np.dot(self.parameters['W_o'], output.transpose(1, 2, 0)).transpose(2, 0,
                                                                                     1)  # (seq_len, batch_size, input_dim)

        # 缓存用于反向传播
        self.cache['Q'] = Q
        self.cache['K'] = K
        self.cache['V'] = V
        self.cache['scores'] = scores
        self.cache['attn_weights'] = attn_weights
        self.cache['x'] = x

        return output, attn_weights

    def backward(self, dout):
        """
        反向传播
        :param dout: 上游梯度，形状为 (seq_len, batch_size, input_dim)
        :return: 梯度字典和输入的梯度
        """
        seq_len, batch_size, _ = dout.shape
        Q = self.cache['Q']
        K = self.cache['K']
        V = self.cache['V']
        attn_weights = self.cache['attn_weights']
        x = self.cache['x']

        # 计算输出权重梯度
        dW_o = np.dot(dout.transpose(1, 0, 2).reshape(batch_size * seq_len, -1).T,
                      np.matmul(attn_weights, V).transpose(1, 0, 2).reshape(batch_size * seq_len, -1))

        # 计算V的梯度
        dV = np.matmul(attn_weights.transpose(0, 2, 1), dout)  # (seq_len, batch_size, attention_dim)
        dW_v = np.dot(dV.transpose(1, 2, 0).reshape(batch_size * self.attention_dim, seq_len),
                      x.transpose(1, 0, 2).reshape(batch_size * seq_len, self.input_dim))

        # 计算注意力权重的梯度
        d_attn_weights = np.matmul(dout, V.transpose(0, 2, 1))  # (seq_len, batch_size, seq_len)

        # 计算分数的梯度
        exp_scores = np.exp(self.cache['scores'])
        sum_exp = np.sum(exp_scores, axis=-1, keepdims=True)
        d_scores = d_attn_weights * (exp_scores * sum_exp - exp_scores ** 2) / (sum_exp ** 2)  # 应用softmax导数
        d_scores = d_scores / np.sqrt(self.attention_dim)  # 反向缩放

        # 计算Q和K的梯度
        dQ = np.matmul(d_scores, K)  # (seq_len, batch_size, attention_dim)
        dK = np.matmul(d_scores.transpose(0, 2, 1), Q)  # (seq_len, batch_size, attention_dim)

        # 计算查询和键权重的梯度
        dW_q = np.dot(dQ.transpose(1, 2, 0).reshape(batch_size * self.attention_dim, seq_len),
                      x.transpose(1, 0, 2).reshape(batch_size * seq_len, self.input_dim))
        dW_k = np.dot(dK.transpose(1, 2, 0).reshape(batch_size * self.attention_dim, seq_len),
                      x.transpose(1, 0, 2).reshape(batch_size * seq_len, self.input_dim))

        # 计算输入的梯度
        dx = np.dot(self.parameters['W_q'].T, dQ.transpose(1, 2, 0)).transpose(2, 0, 1) + \
             np.dot(self.parameters['W_k'].T, dK.transpose(1, 2, 0)).transpose(2, 0, 1) + \
             np.dot(self.parameters['W_v'].T, dV.transpose(1, 2, 0)).transpose(2, 0, 1)

        # 整理梯度
        gradients = {
            'W_q': dW_q / batch_size,
            'W_k': dW_k / batch_size,
            'W_v': dW_v / batch_size,
            'W_o': dW_o / batch_size
        }

        return gradients, dx


class MultiHeadAttention:
    """多头注意力机制"""

    def __init__(self, input_dim, num_heads=8, attention_dim=None):
        """
        初始化多头注意力层
        :param input_dim: 输入特征维度
        :param num_heads: 头的数量
        :param attention_dim: 总注意力维度，默认为input_dim
        """
        self.input_dim = input_dim
        self.num_heads = num_heads
        self.attention_dim = attention_dim if attention_dim else input_dim
        self.head_dim = self.attention_dim // num_heads

        # 确保注意力维度可以被头数整除
        assert self.attention_dim % num_heads == 0, "Attention dimension must be divisible by number of heads"

        # 初始化参数
        self.parameters = {
            'W_q': np.random.randn(self.attention_dim, input_dim) * 0.01,
            'W_k': np.random.randn(self.attention_dim, input_dim) * 0.01,
            'W_v': np.random.randn(self.attention_dim, input_dim) * 0.01,
            'W_o': np.random.randn(input_dim, self.attention_dim) * 0.01
        }
        self.cache = {}

    def forward(self, x, mask=None):
        """前向传播"""
        seq_len, batch_size, _ = x.shape

        # 线性投影并分割为多个头
        Q = np.dot(self.parameters['W_q'], x.transpose(1, 2, 0)).transpose(2, 0,
                                                                           1)  # (seq_len, batch_size, attention_dim)
        K = np.dot(self.parameters['W_k'], x.transpose(1, 2, 0)).transpose(2, 0, 1)
        V = np.dot(self.parameters['W_v'], x.transpose(1, 2, 0)).transpose(2, 0, 1)

        # 分割为多个头 (seq_len, batch_size, num_heads, head_dim)
        Q = Q.reshape(seq_len, batch_size, self.num_heads, self.head_dim)
        K = K.reshape(seq_len, batch_size, self.num_heads, self.head_dim)
        V = V.reshape(seq_len, batch_size, self.num_heads, self.head_dim)

        # 转置为 (num_heads, batch_size, seq_len, head_dim)
        Q = Q.transpose(2, 1, 0, 3)
        K = K.transpose(2, 1, 0, 3)
        V = V.transpose(2, 1, 0, 3)

        # 计算注意力分数 (num_heads, batch_size, seq_len, seq_len)
        scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) / np.sqrt(self.head_dim)

        # 应用掩码
        if mask is not None:
            # 扩展掩码维度以匹配分数形状
            mask = mask.transpose(2, 0, 1)  # (batch_size, seq_len, seq_len) -> (batch_size, seq_len, seq_len)
            mask = np.expand_dims(mask, axis=0)  # (1, batch_size, seq_len, seq_len)
            scores = scores + (mask * -1e9)

        # 计算注意力权重
        attn_weights = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)

        # 加权求和 (num_heads, batch_size, seq_len, head_dim)
        output = np.matmul(attn_weights, V)

        # 拼接多个头的输出
        output = output.transpose(2, 1, 0, 3)  # (seq_len, batch_size, num_heads, head_dim)
        output = output.reshape(seq_len, batch_size, self.attention_dim)  # (seq_len, batch_size, attention_dim)

        # 缓存拼接后的输出用于反向传播
        self.cache['output_before_proj'] = output

        # 线性变换得到最终输出
        output = np.dot(self.parameters['W_o'], output.transpose(1, 2, 0)).transpose(2, 0,
                                                                                     1)  # (seq_len, batch_size, input_dim)

        # 缓存用于反向传播
        self.cache['Q'] = Q
        self.cache['K'] = K
        self.cache['V'] = V
        self.cache['scores'] = scores
        self.cache['attn_weights'] = attn_weights
        self.cache['x'] = x

        return output, attn_weights

    def backward(self, dout):
        """反向传播"""
        seq_len, batch_size, _ = dout.shape
        Q = self.cache['Q']
        K = self.cache['K']
        V = self.cache['V']
        attn_weights = self.cache['attn_weights']
        x = self.cache['x']

        # 计算输出权重梯度
        dW_o = np.dot(dout.transpose(1, 0, 2).reshape(batch_size * seq_len, -1).T,
                      self.cache['output_before_proj'].transpose(1, 0, 2).reshape(batch_size * seq_len, -1))

        # 分割梯度到多个头
        dout = np.dot(self.parameters['W_o'].T, dout.transpose(1, 2, 0)).transpose(2, 0,
                                                                                   1)  # (seq_len, batch_size, attention_dim)
        dout = dout.reshape(seq_len, batch_size, self.num_heads,
                            self.head_dim)  # (seq_len, batch_size, num_heads, head_dim)
        dout = dout.transpose(2, 1, 0, 3)  # (num_heads, batch_size, seq_len, head_dim)

        # 计算V的梯度
        dV = np.matmul(attn_weights.transpose(0, 1, 3, 2), dout)  # (num_heads, batch_size, seq_len, head_dim)

        # 计算注意力权重的梯度
        d_attn_weights = np.matmul(dout, V.transpose(0, 1, 3, 2))  # (num_heads, batch_size, seq_len, seq_len)

        # 计算分数的梯度
        exp_scores = np.exp(self.cache['scores'])
        sum_exp = np.sum(exp_scores, axis=-1, keepdims=True)
        d_scores = d_attn_weights * (exp_scores * sum_exp - exp_scores ** 2) / (sum_exp ** 2)
        d_scores = d_scores / np.sqrt(self.head_dim)

        # 计算Q和K的梯度
        dQ = np.matmul(d_scores, K)  # (num_heads, batch_size, seq_len, head_dim)
        dK = np.matmul(d_scores.transpose(0, 1, 3, 2), Q)  # (num_heads, batch_size, seq_len, head_dim)

        # 拼接多个头的梯度
        dQ = dQ.transpose(2, 1, 0, 3).reshape(seq_len, batch_size,
                                              self.attention_dim)  # (seq_len, batch_size, attention_dim)
        dK = dK.transpose(2, 1, 0, 3).reshape(seq_len, batch_size, self.attention_dim)
        dV = dV.transpose(2, 1, 0, 3).reshape(seq_len, batch_size, self.attention_dim)

        # 计算权重梯度
        dW_q = np.dot(dQ.transpose(1, 2, 0).reshape(batch_size * self.attention_dim, seq_len),
                      x.transpose(1, 0, 2).reshape(batch_size * seq_len, self.input_dim))
        dW_k = np.dot(dK.transpose(1, 2, 0).reshape(batch_size * self.attention_dim, seq_len),
                      x.transpose(1, 0, 2).reshape(batch_size * seq_len, self.input_dim))
        dW_v = np.dot(dV.transpose(1, 2, 0).reshape(batch_size * self.attention_dim, seq_len),
                      x.transpose(1, 0, 2).reshape(batch_size * seq_len, self.input_dim))

        # 计算输入的梯度
        dx = np.dot(self.parameters['W_q'].T, dQ.transpose(1, 2, 0)).transpose(2, 0, 1) + \
             np.dot(self.parameters['W_k'].T, dK.transpose(1, 2, 0)).transpose(2, 0, 1) + \
             np.dot(self.parameters['W_v'].T, dV.transpose(1, 2, 0)).transpose(2, 0, 1)

        # 整理梯度
        gradients = {
            'W_q': dW_q / batch_size,
            'W_k': dW_k / batch_size,
            'W_v': dW_v / batch_size,
            'W_o': dW_o / batch_size
        }

        return gradients, dx


class SpatialAttention:
    """空间注意力机制（用于CNN）"""

    def __init__(self, kernel_size=7):
        """
        初始化空间注意力层
        :param kernel_size: 卷积核大小
        """
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2
        self.input_channels = None  # 输入通道数，前向传播时确定

        # 初始化卷积层参数
        self.parameters = {
            'W': np.random.randn(kernel_size, kernel_size, 2, 1) * 0.01,  # 2个输入通道(avg和max), 1个输出通道
            'b': np.zeros((1, 1, 1))
        }
        self.cache = {}

    def forward(self, x):
        """
        前向传播
        :param x: 输入特征图，形状为 (batch_size, height, width, channels)
        :return: 应用注意力后的特征图
        """
        self.cache['x'] = x
        m, h, w, c = x.shape
        self.input_channels = c  # 记录输入通道数

        # 计算通道方向的平均和最大值
        avg_out = np.mean(x, axis=3, keepdims=True)  # (m, h, w, 1)
        max_out = np.max(x, axis=3, keepdims=True)  # (m, h, w, 1)
        x_cat = np.concatenate([avg_out, max_out], axis=3)  # (m, h, w, 2)

        # 卷积操作计算注意力权重
        attn_weights = np.zeros((m, h, w, 1))
        x_pad = np.pad(x_cat, ((0, 0), (self.pad, self.pad), (self.pad, self.pad), (0, 0)), mode='constant')

        for i in range(h):
            for j in range(w):
                x_slice = x_pad[:, i:i + self.kernel_size, j:j + self.kernel_size, :]
                attn_weights[:, i, j, :] = np.sum(x_slice[:, :, :, :, np.newaxis] * self.parameters['W'],
                                                  axis=(1, 2, 3)) + self.parameters['b']

        # 应用sigmoid激活
        attn_weights = 1 / (1 + np.exp(-attn_weights))  # (m, h, w, 1)

        # 应用注意力
        output = x * attn_weights  # (m, h, w, c)

        self.cache['attn_weights'] = attn_weights
        self.cache['x_cat'] = x_cat
        self.cache['x_pad'] = x_pad  # 缓存填充后的特征图用于反向传播

        return output

    def backward(self, dout):
        """反向传播：修复维度不匹配问题"""
        x = self.cache['x']
        attn_weights = self.cache['attn_weights']
        x_cat = self.cache['x_cat']
        x_pad = self.cache['x_pad']
        m, h, w, c = x.shape

        # 注意力权重梯度 (m, h, w, 1)
        # 扩展维度以匹配输入特征图的通道数，便于后续广播
        d_attn = (dout * x).sum(axis=3, keepdims=True) * attn_weights * (1 - attn_weights)

        # 卷积层梯度计算
        dW = np.zeros_like(self.parameters['W'])
        db = np.sum(d_attn, axis=(0, 1, 2), keepdims=True)  # 偏置梯度

        # 遍历每个空间位置计算权重梯度
        for i in range(h):
            for j in range(w):
                # 提取当前位置的输入切片 (m, kernel_size, kernel_size, 2)
                x_slice = x_pad[:, i:i + self.kernel_size, j:j + self.kernel_size, :]
                # 提取当前位置的梯度并扩展维度以匹配x_slice (m, 1, 1, 1) -> (m, 1, 1, 1, 1)
                d_attn_slice = d_attn[:, i, j, :][:, np.newaxis, np.newaxis, np.newaxis, :]

                # 累加梯度（通过广播机制匹配维度）
                dW += np.sum(x_slice[:, :, :, :, np.newaxis] * d_attn_slice, axis=0)

        # 平均梯度（除以批次大小）
        dW /= m

        # 输入特征图的梯度 (m, h, w, c)
        dx = dout * attn_weights

        gradients = {
            'W': dW,
            'b': db
        }

        return gradients, dx
