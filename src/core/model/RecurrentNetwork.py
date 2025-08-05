import numpy as np
from src.core.model.BaseModel import BaseModel
from src.core.layers.regularization import Dropout, BatchNormalization, L1Regularizer, L2Regularizer
from src.core.layers.attention import SelfAttention, MultiHeadAttention

class RecurrentNetwork(BaseModel):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 sequence_length: int, activation: str = 'tanh',
                 use_batchnorm: bool = False, dropout_rate: float = 0.0,
                 regularization: str = None, reg_strength: float = 0.01,
                 attention_type: str = None, num_heads: int = 8):
        """
        增强版循环神经网络，集成正则化和注意力机制
        :param input_dim: 输入特征维度
        :param hidden_dim: 隐藏层维度
        :param output_dim: 输出维度
        :param sequence_length: 序列长度
        :param activation: 隐藏层激活函数
        :param use_batchnorm: 是否使用批归一化
        :param dropout_rate: Dropout比率
        :param regularization: 正则化类型，'l1', 'l2' 或 None
        :param reg_strength: 正则化强度
        :param attention_type: 注意力类型，'self' 或 'multihead' 或 None
        :param num_heads: 多头注意力的头数
        """
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.sequence_length = sequence_length
        self.activation = activation
        
        # 正则化
        self.use_batchnorm = use_batchnorm
        self.dropout_rate = dropout_rate
        
        # 初始化正则化器
        if regularization == 'l1':
            self.regularizer = L1Regularizer(reg_strength)
        elif regularization == 'l2':
            self.regularizer = L2Regularizer(reg_strength)
        else:
            self.regularizer = None
        
        # 初始化层
        self.dropout_layer = Dropout(rate=dropout_rate) if dropout_rate > 0 else None
        self.batchnorm_layer = BatchNormalization() if use_batchnorm else None
        
        # 注意力机制
        self.attention_type = attention_type
        if attention_type == 'self':
            self.attention = SelfAttention(hidden_dim)
        elif attention_type == 'multihead':
            self.attention = MultiHeadAttention(hidden_dim, num_heads)
        else:
            self.attention = None
        
        # 初始化参数
        self.parameters = self._initialize_parameters()
        self.cache = {}  # 存储中间状态

    def _initialize_parameters(self) -> dict:
        """初始化RNN参数"""
        params = {}
        # 输入到隐藏层权重
        params['Wxh'] = np.random.randn(self.hidden_dim, self.input_dim) * 0.01
        # 隐藏层到隐藏层权重
        params['Whh'] = np.random.randn(self.hidden_dim, self.hidden_dim) * 0.01
        # 隐藏层到输出层权重
        params['Why'] = np.random.randn(self.output_dim, self.hidden_dim) * 0.01
        # 偏置项
        params['bh'] = np.zeros((self.hidden_dim, 1))
        params['by'] = np.zeros((self.output_dim, 1))
        
        # 初始化批归一化层
        if self.use_batchnorm:
            self.batchnorm_layer.initialize((None, self.hidden_dim))
        
        # 初始化注意力参数
        if self.attention:
            params.update({f'attn_{k}': v for k, v in self.attention.parameters.items()})
            
        return params

    def forward(self, x: np.ndarray, h0: np.ndarray = None, mask=None) -> tuple:
        """
        前向传播
        :param x: 输入序列 (sequence_length, m, input_dim)
        :param h0: 初始隐藏状态 (hidden_dim, m)
        :param mask: 注意力掩码 (sequence_length, sequence_length, m)
        :return: 输出序列和隐藏状态序列
        """
        sequence_length, m, _ = x.shape
        h = np.zeros((sequence_length, self.hidden_dim, m))
        
        # 初始隐藏状态
        h_prev = np.zeros((self.hidden_dim, m)) if h0 is None else h0
        
        for t in range(sequence_length):
            x_t = x[t].T  # (input_dim, m)
            # 计算隐藏状态
            z = np.dot(self.parameters['Wxh'], x_t) + np.dot(self.parameters['Whh'], h_prev) + self.parameters['bh']
            
            # 批归一化
            if self.use_batchnorm:
                z = self.batchnorm_layer.forward(z.T).T  # 转置以适应批归一化的维度期望
            
            # 激活函数
            if self.activation == 'tanh':
                h_t = np.tanh(z)
            elif self.activation == 'relu':
                h_t = np.maximum(0, z)
            else:
                h_t = 1 / (1 + np.exp(-z))  # sigmoid
            
            # Dropout
            if self.dropout_layer and self.dropout_rate > 0:
                h_t = self.dropout_layer.forward(h_t, True)
            
            h[t] = h_t
            h_prev = h_t
        
        # 应用注意力机制
        attn_weights = None
        if self.attention:
            # 注意力期望输入形状为 (seq_len, batch_size, dim)
            h_attn = h.transpose(0, 2, 1)  # (seq_len, m, hidden_dim)
            h_attn, attn_weights = self.attention.forward(h_attn, mask)
              # (seq_len, hidden_dim, m)
            print("注意力输出 h_attn 形状:", h_attn.shape)  # 必须是 (10, 32, 128)
        
        # 计算输出
        h_reshaped = h.transpose(0, 2, 1)
        print("h_reshaped shape:", h_reshaped.shape)  # 应为(seq_len, batch_size, hidden_dim)
        print("Why.T shape:", self.parameters['Why'].T.shape)
        y = np.matmul(h_reshaped, self.parameters['Why'].T)
        y = y.transpose(0, 2, 1)
        y += self.parameters['by']

        self.cache['x'] = x
        self.cache['h'] = h
        self.cache['h_prev'] = h_prev
        self.cache['mask'] = mask

        return y, h, attn_weights

    def compute_loss(self, y_pred, y_true):
        """计算损失，包括正则化损失"""
        m = y_true.shape[1]  # y_true形状为 (seq_len, m, output_dim)
        
        # 交叉熵损失
        exp_scores = np.exp(y_pred)
        probs = exp_scores / np.sum(exp_scores, axis=0, keepdims=True)
        loss = -np.mean(np.sum(y_true * np.log(probs + 1e-8), axis=0))
        
        # 添加正则化损失
        if self.regularizer:
            # 排除注意力参数，它们会自己处理
            rnn_params = {k: v for k, v in self.parameters.items() if not k.startswith('attn_')}
            loss += self.regularizer.compute_loss(rnn_params)
            
        return loss

    def backward(self, x: np.ndarray, y: np.ndarray, learning_rate: float, h0: np.ndarray = None) -> None:
        """反向传播(BPTT)"""
        sequence_length, m, _ = x.shape
        
        # 前向传播获取中间状态
        y_pred, h, _ = self.forward(x, h0, self.cache.get('mask'))
        
        # 初始化梯度
        dWxh = np.zeros_like(self.parameters['Wxh'])
        dWhh = np.zeros_like(self.parameters['Whh'])
        dWhy = np.zeros_like(self.parameters['Why'])
        dbh = np.zeros_like(self.parameters['bh'])
        dby = np.zeros_like(self.parameters['by'])
        
        # 输出层梯度
        exp_scores = np.exp(y_pred)
        probs = exp_scores / np.sum(exp_scores, axis=0, keepdims=True)
        dy = (probs - y) / m  # (output_dim, seq_len, m)
        dy = dy.transpose(1, 0, 2)  # (seq_len, output_dim, m)
        
        # 注意力机制反向传播
        dh = np.dot(self.parameters['Why'].T, dy.transpose(1, 0, 2))  # (hidden_dim, seq_len, m)
        dh = dh.transpose(1, 0, 2)  # (seq_len, hidden_dim, m)
        
        if self.attention:
            # 注意力期望梯度形状为 (seq_len, batch_size, dim)
            dh_attn = dh.transpose(0, 2, 1)  # (seq_len, m, hidden_dim)
            attn_grads, dh_attn = self.attention.backward(dh_attn)
            dh = dh_attn.transpose(0, 2, 1)  # (seq_len, hidden_dim, m)
            
            # 更新注意力参数
            for param_name, grad in attn_grads.items():
                self.parameters[f'attn_{param_name}'] -= learning_rate * grad
        
        # 反向传播通过时间步
        dh_next = np.zeros((self.hidden_dim, m))
        for t in reversed(range(sequence_length)):
            # 当前时间步的隐藏状态梯度
            dh_current = dh[t] + dh_next  # (hidden_dim, m)
            
            # Dropout反向
            if self.dropout_layer and self.dropout_rate > 0:
                dh_current = self.dropout_layer.backward(dh_current)
            
            # 激活函数导数
            h_t = h[t]
            if self.activation == 'tanh':
                dh_raw = dh_current * (1 - h_t ** 2)
            elif self.activation == 'relu':
                dh_raw = dh_current * (h_t > 0)
            else:
                s = h_t
                dh_raw = dh_current * s * (1 - s)
            
            # 批归一化反向
            if self.use_batchnorm:
                dh_raw = self.batchnorm_layer.backward(dh_raw.T).T  # 转置以适应批归一化
                self.batchnorm_layer.update_parameters(learning_rate)
            
            # 输入梯度
            x_t = x[t].T  # (input_dim, m)
            dWxh += np.dot(dh_raw, x_t.T)
            dWhh += np.dot(dh_raw, h[t-1].T) if t > 0 else np.zeros_like(dWhh)
            dbh += np.sum(dh_raw, axis=1, keepdims=True)
            
            dh_next = np.dot(self.parameters['Whh'].T, dh_raw)
        
        # 计算输出层梯度
        dWhy += np.dot(dy.transpose(1, 0, 2).reshape(self.output_dim, -1), 
                      h.transpose(0, 2, 1).reshape(-1, self.hidden_dim))
        dby += np.sum(dy, axis=(0, 2), keepdims=True).T
        
        # 平均梯度
        dWxh /= m
        dWhh /= m
        dWhy /= m
        dbh /= m
        
        # 添加正则化梯度
        if self.regularizer:
            dWxh += self.regularizer.compute_gradient(self.parameters['Wxh'], 'Wxh')
            dWhh += self.regularizer.compute_gradient(self.parameters['Whh'], 'Whh')
            dWhy += self.regularizer.compute_gradient(self.parameters['Why'], 'Why')
        
        # 更新参数
        self.parameters['Wxh'] -= learning_rate * dWxh
        self.parameters['Whh'] -= learning_rate * dWhh
        self.parameters['Why'] -= learning_rate * dWhy
        self.parameters['bh'] -= learning_rate * dbh
        self.parameters['by'] -= learning_rate * dby

    @property
    def parameters(self) -> dict:
        params = {** self._parameters,
                'model_type': 'RecurrentNetwork',
                'input_dim': self.input_dim,
                'hidden_dim': self.hidden_dim,
                'output_dim': self.output_dim,
                'sequence_length': self.sequence_length,
                'activation': self.activation,
                'use_batchnorm': self.use_batchnorm,
                'dropout_rate': self.dropout_rate,
                'attention_type': self.attention_type}
                
        return params
    
    @parameters.setter
    def parameters(self, value):
        # 提取RNN参数
        self._parameters = {k: v for k, v in value.items() if not k.startswith('attn_')}
        
        # 恢复注意力参数
        if self.attention:
            attn_params = {k.split('_', 1)[1]: v for k, v in value.items() if k.startswith('attn_')}
            self.attention.parameters.update(attn_params)
            
        # 恢复批归一化参数
        if self.use_batchnorm and 'bn_gamma' in value:
            self.batchnorm_layer.gamma = value['bn_gamma']
            self.batchnorm_layer.beta = value['bn_beta']
            self.batchnorm_layer.running_mean = value['bn_mean']
            self.batchnorm_layer.running_var = value['bn_var']
