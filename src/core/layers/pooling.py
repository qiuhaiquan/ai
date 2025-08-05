import numpy as np

class PoolingLayer:
    """池化层实现多种池化方式"""
    def __init__(self, pool_size=(2, 2), stride=2, pool_type='max'):
        """
        初始化池化层
        :param pool_size: 池化窗口大小
        :param stride: 步长
        :param pool_type: 池化类型: 'max', 'avg', 'global_max', 'global_avg'
        """
        self.pool_size = pool_size
        self.stride = stride
        self.pool_type = pool_type
        self.cache = {}  # 存储反向传播所需信息

    def forward(self, x, training=True):
        """前向传播"""
        self.cache['x'] = x
        m, h, w, c = x.shape
        
        if self.pool_type.startswith('global'):
            # 全局池化
            if self.pool_type == 'global_max':
                return np.max(x, axis=(1, 2), keepdims=True)
            elif self.pool_type == 'global_avg':
                return np.mean(x, axis=(1, 2), keepdims=True)
        
        # 普通池化
        p_h, p_w = self.pool_size
        out_h = (h - p_h) // self.stride + 1
        out_w = (w - p_w) // self.stride + 1
        output = np.zeros((m, out_h, out_w, c))
        
        if self.pool_type == 'max':
            # 最大池化
            mask = np.zeros_like(x)  # 记录最大值位置
            for i in range(out_h):
                for j in range(out_w):
                    x_slice = x[:, i*self.stride:i*self.stride+p_h, 
                               j*self.stride:j*self.stride+p_w, :]
                    output[:, i, j, :] = np.max(x_slice, axis=(1, 2))
                    
                    # 记录最大值位置
                    max_vals = output[:, i, j, :, np.newaxis, np.newaxis]
                    mask[:, i*self.stride:i*self.stride+p_h, 
                         j*self.stride:j*self.stride+p_w, :] = (x_slice == max_vals)
            
            if training:
                self.cache['mask'] = mask
                
        elif self.pool_type == 'avg':
            # 平均池化
            for i in range(out_h):
                for j in range(out_w):
                    x_slice = x[:, i*self.stride:i*self.stride+p_h, 
                               j*self.stride:j*self.stride+p_w, :]
                    output[:, i, j, :] = np.mean(x_slice, axis=(1, 2))
                    
        elif self.pool_type == 'stochastic':
            # 随机池化
            if training:
                for i in range(out_h):
                    for j in range(out_w):
                        x_slice = x[:, i*self.stride:i*self.stride+p_h, 
                                   j*self.stride:j*self.stride+p_w, :]
                        # 计算概率分布
                        probs = x_slice / (np.sum(x_slice, axis=(1, 2), keepdims=True) + 1e-8)
                        # 展平用于采样
                        flat_probs = probs.reshape(m, -1, c)
                        # 采样
                        indices = np.array([np.random.choice(flat_probs.shape[1], p=flat_probs[b, :, c]) 
                                          for b in range(m) for c in range(c)]).reshape(m, c)
                        # 映射回原位置
                        for b in range(m):
                            for ch in range(c):
                                idx = indices[b, ch]
                                row = idx // p_w
                                col = idx % p_w
                                output[b, i, j, ch] = x_slice[b, row, col, ch]
                                # 记录采样位置
                                self.cache.setdefault('indices', {})[(i, j, b, ch)] = (row, col)
            else:
                # 测试时使用平均池化
                for i in range(out_h):
                    for j in range(out_w):
                        x_slice = x[:, i*self.stride:i*self.stride+p_h, 
                                   j*self.stride:j*self.stride+p_w, :]
                        output[:, i, j, :] = np.mean(x_slice, axis=(1, 2))
        
        return output

    def backward(self, dout):
        """反向传播"""
        x = self.cache['x']
        m, h, w, c = x.shape
        p_h, p_w = self.pool_size
        dx = np.zeros_like(x)
        
        if self.pool_type.startswith('global'):
            # 全局池化反向传播
            if self.pool_type == 'global_max':
                for i in range(h):
                    for j in range(w):
                        dx[:, i, j, :] = dout * (x[:, i, j, :] == np.max(x, axis=(1, 2), keepdims=True))
            elif self.pool_type == 'global_avg':
                dx = dout / (h * w)
            return dx
        
        # 普通池化反向传播
        out_h, out_w = dout.shape[1], dout.shape[2]
        
        if self.pool_type == 'max':
            mask = self.cache['mask']
            for i in range(out_h):
                for j in range(out_w):
                    dx[:, i*self.stride:i*self.stride+p_h, 
                       j*self.stride:j*self.stride+p_w, :] += \
                        dout[:, i:i+1, j:j+1, :] * mask[:, i*self.stride:i*self.stride+p_h, 
                                                     j*self.stride:j*self.stride+p_w, :]
                    
        elif self.pool_type == 'avg':
            for i in range(out_h):
                for j in range(out_w):
                    dx[:, i*self.stride:i*self.stride+p_h, 
                       j*self.stride:j*self.stride+p_w, :] += \
                        dout[:, i:i+1, j:j+1, :] / (p_h * p_w)
                    
        elif self.pool_type == 'stochastic':
            for i in range(out_h):
                for j in range(out_w):
                    for b in range(m):
                        for ch in range(c):
                            row, col = self.cache['indices'][(i, j, b, ch)]
                            dx[b, i*self.stride + row, j*self.stride + col, ch] += dout[b, i, j, ch]
        
        return dx
