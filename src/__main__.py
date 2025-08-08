from src.core.ai_main import ModelFactory
import numpy as np
from tensorflow.keras.datasets import mnist

def main():
    # 1. 卷积神经网络示例（带注意力和正则化）
    cnn = ModelFactory.create_model(
        'cnn',
        input_shape=(28, 28, 1),  # MNIST图像尺寸
        num_classes=10,           # 10个数字类别
        filters=[32, 64, 128],    # 卷积层滤波器数量
        kernel_sizes=[(3,3), (3,3), (3,3)],  # 卷积核大小
        pool_sizes=[(2, 2), (2, 2), (1, 1)],  # 新增：3个池化窗口大小（与上面列表长度一致）
        pool_types=['max', 'avg', 'global_avg'],  # 混合池化方式
        activation='relu',
        use_batchnorm=True,       # 使用批归一化
        dropout_rates=[0.25, 0.25, 0.5],  # Dropout比率
        regularization='l2',     # L2正则化
        reg_strength=0.001,
        use_spatial_attention=True  # 使用空间注意力
    )
    
    # 测试CNN前向传播
    cnn_input = np.random.randn(32, 28, 28, 1)  # 32个样本
    cnn_output = cnn.forward(cnn_input, training=True)
    print(f"CNN输出形状: {cnn_output.shape}")  # 应为 (32, 10)
    
    # 2. 循环神经网络示例（带多头注意力）
    rnn = ModelFactory.create_model(
        'rnn',
        input_dim=50,             # 词向量维度
        hidden_dim=128,           # 隐藏层维度
        output_dim=20,            # 输出类别数
        sequence_length=10,       # 序列长度
        activation='tanh',
        use_batchnorm=True,       # 使用批归一化
        dropout_rate=0.3,         # Dropout比率
        regularization='l1',      # L1正则化
        reg_strength=0.0001,
        attention_type='multihead',  # 使用多头注意力
        num_heads=4               # 4个头
    )
    
    # 测试RNN前向传播
    rnn_input = np.random.randn(10, 32, 50)  # (序列长度, 样本数, 特征维度)
    rnn_output, _, attn_weights = rnn.forward(rnn_input)
    print(f"RNN输出形状: {rnn_output.shape}")  # 应为 (10, 20, 32)
    print(f"注意力权重形状: {attn_weights.shape}")  # 应为 (4, 32, 10, 10)
    
    # 3. 简单训练循环示例
    print("\n开始简单训练演示...")
    for epoch in range(100):
        # CNN训练步骤
        cnn_forward = cnn.forward(cnn_input, training=True)
        cnn_labels = np.eye(10)[np.random.randint(0, 10, size=32)]  # 随机标签
        cnn_loss = cnn.compute_loss(cnn_forward, cnn_labels)
        cnn.backward(cnn_input, cnn_labels, learning_rate=0.001)
        
        # RNN训练步骤
        rnn_forward, _, _ = rnn.forward(rnn_input)
        rnn_labels = np.eye(20)[np.random.randint(0, 20, size=(10, 32))]  # 随机标签
        rnn_loss = rnn.compute_loss(rnn_forward, rnn_labels)
        rnn.backward(rnn_input, rnn_labels, learning_rate=0.001)
        
        print(f"Epoch {epoch+1}, CNN Loss: {cnn_loss:.4f}, RNN Loss: {rnn_loss:.4f}")

if __name__ == "__main__":
    main()
