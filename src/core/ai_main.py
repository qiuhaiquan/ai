from src.core.model.ConvolutionalNetwork import ConvolutionalNetwork
from src.core.model.RecurrentNetwork import RecurrentNetwork

class ModelFactory:
    """模型工厂，用于创建不同类型的模型"""
    
    @staticmethod
    def create_model(model_type: str, **kwargs):
        """
        创建指定类型的模型
        :param model_type: 模型类型: 'cnn', 'rnn'
        :param kwargs: 模型参数
        :return: 模型实例
        """
        if model_type == 'cnn':
            return ConvolutionalNetwork(** kwargs)
        elif model_type == 'rnn':
            return RecurrentNetwork(**kwargs)
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")
