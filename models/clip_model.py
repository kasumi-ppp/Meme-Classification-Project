"""CLIP模型包装器"""

import torch
import open_clip


class CLIPModelWrapper:
    """CLIP模型包装器，负责加载和管理CLIP基础模型"""
    
    def __init__(self, model_name="ViT-B-32", pretrained="openai", freeze=True, device=None):
        """
        参数:
            model_name: CLIP模型名称
            pretrained: 预训练权重
            freeze: 是否冻结CLIP模型参数
            device: 模型设备
        """
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 加载CLIP模型
        self.model, self.preprocess = self._load_clip_model()
        
        # 冻结模型参数
        if freeze:
            self._freeze_model()
    
    def _load_clip_model(self):
        """加载CLIP模型"""
        print(f"  加载CLIP模型: {self.model_name}")
        print(f"  预训练权重: {self.pretrained}")
        
        # 创建CLIP模型
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.model_name, 
            pretrained=self.pretrained,
            device=self.device
        )
        
        return model, preprocess
    
    def _freeze_model(self):
        """冻结CLIP模型参数"""
        # 冻结整个CLIP模型
        for param in self.model.parameters():
            param.requires_grad = False
        
        print(f"  CLIP模型已冻结")
    
    def get_feature_dim(self):
        """获取CLIP模型的特征维度"""
        # 根据不同CLIP模型获取特征维度
        if hasattr(self.model, 'visual') and hasattr(self.model.visual, 'output_dim'):
            return self.model.visual.output_dim
        elif hasattr(self.model, 'output_dim'):
            return self.model.output_dim
        else:
            return 512  # 默认ViT-B-32的特征维度
    
    def forward(self, x):
        """前向传播"""
        # 只获取视觉特征
        if hasattr(self.model, 'visual'):
            return self.model.visual(x)
        else:
            return self.model(x)
    
    def get_model(self):
        """获取CLIP模型"""
        return self.model
    
    def get_preprocess(self):
        """获取CLIP的预处理函数"""
        return self.preprocess
    
    def to(self, device):
        """移动模型到指定设备"""
        self.device = device
        self.model.to(device)
        return self