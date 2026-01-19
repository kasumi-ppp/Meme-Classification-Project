"""模型构建器"""

import torch
import torch.nn as nn
from .clip_model import CLIPModelWrapper
from .classification_head import ClassificationHead


class ModelBuilder:
    """模型构建器，整合CLIP基础模型和分类头"""
    
    def __init__(self, device=None):
        """
        参数:
            device: 模型设备
        """
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  模型构建器设备: {self.device}")
    
    def build_model(self, 
                    clip_model_name="ViT-B-32", 
                    clip_pretrained="openai", 
                    freeze_clip=True,
                    hidden_dim=256, 
                    num_classes=7, 
                    dropout=0.5):
        """
        构建完整的分类模型
        
        参数:
            clip_model_name: CLIP模型名称
            clip_pretrained: CLIP预训练权重
            freeze_clip: 是否冻结CLIP模型
            hidden_dim: 分类头隐藏层维度
            num_classes: 输出类别数
            dropout: 分类头Dropout概率
            
        返回:
            完整的分类模型
        """
        print(f"\n构建模型...")
        
        # 1. 加载CLIP基础模型
        clip_wrapper = CLIPModelWrapper(
            model_name=clip_model_name,
            pretrained=clip_pretrained,
            freeze=freeze_clip,
            device=self.device
        )
        
        # 2. 获取CLIP模型的特征维度
        clip_feature_dim = clip_wrapper.get_feature_dim()
        print(f"  CLIP特征维度: {clip_feature_dim}")
        
        # 3. 创建分类头
        classification_head = ClassificationHead(
            input_dim=clip_feature_dim,
            hidden_dim=hidden_dim,
            output_dim=num_classes,
            dropout=dropout
        )
        classification_head.to(self.device)
        
        # 4. 创建完整模型
        model = FullClassificationModel(
            clip_wrapper=clip_wrapper,
            classification_head=classification_head
        )
        model.to(self.device)
        
        print(f"  完整模型构建完成")
        print(f"  模型设备: {next(model.parameters()).device}")
        print(f"  分类头结构: {classification_head.classifier}")
        
        return model


class FullClassificationModel(nn.Module):
    """完整的分类模型，整合CLIP和分类头"""
    
    def __init__(self, clip_wrapper, classification_head):
        """
        参数:
            clip_wrapper: CLIP模型包装器
            classification_head: 分类头模型
        """
        super(FullClassificationModel, self).__init__()
        self.clip_wrapper = clip_wrapper
        self.classification_head = classification_head
    
    def forward(self, x):
        """前向传播"""
        # 获取CLIP特征
        features = self.clip_wrapper.forward(x)
        # 分类
        outputs = self.classification_head(features)
        return outputs
    
    def get_clip_features(self, x):
        """仅获取CLIP特征"""
        return self.clip_wrapper.forward(x)