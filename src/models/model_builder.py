#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型模块
负责CLIP模型加载和自定义分类头的实现
"""

import torch
import torch.nn as nn
import torch.nn.init as init
import open_clip


class ModelBuilder:
    """
    模型构建器类，用于创建和配置模型
    """
    
    def __init__(self, device=None):
        """
        参数:
            device: 模型设备
        """
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  模型构建器设备: {self.device}")
    
    def build_clip_model(self, 
                        clip_model_name="ViT-B-32", 
                        clip_pretrained="openai", 
                        freeze_clip=True):
        """
        构建CLIP模型
        
        参数:
            clip_model_name: CLIP模型名称
            clip_pretrained: CLIP预训练权重
            freeze_clip: 是否冻结CLIP模型
            
        返回:
            clip_model: CLIP模型
            clip_preprocess: CLIP预处理函数
            feature_dim: CLIP特征维度
        """
        print("\n加载CLIP模型...")
        print(f"  模型名称: {clip_model_name}")
        print(f"  预训练权重: {clip_pretrained}")
        
        # 创建CLIP模型
        clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
            clip_model_name, 
            pretrained=clip_pretrained,
            device=self.device
        )
        
        # 冻结CLIP模型参数
        if freeze_clip:
            for param in clip_model.parameters():
                param.requires_grad = False
            print(f"  CLIP模型已冻结")
        
        # 获取CLIP特征维度
        feature_dim = self._get_clip_feature_dim(clip_model)
        print(f"  CLIP特征维度: {feature_dim}")
        print(f"  模型设备: {next(clip_model.parameters()).device}")
        
        return clip_model, clip_preprocess, feature_dim
    
    def _get_clip_feature_dim(self, clip_model):
        """
        获取CLIP模型的特征维度
        
        参数:
            clip_model: CLIP模型
            
        返回:
            特征维度
        """
        if hasattr(clip_model, 'visual') and hasattr(clip_model.visual, 'output_dim'):
            return clip_model.visual.output_dim
        elif hasattr(clip_model, 'output_dim'):
            return clip_model.output_dim
        else:
            return 512  # 默认ViT-B-32的特征维度
    
    def build_classification_head(self, input_dim=512, hidden_dim=512, num_classes=7, dropout=0.3):
        """
        构建分类头
        
        参数:
            input_dim: 输入特征维度
            hidden_dim: 隐藏层维度
            num_classes: 输出类别数
            dropout: Dropout概率
            
        返回:
            classification_head: 分类头模型
        """
        print("\n构建分类头...")
        
        classification_head = ClassificationHead(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout
        )
        
        classification_head.to(self.device)
        print(f"  分类头结构: {classification_head}")
        print(f"  分类头设备: {next(classification_head.parameters()).device}")
        
        return classification_head
    
    def build_full_model(self, 
                        clip_model_name="ViT-B-32", 
                        clip_pretrained="openai", 
                        freeze_clip=True,
                        hidden_dim=512, 
                        num_classes=7, 
                        dropout=0.3):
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
            full_model: 完整的分类模型
            clip_preprocess: CLIP预处理函数
        """
        print("\n构建完整模型...")
        
        # 构建CLIP模型
        clip_model, clip_preprocess, feature_dim = self.build_clip_model(
            clip_model_name=clip_model_name,
            clip_pretrained=clip_pretrained,
            freeze_clip=freeze_clip
        )
        
        # 构建分类头
        classification_head = self.build_classification_head(
            input_dim=feature_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout
        )
        
        # 创建完整模型
        full_model = FullClassificationModel(
            clip_model=clip_model,
            classification_head=classification_head
        )
        
        full_model.to(self.device)
        print(f"\n✅ 完整模型构建完成")
        print(f"  模型设备: {next(full_model.parameters()).device}")
        
        return full_model, clip_preprocess


class SelfAttention(nn.Module):
    """
    自注意力层，用于增强分类头的特征学习能力
    """
    def __init__(self, dim, heads=4, dropout=0.1):
        super(SelfAttention, self).__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        
        assert self.head_dim * heads == dim, "嵌入维度必须能被头数整除"
        
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        batch_size = x.size(0)
        
        # 线性变换和多头注意力
        q = self.q(x).view(batch_size, -1, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(batch_size, -1, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(batch_size, -1, self.heads, self.head_dim).transpose(1, 2)
        
        # 注意力权重计算
        attention = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float32))
        attention = torch.softmax(attention, dim=-1)
        attention = self.dropout(attention)
        
        # 注意力输出
        out = torch.matmul(attention, v)
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.dim)
        out = self.out(out)
        
        return out.squeeze(1)


class ClassificationHead(nn.Module):
    """
    分类头模型，用于CLIP的特征输出
    
    结构：CLIP特征(512) → 全连接(1024) → BatchNorm → LeakyReLU → Dropout → 
          自注意力层 → 全连接(512) → BatchNorm → LeakyReLU → Dropout → 全连接(7)
    """
    
    def __init__(self, input_dim=512, hidden_dim=512, num_classes=7, dropout=0.4):
        """
        参数:
            input_dim: 输入特征维度
            hidden_dim: 隐藏层维度
            num_classes: 输出类别数
            dropout: Dropout概率
        """
        super(ClassificationHead, self).__init__()
        
        # 定义带有注意力机制的分类头结构
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Dropout(dropout)
        )
        
        # 添加自注意力层
        self.attention = SelfAttention(dim=1024, heads=4, dropout=dropout)
        
        self.final_layers = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
        
        # 使用He初始化
        self._init_weights()
    
    def _init_weights(self):
        """使用He初始化权重"""
        # 初始化第一部分的分类器
        for layer in self.classifier:
            if isinstance(layer, nn.Linear):
                # He初始化权重
                init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
                # 偏置初始化为0
                if layer.bias is not None:
                    init.constant_(layer.bias, 0.0)
        
        # 初始化自注意力层
        for layer in [self.attention.q, self.attention.k, self.attention.v, self.attention.out]:
            init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
            if layer.bias is not None:
                init.constant_(layer.bias, 0.0)
        
        # 初始化最终层
        for layer in self.final_layers:
            if isinstance(layer, nn.Linear):
                # He初始化权重
                init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
                # 偏置初始化为0
                if layer.bias is not None:
                    init.constant_(layer.bias, 0.0)
        
        print(f"  分类头使用He初始化完成")
    
    def forward(self, x):
        """前向传播"""
        # 第一部分特征提取
        features = self.classifier(x)
        
        # 添加注意力机制
        attention_features = self.attention(features.unsqueeze(1))
        
        # 最终分类
        outputs = self.final_layers(attention_features)
        
        return outputs


class FullClassificationModel(nn.Module):
    """
    完整的分类模型，整合CLIP和分类头
    """
    
    def __init__(self, clip_model, classification_head):
        """
        参数:
            clip_model: CLIP模型
            classification_head: 分类头模型
        """
        super(FullClassificationModel, self).__init__()
        self.clip_model = clip_model
        self.classification_head = classification_head
    
    def forward(self, x):
        """前向传播"""
        # 获取CLIP视觉特征
        if hasattr(self.clip_model, 'visual'):
            features = self.clip_model.visual(x)
        else:
            features = self.clip_model(x)
        
        # 分类
        outputs = self.classification_head(features)
        return outputs
    
    def get_clip_features(self, x):
        """仅获取CLIP特征"""
        if hasattr(self.clip_model, 'visual'):
            return self.clip_model.visual(x)
        else:
            return self.clip_model(x)
    
    def freeze_clip(self):
        """冻结CLIP模型"""
        for param in self.clip_model.parameters():
            param.requires_grad = False
        print(f"  CLIP模型已冻结")
    
    def unfreeze_clip(self, num_layers=None):
        """
        解冻CLIP模型
        
        参数:
            num_layers: 要解冻的层数（从最后开始），None表示解冻全部层
        """
        if hasattr(self.clip_model, 'visual') and hasattr(self.clip_model.visual, 'transformer'):
            transformer = self.clip_model.visual.transformer
            
            if num_layers is None:
                # 解冻全部层
                for param in transformer.parameters():
                    param.requires_grad = True
                print(f"    解冻了CLIP全部{len(transformer.resblocks)}个Transformer层")
            else:
                # 解冻最后num_layers层
                for i in range(-num_layers, 0):
                    for param in transformer.resblocks[i].parameters():
                        param.requires_grad = True
                print(f"    解冻了CLIP最后{num_layers}个Transformer层")
    
    def get_trainable_params(self):
        """
        获取可训练参数
        
        返回:
            trainable_params: 可训练参数列表
        """
        trainable_params = []
        for name, param in self.named_parameters():
            if param.requires_grad:
                trainable_params.append((name, param))
        return trainable_params


# 测试模型构建器
def test_model_builder():
    """测试模型构建器"""
    # 获取设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前设备: {device}")
    
    # 创建模型构建器
    model_builder = ModelBuilder(device=device)
    
    # 构建完整模型
    model, preprocess = model_builder.build_full_model(
        clip_model_name="ViT-B-32",
        clip_pretrained="openai",
        freeze_clip=True,
        hidden_dim=512,
        num_classes=7,
        dropout=0.3
    )
    
    # 测试模型输出
    print("\n测试模型输出...")
    dummy_input = torch.randn(4, 3, 224, 224).to(device)
    output = model(dummy_input)
    print(f"  输入形状: {dummy_input.shape}")
    print(f"  输出形状: {output.shape}")
    
    # 测试解冻功能
    print("\n测试CLIP解冻功能...")
    model.unfreeze_clip(num_layers=2)
    
    # 获取可训练参数
    trainable_params = model.get_trainable_params()
    print(f"\n可训练参数:")
    for name, param in trainable_params:
        print(f"  {name}: {param.shape}, 设备: {param.device}")
    
    print("\n✅ 模型构建器测试完成！")
    return model, preprocess


if __name__ == "__main__":
    test_model_builder()