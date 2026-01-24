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
                        dropout=0.3,
                        use_prompt=False,
                        emotion_prompts=None):
        """
        构建完整的分类模型
        
        参数:
            clip_model_name: CLIP模型名称
            clip_pretrained: CLIP预训练权重
            freeze_clip: 是否冻结CLIP模型
            hidden_dim: 分类头隐藏层维度
            num_classes: 输出类别数
            dropout: 分类头Dropout概率
            use_prompt: 是否使用提示词增强
            emotion_prompts: 情感提示词列表（仅当use_prompt=True时需要）
            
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
        if use_prompt and emotion_prompts:
            print("\n🔧 使用基于提示词增强的分类模型...")
            
            # 获取CLIP文本编码器
            import open_clip
            tokenizer = open_clip.get_tokenizer(clip_model_name)
            
            # 创建基于提示词增强的模型
            full_model = PromptEnhancedClassificationModel(
                clip_model=clip_model,
                classification_head=classification_head,
                emotion_prompts=emotion_prompts,
                tokenizer=tokenizer,
                device=self.device
            )
        else:
            # 创建普通分类模型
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
    增强版分类头模型，用于CLIP的特征输出
    
    结构：CLIP特征(512) → 全连接(1024) → BatchNorm → GELU → Dropout → 
          多头自注意力层 → 全连接(512) → BatchNorm → GELU → Dropout → 全连接(6)
    """
    
    def __init__(self, input_dim=512, hidden_dim=1024, num_classes=6, dropout=0.5):
        """
        参数:
            input_dim: 输入特征维度
            hidden_dim: 隐藏层维度
            num_classes: 输出类别数
            dropout: Dropout概率
        """
        super(ClassificationHead, self).__init__()
        
        # 增强版特征提取器
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # 多头自注意力层
        self.attention = nn.MultiheadAttention(hidden_dim, 8, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        
        # 最终分类层
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
        
        # 使用He初始化
        self._init_weights()
    
    def _init_weights(self):
        """使用He初始化权重"""
        # 初始化特征提取器
        for layer in self.feature_extractor:
            if isinstance(layer, nn.Linear):
                # He初始化权重
                init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
                # 偏置初始化为0
                if layer.bias is not None:
                    init.constant_(layer.bias, 0.0)
        
        # 初始化多头自注意力层
        if hasattr(self.attention, 'in_proj_weight'):
            init.kaiming_normal_(self.attention.in_proj_weight, mode='fan_in', nonlinearity='relu')
        if hasattr(self.attention, 'out_proj'):
            init.kaiming_normal_(self.attention.out_proj.weight, mode='fan_in', nonlinearity='relu')
            if self.attention.out_proj.bias is not None:
                init.constant_(self.attention.out_proj.bias, 0.0)
        
        # 初始化分类器
        for layer in self.classifier:
            if isinstance(layer, nn.Linear):
                # He初始化权重
                init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
                # 偏置初始化为0
                if layer.bias is not None:
                    init.constant_(layer.bias, 0.0)
        
        print(f"  增强版分类头使用He初始化完成")
    
    def forward(self, x):
        """前向传播"""
        # 特征提取
        features = self.feature_extractor(x)
        
        # 应用多头自注意力
        features = features.unsqueeze(1)  # 添加序列维度
        attn_output, _ = self.attention(features, features, features)
        attended_features = self.norm(features + attn_output)
        attended_features = attended_features.squeeze(1)
        
        # 最终分类
        outputs = self.classifier(attended_features)
        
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


class PromptEnhancedClassificationModel(nn.Module):
    """
    基于提示词增强的分类模型，整合CLIP的视觉和文本特征
    """
    
    def __init__(self, clip_model, classification_head, emotion_prompts, tokenizer, device):
        """
        参数:
            clip_model: CLIP模型
            classification_head: 分类头模型
            emotion_prompts: 情感提示词列表
            tokenizer: CLIP文本编码器
            device: 设备
        """
        super(PromptEnhancedClassificationModel, self).__init__()
        self.clip_model = clip_model
        self.classification_head = classification_head
        self.tokenizer = tokenizer
        self.device = device
        
        # 预生成情感提示词的文本嵌入
        self.prompt_embeddings = self._generate_prompt_embeddings(emotion_prompts)
        
        # 动态获取CLIP特征维度
        self.clip_feature_dim = self._get_clip_feature_dim()
        
        # 增强版特征融合层
        self.fusion_layer = nn.Sequential(
            nn.Linear(self.clip_feature_dim + self.clip_feature_dim, self.clip_feature_dim * 2),
            nn.BatchNorm1d(self.clip_feature_dim * 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(self.clip_feature_dim * 2, self.clip_feature_dim),
            nn.BatchNorm1d(self.clip_feature_dim),
            nn.GELU()
        )
    
    def _get_clip_feature_dim(self):
        """
        获取CLIP模型的特征维度
        
        返回:
            feature_dim: CLIP特征维度
        """
        if hasattr(self.clip_model, 'visual') and hasattr(self.clip_model.visual, 'output_dim'):
            return self.clip_model.visual.output_dim
        elif hasattr(self.clip_model, 'output_dim'):
            return self.clip_model.output_dim
        else:
            return 768  # 默认ViT-L-14-336的特征维度
    
    def _generate_prompt_embeddings(self, emotion_prompts):
        """
        生成情感提示词的文本嵌入
        
        参数:
            emotion_prompts: 情感提示词列表
            
        返回:
            prompt_embeddings: 情感提示词的文本嵌入
        """
        print("\n📝 生成情感提示词嵌入...")
        
        # 编码文本
        text_inputs = self.tokenizer(emotion_prompts).to(self.device)
        
        with torch.no_grad():
            if hasattr(self.clip_model, 'encode_text'):
                text_embeddings = self.clip_model.encode_text(text_inputs)
            else:
                text_embeddings = self.clip_model(text_inputs)
        
        # 归一化
        text_embeddings /= text_embeddings.norm(dim=-1, keepdim=True)
        
        print(f"  已生成 {len(emotion_prompts)} 个情感提示词嵌入")
        return text_embeddings
    
    def forward(self, x):
        """前向传播"""
        # 获取CLIP视觉特征
        if hasattr(self.clip_model, 'visual'):
            visual_features = self.clip_model.visual(x)
        else:
            visual_features = self.clip_model(x)
        
        # 获取CLIP视觉特征的均值
        batch_size = visual_features.shape[0]
        prompt_embeddings = self.prompt_embeddings.repeat(batch_size, 1, 1)
        visual_features_expanded = visual_features.unsqueeze(1).repeat(1, self.prompt_embeddings.shape[0], 1)
        
        # 计算视觉特征与每个提示词嵌入的相似度
        similarity = torch.cosine_similarity(visual_features_expanded, prompt_embeddings, dim=-1)
        
        # 注意力加权的提示词嵌入
        attention_weights = torch.softmax(similarity, dim=1).unsqueeze(-1)
        weighted_prompt_embeddings = torch.sum(attention_weights * prompt_embeddings, dim=1)
        
        # 融合视觉特征和加权的提示词嵌入
        fused_features = torch.cat([visual_features, weighted_prompt_embeddings], dim=1)
        fused_features = self.fusion_layer(fused_features)  # 注意：融合层已经包含激活函数
        
        # 添加残差连接，提高特征流动和模型稳定性
        fused_features = fused_features + visual_features
        
        # 分类
        outputs = self.classification_head(fused_features)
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