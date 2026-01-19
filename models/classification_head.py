"""分类头模块"""

import torch
import torch.nn as nn
import torch.nn.init as init


class ClassificationHead(nn.Module):
    """自定义分类头，使用He初始化策略"""
    
    def __init__(self, input_dim=512, hidden_dim=256, output_dim=7, dropout=0.5):
        """
        参数:
            input_dim: 输入特征维度（CLIP的输出维度）
            hidden_dim: 隐藏层维度
            output_dim: 输出类别数
            dropout: Dropout概率
        """
        super(ClassificationHead, self).__init__()
        
        self.dropout = dropout
        
        # 定义分类头结构
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )
        
        # 使用He初始化
        self._init_weights()
    
    def _init_weights(self):
        """使用He初始化权重"""
        for layer in self.classifier:
            if isinstance(layer, nn.Linear):
                # He初始化权重
                init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
                # 偏置初始化为0
                if layer.bias is not None:
                    init.constant_(layer.bias, 0.0)
        
        print(f"  分类头使用He初始化完成")
    
    def forward(self, x):
        """前向传播"""
        return self.classifier(x)