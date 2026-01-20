"""评估工具函数"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt
import os


class FocalLoss(nn.Module):
    """
    Focal Loss实现，用于解决类别不平衡问题
    论文：https://arxiv.org/abs/1708.02002
    
    参数:
        alpha: 类别权重，None表示不使用权重
        gamma: 聚焦参数，默认2
        reduction: 损失聚合方式，默认mean
    """
    def __init__(self, alpha=None, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
        # 如果alpha是列表，转换为张量
        if alpha is not None:
            if isinstance(alpha, list):
                self.alpha = torch.tensor(alpha)
    
    def forward(self, inputs, targets):
        """
        前向传播
        
        参数:
            inputs: 模型输出的logits
            targets: 真实标签
            
        返回:
            focal_loss: Focal Loss值
        """
        # 计算交叉熵损失
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        
        # 计算概率
        pt = torch.exp(-ce_loss)
        
        # 应用聚焦参数gamma
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        # 应用类别权重alpha
        if self.alpha is not None:
            # 确保alpha与目标设备一致
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            
            # 获取对应类别的权重
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        
        # 损失聚合
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss



def train_one_epoch(model, train_loader, criterion, optimizer, augmenter=None, device=None, show_progress=True):
    """
    训练一个epoch
    
    参数:
        model: 模型
        train_loader: 训练数据加载器
        criterion: 损失函数
        optimizer: 优化器
        augmenter: 数据增强器
        device: 设备
        show_progress: 是否显示进度条
        
    返回:
        平均损失和准确率
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    
    # 初始化混合精度训练
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == "cuda")
    
    # 设置进度条
    iterator = tqdm(train_loader, disable=not show_progress)
    
    for batch_idx, batch in enumerate(iterator):
        # 处理两种情况：有半监督数据和没有半监督数据
        if len(batch) == 3:  # 半监督数据加载器（返回3个值）
            images, labels, is_labeled = batch
            
            images, labels = images.to(device), labels.to(device)
            
            # 仅对有标签的数据应用增强
            if augmenter is not None:
                labeled_mask = is_labeled.to(device)
                
                if torch.any(labeled_mask):
                    # 分离有标签和无标签数据
                    labeled_images = images[labeled_mask]
                    labeled_labels = labels[labeled_mask]
                    
                    # 应用增强
                    labeled_images, labeled_labels, _, _ = augmenter(labeled_images, labeled_labels.float())
                    
                    # 恢复批次结构
                    images[labeled_mask] = labeled_images
                    labels[labeled_mask] = labeled_labels.long()
            
            # 前向传播（混合精度）
            optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=device.type == "cuda"):
                outputs = model(images)
                
                # 计算损失（仅考虑有标签数据）
                labeled_mask = is_labeled.to(device)
                labeled_outputs = outputs[labeled_mask]
                labeled_targets = labels[labeled_mask]
                
                if len(labeled_outputs) > 0:
                    loss = criterion(labeled_outputs, labeled_targets)
            
            if len(labeled_outputs) > 0:
                # 反向传播和优化
                scaler.scale(loss).backward()
                
                # 梯度裁剪
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                scaler.step(optimizer)
                scaler.update()
            
            train_loss += loss.item() * len(labeled_outputs)
            _, predicted = labeled_outputs.max(1)
            train_total += labeled_targets.size(0)
            train_correct += predicted.eq(labeled_targets).sum().item()
        
        else:  # 普通数据加载器（返回2个值）
            images, labels = batch
            
            images, labels = images.to(device), labels.to(device)
            
            # 应用增强（如果有）
            if augmenter is not None:
                # 对所有数据应用增强
                augmenter_output = augmenter(images, labels.float())
                
                # 处理不同的返回值数量
                if len(augmenter_output) == 4:
                    images, labels, _, _ = augmenter_output
                elif len(augmenter_output) == 3:
                    images, labels, _ = augmenter_output
                
                labels = labels.long()
            
            # 前向传播（混合精度）
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                outputs = model(images)
                
                # 计算损失
                loss = criterion(outputs, labels)
            
            # 反向传播和优化
            scaler.scale(loss).backward()
            
            # 梯度裁剪
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
        
        # 更新进度条信息
        if show_progress:
            current_loss = train_loss / max(train_total, 1)
            current_acc = 100. * train_correct / max(train_total, 1)
            iterator.set_postfix({
                'Loss': f'{current_loss:.4f}',
                'Acc': f'{current_acc:.2f}%'
            })
    
    if train_total > 0:
        train_acc = 100. * train_correct / train_total
        avg_loss = train_loss / train_total
        return avg_loss, train_acc
    return 0.0, 0.0


def evaluate(model, val_loader, criterion, device=None, show_progress=True):
    """
    评估模型
    
    参数:
        model: 模型
        val_loader: 验证数据加载器
        criterion: 损失函数
        device: 设备
        show_progress: 是否显示进度条
        
    返回:
        平均损失和准确率
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        # 设置进度条
        iterator = tqdm(val_loader, disable=not show_progress)
        for images, labels in iterator:
            images, labels = images.to(device), labels.to(device)
            
            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()
            
            # 更新进度条信息
            if show_progress:
                current_loss = val_loss / max(val_total, 1)
                current_acc = 100. * val_correct / max(val_total, 1)
                iterator.set_postfix({
                    'Val_Loss': f'{current_loss:.4f}',
                    'Val_Acc': f'{current_acc:.2f}%'
                })
    
    if val_total > 0:
        val_acc = 100. * val_correct / val_total
        avg_loss = val_loss / val_total
        return avg_loss, val_acc
    return 0.0, 0.0


def plot_training_history(history, save_path=None, show=True):
    """
    绘制训练历史曲线，包括损失和准确率
    
    参数:
        history: 训练历史字典，包含'train_loss', 'val_loss', 'train_acc', 'val_acc'键
        save_path: 保存图片的路径，如果为None则不保存
        show: 是否显示图片
    """
    plt.figure(figsize=(12, 5))
    
    # 绘制损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], 'b-', linewidth=2, label='Training Loss')
    plt.plot(history['val_loss'], 'r-', linewidth=2, label='Validation Loss')
    plt.title('Loss Curve', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=12)
    plt.tight_layout()
    
    # 绘制准确率曲线
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], 'b-', linewidth=2, label='Training Accuracy')
    plt.plot(history['val_acc'], 'r-', linewidth=2, label='Validation Accuracy')
    plt.title('Accuracy Curve', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=12)
    plt.tight_layout()
    
    # 保存图片
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n📊 训练曲线已保存到: {save_path}")
    
    # 显示图片
    if show:
        plt.show()


def save_checkpoint(model, optimizer, epoch, train_loss, val_loss, val_acc, checkpoint_dir="checkpoints", filename="best_model.pth"):
    """
    保存模型检查点
    
    参数:
        model: 要保存的模型
        optimizer: 优化器
        epoch: 当前 epoch
        train_loss: 训练损失
        val_loss: 验证损失
        val_acc: 验证准确率
        checkpoint_dir: 检查点保存目录
        filename: 检查点文件名
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, filename)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_loss,
        'val_loss': val_loss,
        'val_acc': val_acc
    }
    
    torch.save(checkpoint, checkpoint_path)
    print(f"📁 检查点已保存到: {checkpoint_path}")


def load_checkpoint(model, optimizer, checkpoint_path):
    """
    加载模型检查点
    
    参数:
        model: 要加载权重的模型
        optimizer: 优化器（可选）
        checkpoint_path: 检查点文件路径
    
    返回:
        检查点信息（epoch, train_loss, val_loss, val_acc）
    """
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # 只有当optimizer不为None时才加载优化器状态
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint['epoch'], checkpoint['train_loss'], checkpoint['val_loss'], checkpoint['val_acc']

