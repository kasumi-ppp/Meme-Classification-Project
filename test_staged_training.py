#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分阶段训练测试脚本
测试分阶段训练流程是否能正常运行（使用少量epoch和迭代）
"""

import torch

# 导入自定义模块
import sys
import os
# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.models.model_builder import ModelBuilder
from src.data.data_manager import DataManager, get_transforms, AdvancedAugmentation
from utils.data_utils import set_seed, get_device
from utils.evaluation_utils import train_one_epoch, evaluate


# ==============================================
# 简化的配置参数（用于测试）
# ==============================================
TEST_CONFIG = {
    # 随机种子
    "seed": 42,
    
    # 数据集配置
    "labeled_data_dir": "archive",
    "unlabeled_data_dir": "anime_emotion_images",
    "emotion_classes": ["angry", "confused", "embarrassed", "happy", "sad", "shock", "shy"],
    
    # 数据拆分比例
    "train_ratio": 0.7,
    "val_ratio": 0.15,
    "test_ratio": 0.15,
    
    # 批次大小（测试时使用较小的批次大小）
    "batch_size": 32,
    
    # 模型配置
    "clip_model_name": "ViT-B-32",
    "clip_pretrained": "openai",
    "hidden_dim": 512,
    "dropout": 0.3,
    
    # 训练配置 - 阶段1：小样本基础训练
    "stage1": {
        "num_epochs": 2,  # 只训练2个epoch进行测试
        "learning_rate": 1e-4,
        "weight_decay": 1e-5,
        "freeze_clip": True,
        "augment": True
    },
    
    # 增强配置
    "mixup_alpha": 0.2,
    "cutmix_alpha": 0.5,
    "aug_prob": 0.5
}


def test_stage1():
    """测试阶段1：小样本基础训练"""
    print("\n\n📌 测试阶段1：小样本基础训练")
    print("-" * 50)
    
    # 设置随机种子
    set_seed(TEST_CONFIG["seed"])
    
    # 获取设备
    device = get_device()
    
    # 获取数据变换
    train_transform, val_test_transform = get_transforms()
    
    # 初始化数据管理器
    print("\n1. 初始化数据管理器...")
    data_manager = DataManager(
        train_transform=train_transform,
        val_test_transform=val_test_transform
    )
    
    # 加载核心数据集
    print("\n2. 加载核心数据集...")
    data_manager.load_core_dataset(is_labeled=True)
    
    # 拆分数据集
    print("\n3. 拆分数据集...")
    train_dataset, val_dataset, test_dataset = data_manager.split_dataset(
        dataset=data_manager.core_dataset,
        train_ratio=TEST_CONFIG["train_ratio"],
        val_ratio=TEST_CONFIG["val_ratio"],
        test_ratio=TEST_CONFIG["test_ratio"]
    )
    
    # 初始化增强器
    print("\n4. 初始化增强器...")
    augmenter = AdvancedAugmentation(
        mixup_alpha=TEST_CONFIG["mixup_alpha"],
        cutmix_alpha=TEST_CONFIG["cutmix_alpha"],
        prob=TEST_CONFIG["aug_prob"],
        device=device
    )
    
    # 构建模型
    print("\n5. 构建模型...")
    model_builder = ModelBuilder(device=device)
    
    model, _ = model_builder.build_full_model(
        clip_model_name=TEST_CONFIG["clip_model_name"],
        clip_pretrained=TEST_CONFIG["clip_pretrained"],
        freeze_clip=TEST_CONFIG["stage1"]["freeze_clip"],
        hidden_dim=TEST_CONFIG["hidden_dim"],
        num_classes=len(TEST_CONFIG["emotion_classes"]),
        dropout=TEST_CONFIG["dropout"]
    )
    
    # 初始化损失函数和优化器
    print("\n6. 初始化损失函数和优化器...")
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TEST_CONFIG["stage1"]["learning_rate"],
        weight_decay=TEST_CONFIG["stage1"]["weight_decay"]
    )
    
    # 创建数据加载器
    print("\n7. 创建数据加载器...")
    train_loader, val_loader, _ = data_manager.create_dataloaders(
        batch_size=TEST_CONFIG["batch_size"]
    )
    
    # 简单训练几个epoch
    print("\n7. 测试训练流程...")
    
    for epoch in range(TEST_CONFIG["stage1"]["num_epochs"]):
        print(f"\nEpoch {epoch+1}/{TEST_CONFIG['stage1']['num_epochs']}")
        
        # 训练一个epoch
        train_loss, train_acc = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            augmenter=augmenter if TEST_CONFIG["stage1"]["augment"] else None,
            device=device
        )
        
        # 评估模型
        val_loss, val_acc = evaluate(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device
        )
        
        # 打印训练结果
        print(f"\n📊 训练结果:")
        print(f"  训练损失: {train_loss:.4f}")
        print(f"  训练准确率: {train_acc:.2f}%")
        print(f"  验证损失: {val_loss:.4f}")
        print(f"  验证准确率: {val_acc:.2f}%")
    
    print("\n✅ 阶段1测试完成！")
    return model


def test_stage2_base():
    """测试阶段2的基础功能：伪标签生成"""
    print("\n\n📌 测试阶段2基础功能：伪标签生成")
    print("-" * 50)
    
    # 设置随机种子
    set_seed(TEST_CONFIG["seed"])
    
    # 获取设备
    device = get_device()
    
    # 获取数据变换
    train_transform, val_test_transform = get_transforms()
    
    # 加载数据集
    print("\n1. 加载数据集...")
    _, unlabeled_dataset = load_datasets(
        labeled_data_dir=TEST_CONFIG["labeled_data_dir"],
        unlabeled_data_dir=TEST_CONFIG["unlabeled_data_dir"],
        classes=TEST_CONFIG["emotion_classes"],
        train_transform=train_transform,
        val_test_transform=val_test_transform
    )
    
    # 构建简单模型
    print("\n2. 构建简单模型...")
    model_builder = ModelBuilder(device=device)
    
    model = model_builder.build_model(
        clip_model_name=TEST_CONFIG["clip_model_name"],
        clip_pretrained=TEST_CONFIG["clip_pretrained"],
        freeze_clip=True,
        hidden_dim=TEST_CONFIG["hidden_dim"],
        num_classes=len(TEST_CONFIG["emotion_classes"]),
        dropout=TEST_CONFIG["dropout"]
    )
    
    # 测试伪标签生成
    print("\n3. 测试伪标签生成...")
    model.eval()
    
    # 创建无标签数据加载器
    unlabeled_loader = torch.utils.data.DataLoader(
        unlabeled_dataset,
        batch_size=TEST_CONFIG["batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    with torch.no_grad():
        for batch_idx, (images, _) in enumerate(unlabeled_loader):
            images = images.to(device)
            
            # 前向传播
            outputs = model(images)
            
            # 获取概率和预测标签
            probabilities = torch.softmax(outputs, dim=1)
            max_probs, predicted_labels = torch.max(probabilities, dim=1)
            
            # 选择高置信度的样本
            confidence_threshold = 0.95
            high_confidence_mask = max_probs >= confidence_threshold
            
            if torch.any(high_confidence_mask):
                print(f"  批次 {batch_idx+1}: 有 {torch.sum(high_confidence_mask).item()} 个高置信度样本")
                print(f"    最高置信度: {max_probs.max().item():.4f}")
                print(f"    预测标签: {predicted_labels[high_confidence_mask].cpu().numpy()}")
            else:
                print(f"  批次 {batch_idx+1}: 没有高置信度样本")
            
            # 只测试一个批次
            if batch_idx >= 0:
                break
    
    print("\n✅ 阶段2基础功能测试完成！")


def test_clip_unfreeze():
    """测试CLIP层解冻功能"""
    print("\n\n📌 测试CLIP层解冻功能")
    print("-" * 50)
    
    # 获取设备
    device = get_device()
    
    # 构建模型
    print("\n1. 构建模型...")
    model_builder = ModelBuilder(device=device)
    
    model = model_builder.build_model(
        clip_model_name=TEST_CONFIG["clip_model_name"],
        clip_pretrained=TEST_CONFIG["clip_pretrained"],
        freeze_clip=True,
        hidden_dim=TEST_CONFIG["hidden_dim"],
        num_classes=len(TEST_CONFIG["emotion_classes"]),
        dropout=TEST_CONFIG["dropout"]
    )
    
    # 检查CLIP模型是否被冻结
    print("\n2. 检查CLIP模型是否被冻结...")
    clip_model = model.clip_wrapper.model
    
    if hasattr(clip_model, 'visual') and hasattr(clip_model.visual, 'transformer'):
        transformer = clip_model.visual.transformer
        
        # 检查初始状态
        total_params = 0
        frozen_params = 0
        
        for param in transformer.parameters():
            total_params += 1
            if not param.requires_grad:
                frozen_params += 1
        
        print(f"    Transformer参数总数: {total_params}")
        print(f"    冻结的参数数: {frozen_params}")
        print(f"    可训练的参数数: {total_params - frozen_params}")
        
        # 解冻最后2层
        print("\n3. 解冻CLIP最后2层Transformer...")
        for i in range(-2, 0):
            for param in transformer.resblocks[i].parameters():
                param.requires_grad = True
        
        # 检查解冻后的状态
        total_params = 0
        frozen_params = 0
        
        for param in transformer.parameters():
            total_params += 1
            if not param.requires_grad:
                frozen_params += 1
        
        print(f"    解冻后 - Transformer参数总数: {total_params}")
        print(f"    解冻后 - 冻结的参数数: {frozen_params}")
        print(f"    解冻后 - 可训练的参数数: {total_params - frozen_params}")
    
    print("\n✅ CLIP层解冻功能测试完成！")


def main():
    """主测试函数"""
    print("🚀 分阶段训练测试开始")
    
    # 测试阶段1：小样本基础训练
    test_stage1()
    
    # 测试阶段2的基础功能：伪标签生成
    test_stage2_base()
    
    # 测试CLIP层解冻功能
    test_clip_unfreeze()
    
    print("\n🎉 所有测试完成！")
    print("\n📋 测试总结:")
    print("  1. 阶段1：小样本基础训练 ✓ 正常运行")
    print("  2. 阶段2基础功能：伪标签生成 ✓ 正常运行")
    print("  3. CLIP层解冻功能 ✓ 正常运行")
    print("\n💡 建议:")
    print("  - 分阶段训练脚本可以正常运行")
    print("  - 可以开始进行大规模训练")
    print("  - 训练时请根据实际情况调整参数")


if __name__ == "__main__":
    main()