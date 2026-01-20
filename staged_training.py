#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分阶段训练脚本
实现了三阶段训练策略：
1. 小样本基础训练
2. 半监督迭代训练
3. 全模型微调
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix, classification_report
import time
import math

# 导入自定义模块
import sys
import os
# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.models.model_builder import ModelBuilder
from src.data.data_manager import DataManager, get_transforms, AdvancedAugmentation
from utils.data_utils import set_seed, get_device, calculate_class_weights, print_gpu_usage
from utils.evaluation_utils import train_one_epoch, evaluate, save_checkpoint, load_checkpoint, plot_training_history, FocalLoss
from torch.utils.data import DataLoader, Dataset


# 创建自定义数据集用于伪标签
class PseudoLabelDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx].item()

# 创建自定义数据集用于合并
class MergedDataset(Dataset):
    def __init__(self, dataset1, dataset2, dataset1_weight=1.0):
        """
        合并两个数据集，并支持为第一个数据集设置权重
        
        参数:
            dataset1: 第一个数据集（原始标记数据）
            dataset2: 第二个数据集（伪标签数据）
            dataset1_weight: 第一个数据集的权重（默认1.0，设置>1可提高其采样概率）
        """
        self.dataset1 = dataset1
        self.dataset2 = dataset2
        self.dataset1_weight = dataset1_weight
        
        # 创建样本索引列表，根据权重重复第一个数据集的样本
        self.sample_indices = []
        
        # 添加第一个数据集的样本，根据权重重复
        for i in range(len(dataset1)):
            # 根据权重添加样本，权重越大，添加次数越多
            for _ in range(int(self.dataset1_weight)):
                self.sample_indices.append((i, True))  # True表示来自dataset1
        
        # 添加第二个数据集的样本
        for i in range(len(dataset2)):
            self.sample_indices.append((i, False))  # False表示来自dataset2

    def __len__(self):
        return len(self.sample_indices)

    def __getitem__(self, idx):
        sample_idx, is_dataset1 = self.sample_indices[idx]
        if is_dataset1:
            return self.dataset1[sample_idx]
        else:
            return self.dataset2[sample_idx]


# ==============================================
# 配置参数
# ==============================================
CONFIG = {
    # 随机种子
    "seed": 42,
    
    # 数据集配置
    "labeled_data_dir": "memes",
    "unlabeled_data_dir": "anime_emotion_images",
    "emotion_classes": ["angry", "confused", "happy", "like", "sad", "see", "shy", "sigh", "surprised"],
    
    # 提示词配置 - 增强版，添加视觉描述和层次化结构
    "use_prompt": True,
    "emotion_prompts": [
        "angry anime character, furious expression, frowning eyebrows, sharp piercing eyes, clenched teeth, annoyed look, aggressive posture",
        "confused anime character, puzzled expression, tilted head, questioning eyes, uncertain look, bewildered face, furrowed brows",
        "very happy anime character, wide smile, cheerful expression, bright sparkling eyes, laughing with open mouth, joyful demeanor, energetic pose",
        "anime character showing like, heart-shaped eyes, thumbs up gesture, warm smile, approval expression, love and appreciation",
        "sad anime character, teary eyes, downcast gaze, crying face, depressed expression, melancholy look, sorrowful demeanor",
        "anime character watching carefully, focused expression, curious eyes, staring intently, observing with attention, careful look",
        "shy anime character, blushing cheeks, embarrassed expression, looking away shyly, timid demeanor, bashful smile, modest posture",
        "anime character sighing, helpless expression, tired eyes, exhausted look, weary demeanor, resigned posture, defeated expression",
        "surprised anime character, wide eyes, open mouth, shocked expression, astonished look, amazed eyes, unexpected reaction"
    ],
    
    # 数据拆分比例
    "train_ratio": 0.7,
    "val_ratio": 0.15,
    "test_ratio": 0.15,
    
    # 批次大小（增加到64以提高半监督迭代速度）
    "batch_size": 64,
    
    # 模型配置 - 恢复原始大模型配置
    "clip_model_name": "ViT-L-14-336",  # 恢复原始大模型
    "clip_pretrained": "openai",
    "hidden_dim": 1024,  # 恢复原始维度
    "dropout": 0.4,  # 增加dropout率，提高正则化效果
    
    # 训练配置 - 阶段1：小样本基础训练
    "stage1": {
        "num_epochs": 30,
        "learning_rate": 1e-4,  # 降低学习率，适配更大模型
        "weight_decay": 5e-5,  # 增加权重衰减，提高正则化效果
        "freeze_clip": True,
        "augment": True
    },
    
    # 训练配置 - 阶段2：半监督迭代训练
    "stage2": {
        "num_iterations": 3,  # 增加迭代次数
        "initial_confidence": 0.75,  # 降低初始置信度阈值
        "final_confidence": 0.60,  # 降低最终置信度阈值
        "learning_rate": 1e-5,
        "weight_decay": 5e-5,  # 增加权重衰减，提高正则化效果
        "freeze_clip": True,  # 将在训练中解冻最后2层
        "augment": True
    },
    
    # 训练配置 - 阶段3：全模型微调
    "stage3": {
        "num_epochs": 15,
        "learning_rate": 5e-6,
        "weight_decay": 5e-5,  # 增加权重衰减，提高正则化效果
        "freeze_clip": False,  # 解冻全部层
        "augment": True
    },
    
    # 增强配置
    "mixup_alpha": 0.2,
    "cutmix_alpha": 0.5,
    "aug_prob": 0.7,
    
    # 断点续传配置
    "resume_training": True,  # 是否启用断点续传
    "checkpoint_dir": "checkpoints",  # 检查点保存目录
    "resume_stage": None,  # 从哪个阶段恢复，None表示自动检测
    
    # 可视化配置
    "plot_training_curve": True,  # 是否绘制训练曲线
    "save_plot_path": "results/training_curve.png",  # 训练曲线保存路径
    
    # 显存优化配置 - 提高显存利用率
    "ram_optimization": {
        "data_loader_ram": {
            "num_workers": 4,  # 增加worker数量，提高CPU并行处理能力
            "prefetch_factor": 2,  # 增加预加载批次，减少GPU等待
            "pin_memory": True,  # 启用pin_memory，加速CPU到GPU的数据传输
        },
        "model_ram": {
            "gradient_checkpointing": False,  # 禁用梯度检查点，提高显存使用和训练速度
        },
        "training_ram": {
            "mixed_precision": True,  # 保持混合精度，平衡显存和精度
            "empty_cache": False,  # 减少清理频率，提高训练效率
        }
    }
}


# ==============================================
# 分阶段训练类
# ==============================================
class StagedTrainer:
    """分阶段训练器"""
    
    def __init__(self, config):
        """
        参数:
            config: 配置字典
        """
        self.config = config
        self.device = get_device()
        self.augmenter = None
        self.class_weights = None
        
        # 初始化数据组件 - 提升分辨率到336x336以提高性能和显存利用率
        self.train_transform, self.val_test_transform = get_transforms(image_size=336)
        
        # 初始化训练历史记录
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }
        
        # 断点续传相关
        self.resume_info = {
            'stage': None,
            'iteration': 0,
            'epoch': 0,
            'model_path': None,
            'optimizer_path': None
        }
        
        print(f"\n🚀 分阶段训练器初始化完成")
        print(f"  设备: {self.device}")
        print(f"  类别数: {len(config['emotion_classes'])}")
        print(f"  断点续传: {'已启用' if config.get('resume_training', False) else '已禁用'}")
    
    def prepare_data(self):
        """准备数据集"""
        print("\n1. 准备数据集...")
        
        # 初始化数据管理器
        self.data_manager = DataManager(
            train_transform=self.train_transform,
            val_test_transform=self.val_test_transform
        )
        
        # 加载核心数据集
        self.data_manager.load_core_dataset(is_labeled=True)
        
        # 加载半监督数据集
        self.data_manager.load_semi_dataset(is_labeled=False)
        
        # 拆分数据集
        self.train_dataset, self.val_dataset, self.test_dataset = self.data_manager.split_dataset(
            dataset=self.data_manager.core_dataset,
            train_ratio=self.config["train_ratio"],
            val_ratio=self.config["val_ratio"],
            test_ratio=self.config["test_ratio"]
        )
        
        # 初始化增强器
        self.augmenter = AdvancedAugmentation(
            mixup_alpha=self.config["mixup_alpha"],
            cutmix_alpha=self.config["cutmix_alpha"],
            prob=self.config["aug_prob"],
            device=self.device
        )
        
        # 计算类别权重
        train_labels = [self.data_manager.core_dataset.labels[i] for i in self.train_dataset.indices]
        self.class_weights = calculate_class_weights(train_labels, num_classes=len(self.config["emotion_classes"]))
        self.class_weights = self.class_weights.to(self.device)
    
    def build_model(self, freeze_clip=True):
        """构建模型"""
        print("\n构建模型...")
        
        model_builder = ModelBuilder(device=self.device)
        
        model, _ = model_builder.build_full_model(
            clip_model_name=self.config["clip_model_name"],
            clip_pretrained=self.config["clip_pretrained"],
            freeze_clip=freeze_clip,
            hidden_dim=self.config["hidden_dim"],
            num_classes=len(self.config["emotion_classes"]),
            dropout=self.config["dropout"],
            use_prompt=self.config["use_prompt"],
            emotion_prompts=self.config["emotion_prompts"]
        )
        
        # 启用梯度检查点以减少内存使用
        if self.config["ram_optimization"]["model_ram"]["gradient_checkpointing"]:
            print("🔧 启用梯度检查点以优化内存使用...")
            # 使用PyTorch的梯度检查点功能
            try:
                import torch.utils.checkpoint as checkpoint
                if hasattr(model, 'clip_model') and hasattr(model.clip_model, 'visual'):
                    # 对CLIP视觉模型的每个层应用梯度检查点
                    for layer in model.clip_model.visual.transformer.resblocks:
                        layer.gradient_checkpointing = True
                print("✅ 梯度检查点已启用")
            except Exception as e:
                print(f"⚠️  无法启用梯度检查点: {e}")
        
        return model
    
    def stage1_small_sample_training(self):
        """阶段1：小样本基础训练"""
        print("\n\n📌 阶段1：小样本基础训练")
        print("-" * 50)
        
        # 构建模型
        model = self.build_model(freeze_clip=self.config["stage1"]["freeze_clip"])
        
        # 显示GPU使用情况
        print_gpu_usage()
        
        # 初始化损失函数和优化器
        # 使用FocalLoss代替交叉熵损失，解决类别不平衡问题
        criterion = FocalLoss(alpha=self.class_weights, gamma=2, reduction='mean')
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.config["stage1"]["learning_rate"],
            weight_decay=self.config["stage1"]["weight_decay"]
        )
        
        # 创建学习率调度器
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 
            mode='min',
            factor=0.5,
            patience=3,
            verbose=True
        )
        
        # 创建数据加载器
        train_loader, val_loader, _ = self.data_manager.create_dataloaders(
            batch_size=self.config["batch_size"],
            num_workers=self.config["ram_optimization"]["data_loader_ram"]["num_workers"],
            prefetch_factor=self.config["ram_optimization"]["data_loader_ram"]["prefetch_factor"],
            pin_memory=self.config["ram_optimization"]["data_loader_ram"]["pin_memory"]
        )
        
        # 训练模型
        best_val_f1 = 0.0
        patience = 3
        patience_counter = 0
        
        # 添加早停机制
        best_val_f1 = 0.0
        patience = 5
        patience_counter = 0
        
        for epoch in range(self.config["stage1"]["num_epochs"]):
            print(f"\nEpoch {epoch+1}/{self.config['stage1']['num_epochs']}")
            
            # 训练一个epoch，控制进度条显示
            train_loss, train_acc = train_one_epoch(
                model=model,
                train_loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                augmenter=self.augmenter if self.config["stage1"]["augment"] else None,
                device=self.device,
                show_progress=True
            )
            
            # 评估模型，控制进度条显示
            val_loss, val_acc = evaluate(
                model=model,
                val_loader=val_loader,
                criterion=criterion,
                device=self.device,
                show_progress=False
            )
            
            # 计算F1分数
            val_f1 = self.calculate_f1_score(model, val_loader)
            
            # 更新学习率调度器
            scheduler.step(val_loss)
            
            # 记录训练历史
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            
            # 简化输出，只显示关键信息
            print(f"  ✅ 完成 | 损失: {train_loss:.4f} → {val_loss:.4f} | 准确率: {train_acc:.2f}% → {val_acc:.2f}% | F1: {val_f1:.4f}")
            
            # 早停策略
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                patience_counter = 0
                # 保存最佳模型
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch+1,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    val_acc=val_acc,
                    checkpoint_dir="checkpoints",
                    filename="stage1_best_model.pth"
                )
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\n⏸️  早停：连续{patience}个epoch无F1分数提升")
                    break
        
        # 加载最佳模型
        load_checkpoint(model, None, "checkpoints/stage1_best_model.pth")
        
        print(f"\n✅ 阶段1训练完成！")
        print(f"  最佳验证F1分数: {best_val_f1:.4f}")
        
        return model
    
    def stage2_semi_supervised_training(self, base_model):
        """阶段2：半监督迭代训练"""
        print("\n\n📌 阶段2：半监督迭代训练")
        print("-" * 50)
        
        current_model = base_model
        confidence_step = (self.config["stage2"]["initial_confidence"] - self.config["stage2"]["final_confidence"]) / (self.config["stage2"]["num_iterations"] - 1)
        
        # 确定起始迭代
        start_iteration = self.resume_info.get('iteration', 0)
        total_iterations = self.config['stage2']['num_iterations']
        
        # 如果起始迭代已经等于或超过总迭代数，跳过阶段2
        if start_iteration >= total_iterations:
            print(f"  ✅ 阶段2迭代已完成 (起始迭代: {start_iteration+1} ≥ 总迭代数: {total_iterations})")
            print("  直接进入阶段3训练")
            return current_model
            
        print(f"  开始迭代: {start_iteration+1} | 总迭代数: {total_iterations}")
        
        for iteration in range(start_iteration, total_iterations):
            print(f"\n迭代 {iteration+1}/{self.config['stage2']['num_iterations']}")
            
            # 计算当前置信度阈值
            current_confidence = self.config["stage2"]["initial_confidence"] - (iteration * confidence_step)
            print(f"  当前置信度阈值: {current_confidence:.4f}")
            print(f"  半监督数据集大小: {len(self.data_manager.semi_dataset)} 张图片")
            
            # 1. 伪标签生成
            print("  生成伪标签...")
            high_confidence_dataset = self.generate_pseudo_labels(
                model=current_model,
                confidence_threshold=current_confidence
            )
            
            if len(high_confidence_dataset) == 0:
                print("  警告：没有足够高置信度的伪标签样本")
                continue
            
            print(f"  选择的伪标签样本数: {len(high_confidence_dataset)}")
            
            # 2. 数据合并
            print("  合并数据集...")
            merged_dataset = self.merge_datasets(
                self.data_manager.core_dataset,
                self.train_dataset.indices,
                high_confidence_dataset
            )
            
            print(f"  合并后训练集大小: {len(merged_dataset)}")
            
            # 3. 模型微调
            print("  微调模型...")
            
            # 切换到微调阶段专用增强策略
            self.data_manager.set_finetuning_transform(image_size=336)
            
            # 创建数据加载器
            train_loader = DataLoader(
                merged_dataset,
                batch_size=self.config["batch_size"],
                shuffle=True,
                num_workers=self.config["ram_optimization"]["data_loader_ram"]["num_workers"],  # 使用配置的worker数量
                pin_memory=self.config["ram_optimization"]["data_loader_ram"]["pin_memory"],
                prefetch_factor=self.config["ram_optimization"]["data_loader_ram"]["prefetch_factor"]
            )
            
            val_loader = DataLoader(
                self.val_dataset,
                batch_size=self.config["batch_size"],
                shuffle=False,
                num_workers=0,  # 改为0使用单进程加载
                pin_memory=True
            )
            
            # 解冻CLIP最后2层Transformer
            print("  解冻CLIP最后2层Transformer...")
            self.unfreeze_clip_layers(current_model, num_layers=2)
            
            # 初始化优化器
            optimizer = optim.AdamW(
                current_model.parameters(),
                lr=self.config["stage2"]["learning_rate"],
                weight_decay=self.config["stage2"]["weight_decay"]
            )
            
            # 创建学习率调度器 - 使用CosineAnnealingWarmRestarts获得更精细的学习率调整
            scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, 
                T_0=2,  # 第一个周期长度
                T_mult=1,  # 后续周期长度保持不变
                eta_min=1e-7,  # 最小学习率
                verbose=True
            )
            
            # 使用FocalLoss代替交叉熵损失，解决类别不平衡问题
            criterion = FocalLoss(alpha=self.class_weights, gamma=2, reduction='mean')
            
            # 微调模型
            for epoch in range(2):  # 每轮迭代训练2个epoch
                print(f"    Epoch {epoch+1}/2")
                
                # 训练一个epoch，控制进度条显示
                train_loss, train_acc = train_one_epoch(
                    model=current_model,
                    train_loader=train_loader,
                    criterion=criterion,
                    optimizer=optimizer,
                    augmenter=self.augmenter if self.config["stage2"]["augment"] else None,
                    device=self.device,
                    show_progress=True
                )
                
                # 评估模型，控制进度条显示
                val_loss, val_acc = evaluate(
                    model=current_model,
                    val_loader=val_loader,
                    criterion=criterion,
                    device=self.device,
                    show_progress=False
                )
                
                # 计算F1分数
                val_f1 = self.calculate_f1_score(current_model, val_loader)
                
                # 记录训练历史
                self.history['train_loss'].append(train_loss)
                self.history['val_loss'].append(val_loss)
                self.history['train_acc'].append(train_acc)
                self.history['val_acc'].append(val_acc)
                
                # 简化输出
                print(f"      ✅ 完成 | 损失: {train_loss:.4f} → {val_loss:.4f} | 准确率: {train_acc:.2f}% → {val_acc:.2f}% | F1: {val_f1:.4f}")
            
            # 保存迭代模型
            save_checkpoint(
                model=current_model,
                optimizer=optimizer,
                epoch=iteration+1,
                train_loss=train_loss,
                val_loss=val_loss,
                val_acc=val_acc,
                checkpoint_dir="checkpoints",
                filename=f"stage2_iteration{iteration+1}_model.pth"
            )
        
        print(f"\n✅ 阶段2训练完成！")
        
        return current_model
    
    def stage3_full_finetuning(self, base_model):
        """阶段3：全模型微调"""
        print("\n\n📌 阶段3：全模型微调")
        print("-" * 50)
        
        # 构建模型
        model = base_model
        
        # 调整CLIP解冻层数，平衡显存占用和训练效果
        print("\n调整CLIP层解冻策略：解冻最后5层，平衡显存占用和训练效果...")
        self.unfreeze_clip_layers(model, num_layers=5)  # 解冻最后5层，适度增加训练灵活性
        
        # 初始化损失函数和优化器
        # 使用FocalLoss代替交叉熵损失，解决类别不平衡问题
        criterion = FocalLoss(alpha=self.class_weights, gamma=2, reduction='mean')
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.config["stage3"]["learning_rate"],
            weight_decay=self.config["stage3"]["weight_decay"]
        )
        
        # 创建学习率调度器
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=self.config["stage3"]["num_epochs"]
        )
        
        # 调整batch_size大小，使显存占用保持在8-10GB范围
        stage3_batch_size = max(32, int(self.config["batch_size"] * 0.9))  # 阶段3batch_size调整为配置的90%
        print(f"  阶段3批量大小: {stage3_batch_size} (优化显存利用率版本)")
        
        # 创建数据加载器，使用优化的参数提高显存利用率
        train_loader, val_loader, _ = self.data_manager.create_dataloaders(
            batch_size=stage3_batch_size,
            num_workers=self.config["ram_optimization"]["data_loader_ram"]["num_workers"],
            prefetch_factor=self.config["ram_optimization"]["data_loader_ram"]["prefetch_factor"],
            pin_memory=self.config["ram_optimization"]["data_loader_ram"]["pin_memory"]
        )
        
        # 手动清理内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        # 训练模型
        best_val_f1 = 0.0
        patience = 3
        patience_counter = 0
        
        for epoch in range(self.config["stage3"]["num_epochs"]):
            print(f"\nEpoch {epoch+1}/{self.config['stage3']['num_epochs']}")
            
            # 训练一个epoch，控制进度条显示
            train_loss, train_acc = train_one_epoch(
                model=model,
                train_loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                augmenter=self.augmenter if self.config["stage3"]["augment"] else None,
                device=self.device,
                show_progress=True
            )
            
            # 评估模型，控制进度条显示
            val_loss, val_acc = evaluate(
                model=model,
                val_loader=val_loader,
                criterion=criterion,
                device=self.device,
                show_progress=False
            )
            
            # 计算F1分数
            val_f1 = self.calculate_f1_score(model, val_loader)
            
            # 记录训练历史
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            
            # 简化输出，只显示关键信息
            print(f"  ✅ 完成 | 损失: {train_loss:.4f} → {val_loss:.4f} | 准确率: {train_acc:.2f}% → {val_acc:.2f}% | F1: {val_f1:.4f}")
            
            # 早停策略
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                patience_counter = 0
                # 保存最佳模型
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch+1,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    val_acc=val_acc,
                    checkpoint_dir="checkpoints",
                    filename="stage3_best_model.pth"
                )
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\n⏸️  早停：连续{patience}个epoch无F1分数提升")
                    break
        
        # 加载最佳模型
        load_checkpoint(model, None, "checkpoints/stage3_best_model.pth")
        
        print(f"\n✅ 阶段3训练完成！")
        print(f"  最佳验证F1分数: {best_val_f1:.4f}")
        
        return model
    
    def generate_pseudo_labels(self, model, confidence_threshold=0.95):
        """
        生成伪标签
        
        参数:
            model: 用于预测的模型
            confidence_threshold: 置信度阈值
        
        返回:
            高置信度的伪标签数据集
        """
        model.eval()
        high_confidence_images = []
        high_confidence_labels = []
        
        # 导入tqdm
        from tqdm import tqdm
        
        # 创建无标签数据加载器 - 优化处理速度
        unlabeled_loader = torch.utils.data.DataLoader(
            self.data_manager.semi_dataset,
            batch_size=self.config["batch_size"],
            shuffle=False,
            num_workers=self.config["ram_optimization"]["data_loader_ram"]["num_workers"],  # 使用配置的worker数量
            pin_memory=self.config["ram_optimization"]["data_loader_ram"]["pin_memory"],  # 使用配置的pin_memory设置
            prefetch_factor=self.config["ram_optimization"]["data_loader_ram"]["prefetch_factor"]  # 使用配置的prefetch_factor
        )
        
        with torch.no_grad():
            # 简化版伪标签生成，减少计算开销
            for images, _ in tqdm(unlabeled_loader):
                images = images.to(self.device)
                
                # 前向传播
                outputs = model(images)
                
                # 获取概率和预测标签
                probabilities = torch.softmax(outputs, dim=1)
                max_probs, predicted_labels = torch.max(probabilities, dim=1)
                
                # 选择高置信度的样本
                high_confidence_mask = max_probs >= confidence_threshold
                
                # 只保存高置信度样本
                if high_confidence_mask.any():
                    high_confidence_images.append(images[high_confidence_mask].cpu())
                    high_confidence_labels.append(predicted_labels[high_confidence_mask].cpu())
            
            # 只输出基本统计信息
            if high_confidence_images:
                total_high_confidence = sum(len(labels) for labels in high_confidence_labels)
                print(f"  当前阈值({confidence_threshold:.2f})下的样本数: {total_high_confidence}")
        
        if len(high_confidence_images) == 0:
            return None
        
        # 合并高置信度样本
        high_confidence_images = torch.cat(high_confidence_images)
        high_confidence_labels = torch.cat(high_confidence_labels)
        
        return PseudoLabelDataset(high_confidence_images, high_confidence_labels)
    
    def merge_datasets(self, original_dataset, original_indices, pseudo_label_dataset, original_weight=1.0):
        """
        合并原始数据集和伪标签数据集
        
        参数:
            original_dataset: 原始有标签数据集（archive数据集）
            original_indices: 原始训练集索引
            pseudo_label_dataset: 伪标签数据集
            original_weight: 原始有标签数据的权重（默认1.0，根据用户要求设置）
        
        返回:
            合并后的数据集
        """
        # 创建原始训练集
        original_train_dataset = torch.utils.data.Subset(original_dataset, original_indices)
        
        return MergedDataset(original_train_dataset, pseudo_label_dataset, dataset1_weight=original_weight)
    
    def check_resume_checkpoint(self):
        """
        检查是否有可恢复的检查点
        
        返回:
            是否有可恢复的检查点
        """
        if not self.config.get('resume_training', False):
            return False
        
        checkpoint_dir = self.config.get('checkpoint_dir', 'checkpoints')
        
        # 动态查找各阶段的最新检查点
        checkpoints = {
            'stage3': os.path.join(checkpoint_dir, 'stage3_best_model.pth')
        }
        
        # 动态查找阶段2的最新迭代检查点
        stage2_checkpoints = []
        if os.path.exists(checkpoint_dir):
            for file in os.listdir(checkpoint_dir):
                if file.startswith('stage2_iteration') and file.endswith('_model.pth'):
                    stage2_checkpoints.append(os.path.join(checkpoint_dir, file))
        
        # 按迭代次数排序，取最新的一个
        if stage2_checkpoints:
            # 按文件名中的迭代次数排序
            stage2_checkpoints.sort(key=lambda x: int(x.split('iteration')[1].split('_')[0]), reverse=True)
            checkpoints['stage2'] = stage2_checkpoints[0]
        
        # 最后添加阶段1的检查点，确保优先级：stage3 → stage2 → stage1
        checkpoints['stage1'] = os.path.join(checkpoint_dir, 'stage1_best_model.pth')
        
        # 按优先级检查（从后向前）
        for stage, checkpoint_path in checkpoints.items():
            # 确保路径存在且是一个文件
            if os.path.exists(checkpoint_path) and os.path.isfile(checkpoint_path):
                self.resume_info['stage'] = stage
                self.resume_info['model_path'] = checkpoint_path
                if stage == 'stage2':
                    iteration = int(os.path.basename(checkpoint_path).split('iteration')[1].split('_')[0])
                    self.resume_info['iteration'] = iteration
                    print(f"🔄 检测到{stage}阶段的检查点（迭代{iteration}），将从该阶段恢复训练")
                else:
                    print(f"🔄 检测到{stage}阶段的检查点，将从该阶段恢复训练")
                return True
            elif os.path.exists(checkpoint_path):
                # 如果路径存在但不是文件（例如是目录），跳过
                print(f"⚠️  路径{checkpoint_path}存在但不是一个文件，跳过")
        
        # 如果指定了resume_stage
        if self.config.get('resume_stage') is not None:
            stage = self.config['resume_stage']
            if stage in checkpoints and os.path.exists(checkpoints[stage]) and os.path.isfile(checkpoints[stage]):
                self.resume_info['stage'] = stage
                self.resume_info['model_path'] = checkpoints[stage]
                print(f"🔄 从指定的{stage}阶段检查点恢复训练")
                return True
            elif stage == 'stage2':
                # 动态查找指定阶段2的检查点
                if stage2_checkpoints:
                    self.resume_info['stage'] = 'stage2'
                    self.resume_info['model_path'] = stage2_checkpoints[0]
                    iteration = int(os.path.basename(stage2_checkpoints[0]).split('iteration')[1].split('_')[0])
                    self.resume_info['iteration'] = iteration
                    print(f"🔄 从指定的{stage}阶段恢复训练（迭代{iteration}）")
                    return True
                else:
                    print(f"⚠️  指定的{stage}阶段没有可用的检查点")
            else:
                print(f"⚠️  指定的{stage}阶段检查点不存在")
        
        print("📭 未检测到可恢复的检查点，将从头开始训练")
        return False

    def unfreeze_clip_layers(self, model, num_layers=None):
        """
        解冻CLIP的指定层
        
        参数:
            model: 完整模型
            num_layers: 要解冻的层数（从最后开始），None表示解冻全部层
        """
        # 获取CLIP模型
        clip_model = model.clip_model
        
        if hasattr(clip_model, 'visual') and hasattr(clip_model.visual, 'transformer'):
            # 获取Transformer层
            transformer = clip_model.visual.transformer
            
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
    
    def calculate_f1_score(self, model, dataloader):
        """
        计算F1分数
        
        参数:
            model: 要评估的模型
            dataloader: 数据加载器
        
        返回:
            加权F1分数
        """
        model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # 计算加权F1分数
        f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
        
        return f1
    
    def final_evaluation(self, model):
        """
        最终评估
        
        参数:
            model: 要评估的模型
        """
        print("\n\n📊 最终评估")
        print("-" * 50)
        
        # 创建测试集加载器
        _, _, test_loader = self.data_manager.create_dataloaders(
            batch_size=self.config["batch_size"],
            num_workers=self.config["ram_optimization"]["data_loader_ram"]["num_workers"],
            prefetch_factor=self.config["ram_optimization"]["data_loader_ram"]["prefetch_factor"],
            pin_memory=self.config["ram_optimization"]["data_loader_ram"]["pin_memory"]
        )
        
        # 评估模型
        # 使用FocalLoss代替交叉熵损失，解决类别不平衡问题
        criterion = FocalLoss(alpha=self.class_weights, gamma=2, reduction='mean')
        test_loss, test_acc = evaluate(
            model=model,
            val_loader=test_loader,
            criterion=criterion,
            device=self.device,
            show_progress=False
        )
        
        # 计算F1分数
        test_f1 = self.calculate_f1_score(model, test_loader)
        
        # 生成混淆矩阵
        self.generate_confusion_matrix(model, test_loader)
        
        print(f"\n🎉 最终评估结果:")
        print(f"  测试损失: {test_loss:.4f}")
        print(f"  测试准确率: {test_acc:.2f}%")
        print(f"  测试加权F1分数: {test_f1:.4f}")
    
    def generate_confusion_matrix(self, model, dataloader):
        """
        生成混淆矩阵
        
        参数:
            model: 要评估的模型
            dataloader: 数据加载器
        """
        model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # 生成混淆矩阵
        cm = confusion_matrix(all_labels, all_preds)
        
        print(f"\n📈 混淆矩阵:")
        print(cm)
        print(f"\n📋 分类报告:")
        print(classification_report(
            all_labels, 
            all_preds, 
            target_names=self.config["emotion_classes"],
            zero_division=0
        ))
    
    def run(self):
        """运行完整的分阶段训练流程"""
        print("🚀 动漫表情包情感分类项目分阶段训练开始")
        
        # 记录总开始时间
        total_start_time = time.time()
        
        # 准备数据
        print("\n📊 数据准备中...")
        data_prep_start = time.time()
        self.prepare_data()
        data_prep_time = time.time() - data_prep_start
        print(f"📊 数据准备完成，耗时: {self._format_time(data_prep_time)}")
        
        # 检查断点续传
        is_resume = self.check_resume_checkpoint()
        
        # 初始化时间变量
        stage1_time = 0  # 默认值
        stage2_time = 0  # 默认值
        stage3_time = 0  # 默认值
        avg_epoch_time = 0  # 默认值，避免从检查点恢复时未定义
        
        # 阶段1：小样本基础训练
        if not is_resume:
            # 没有检查点，从头开始训练阶段1
            print("\n📋 阶段1：小样本基础训练开始")
            stage1_start = time.time()
            base_model = self.stage1_small_sample_training()
            stage1_time = time.time() - stage1_start
            print(f"📋 阶段1训练完成，耗时: {self._format_time(stage1_time)}")
            
            # 时间估计
            # 根据阶段1的时间估计后续阶段的时间
            stage2_epochs = self.config["stage2"]["num_iterations"]
            stage3_epochs = self.config["stage3"]["num_epochs"]
            total_epochs = self.config["stage1"]["num_epochs"] + stage2_epochs + stage3_epochs
            
            # 假设每个epoch的训练时间相近
            avg_epoch_time = stage1_time / self.config["stage1"]["num_epochs"]
            estimated_total_time = avg_epoch_time * total_epochs + data_prep_time
            estimated_remaining_time = estimated_total_time - stage1_time - data_prep_time
            
            print(f"\n⏱️  训练时间估计：")
            print(f"   平均每个epoch训练时间: {self._format_time(avg_epoch_time)}")
            print(f"   已完成时间: {self._format_time(stage1_time + data_prep_time)}")
            print(f"   预计剩余时间: {self._format_time(estimated_remaining_time)}")
            print(f"   预计总时间: {self._format_time(estimated_total_time)}")
        else:
            # 有检查点，根据检查点阶段决定是否跳过阶段1
            if self.resume_info['stage'] == 'stage1':
                print("🔄 检测到阶段1的检查点，加载模型后继续训练阶段2")
                base_model = self.build_model(freeze_clip=self.config["stage1"]["freeze_clip"])
                load_checkpoint(base_model, None, self.resume_info['model_path'])
            elif self.resume_info['stage'] == 'stage2':
                print("🔄 检测到阶段2的检查点，加载模型后继续训练阶段2")
                # 从阶段2检查点恢复时，需要使用stage2的冻结策略
                base_model = self.build_model(freeze_clip=self.config["stage2"]["freeze_clip"])
                load_checkpoint(base_model, None, self.resume_info['model_path'])
            else:
                print(f"🔄 从{self.resume_info['stage']}阶段恢复训练，跳过阶段1")
                base_model = self.build_model(freeze_clip=self.config["stage1"]["freeze_clip"])
                if self.resume_info['stage'] == 'stage1':
                    load_checkpoint(base_model, None, self.resume_info['model_path'])
            
        # 阶段2：半监督迭代训练
        if not is_resume or self.resume_info['stage'] == 'stage2' or self.resume_info['stage'] == 'stage1':
            print("\n📋 阶段2：半监督迭代训练开始")
            stage2_start = time.time()
            semi_supervised_model = self.stage2_semi_supervised_training(base_model)
            stage2_time = time.time() - stage2_start
            print(f"📋 阶段2训练完成，耗时: {self._format_time(stage2_time)}")
            
            # 更新时间估计
            if not is_resume or self.resume_info['stage'] == 'stage1':
                completed_time = stage1_time + stage2_time + data_prep_time
                remaining_epochs = self.config["stage3"]["num_epochs"]
                
                # 只有当avg_epoch_time有有效值时才进行时间估计
                if avg_epoch_time > 0:
                    updated_estimated_remaining_time = avg_epoch_time * remaining_epochs
                    updated_estimated_total_time = completed_time + updated_estimated_remaining_time
                    
                    print(f"\n⏱️  训练时间更新：")
                    print(f"   已完成时间: {self._format_time(completed_time)}")
                    print(f"   更新后预计剩余时间: {self._format_time(updated_estimated_remaining_time)}")
                    print(f"   更新后预计总时间: {self._format_time(updated_estimated_total_time)}")
                else:
                    print(f"\n⏱️  训练时间更新：")
                    print(f"   已完成时间: {self._format_time(completed_time)}")
                    print(f"   预计剩余阶段: 阶段3")
        else:
            # 从阶段3恢复，加载阶段2的模型
            print("🔄 从阶段3恢复训练，跳过阶段2")
            stage2_start = time.time()
            semi_supervised_model = self.build_model(freeze_clip=self.config["stage2"]["freeze_clip"])
            if self.resume_info['stage'] == 'stage2':
                load_checkpoint(semi_supervised_model, None, self.resume_info['model_path'])
            stage2_time = time.time() - stage2_start
            print(f"📋 阶段2加载完成，耗时: {self._format_time(stage2_time)}")
        
        # 阶段3：全模型微调
        print("\n📋 阶段3：全模型微调开始")
        stage3_start = time.time()
        final_model = self.stage3_full_finetuning(semi_supervised_model)
        stage3_time = time.time() - stage3_start
        print(f"📋 阶段3训练完成，耗时: {self._format_time(stage3_time)}")
        
        # 最终评估
        print("\n📊 最终模型评估开始")
        eval_start = time.time()
        self.final_evaluation(final_model)
        eval_time = time.time() - eval_start
        print(f"📊 最终评估完成，耗时: {self._format_time(eval_time)}")
        
        # 计算总训练时间
        total_time = time.time() - total_start_time
        
        print("\n🎉 分阶段训练完成！")
        print(f"\n📊 训练时间统计：")
        print(f"   数据准备: {self._format_time(data_prep_time)}")
        if not is_resume or self.resume_info['stage'] == 'stage1':
            print(f"   阶段1: {self._format_time(stage1_time)}")
        if not is_resume or self.resume_info['stage'] == 'stage2' or self.resume_info['stage'] == 'stage1':
            print(f"   阶段2: {self._format_time(stage2_time)}")
        print(f"   阶段3: {self._format_time(stage3_time)}")
        print(f"   最终评估: {self._format_time(eval_time)}")
        print(f"   总训练时间: {self._format_time(total_time)}")
        
        # 绘制训练曲线
        if self.config.get('plot_training_curve', True):
            print("\n📈 绘制训练曲线...")
            save_path = self.config.get('save_plot_path', 'results/training_curve.png')
            
            # 确保保存目录存在
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
            plot_training_history(
                history=self.history,
                save_path=save_path,
                show=True
            )
        
        return final_model
    
    def _format_time(self, seconds):
        """
        格式化时间为更易读的格式
        
        参数:
            seconds: 秒数
            
        返回:
            格式化后的时间字符串
        """
        if seconds < 60:
            return f"{seconds:.2f}秒"
        elif seconds < 3600:
            minutes = seconds // 60
            seconds = seconds % 60
            return f"{minutes:.0f}分{seconds:.0f}秒"
        else:
            hours = seconds // 3600
            minutes = (seconds % 3600) // 60
            seconds = seconds % 60
            return f"{hours:.0f}时{minutes:.0f}分{seconds:.0f}秒"


# ==============================================
# 主函数
# ==============================================
def main():
    """主函数"""
    print("\n🚀 动漫表情包情感分类训练系统")
    print("========================================")
    print("支持的功能：")
    print("1. 分阶段训练（基础训练 → 半监督迭代 → 全模型微调）")
    print("2. 实时训练时间统计和估计")
    print("3. 自动保存最佳模型")
    print("4. 训练完成后的详细评估报告")
    print("========================================")
    
    # 设置随机种子
    set_seed(CONFIG["seed"])
    
    # 创建分阶段训练器
    trainer = StagedTrainer(CONFIG)
    
    # 运行分阶段训练
    trainer.run()


if __name__ == "__main__":
    main()