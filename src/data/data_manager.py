#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据管理模块
负责核心数据集和半监督数据集的加载和管理
"""

import os
import random
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split, ConcatDataset, Subset
from torchvision import transforms
from torchvision.utils import make_grid


# 数据目录配置
DATA_CONFIG = {
    "core_data_dir": "data/archive",              # 核心小样本数据集
    "semi_data_dir": "data",  # 半监督数据集
    "pseudo_data_dir": "data/pseudo_labels",      # 伪标签数据集
    "emotion_classes": ["angry", "confused", "happy", "like", "sad", "see", "shy", "sigh", "surprised"]
}


class CustomUnlabeledDataset(Dataset):
    """
    自定义无标签数据集类
    
    参数:
        images: 图片路径列表
        labels: 标签列表（无标签数据使用-1）
        transform: 图片预处理变换
    """
    def __init__(self, images, labels, transform):
        self.images = images
        self.labels = labels
        self.transform = transform
        
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"加载图片失败: {img_path}, 错误: {e}")
            image = Image.new("RGB", (224, 224), color=(255, 255, 255))
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


class AnimeEmotionDataset(Dataset):
    """
    动漫表情包数据集类
    
    参数:
        data_dir: 数据集目录路径
        transform: 图片预处理变换
        classes: 类别列表，用于过滤指定类别
        is_labeled: 是否为有标签数据集
    """
    def __init__(self, data_dir, transform=None, classes=None, is_labeled=True):
        self.data_dir = data_dir
        self.transform = transform
        self.classes = classes if classes else []
        self.is_labeled = is_labeled
        
        self.images = []
        self.labels = []
        self.class_to_idx = {}
        self.class_counts = {}
        
        # 初始化类别映射
        if self.classes:
            for idx, cat in enumerate(self.classes):
                self.class_to_idx[cat] = idx
        else:
            # 如果没有指定类别，自动从目录获取
            categories = sorted(os.listdir(data_dir))
            for idx, cat in enumerate(categories):
                cat_path = os.path.join(data_dir, cat)
                if os.path.isdir(cat_path):
                    self.class_to_idx[cat] = idx
                    self.classes.append(cat)
        
        # 加载数据集
        self._load_dataset()
        
        # 计算类别分布
        self._compute_class_distribution()
    
    def _load_dataset(self):
        """加载数据集"""
        for cat in self.classes:
            cat_path = os.path.join(self.data_dir, cat)
            if os.path.isdir(cat_path):
                files = os.listdir(cat_path)
                # 过滤出图片文件
                image_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))]
                
                for img_file in image_files:
                    img_path = os.path.join(cat_path, img_file)
                    self.images.append(img_path)
                    
                    if self.is_labeled:
                        self.labels.append(self.class_to_idx[cat])
                    else:
                        # 无标签数据使用-1作为占位符
                        self.labels.append(-1)
    
    def _compute_class_distribution(self):
        """计算类别分布"""
        if self.is_labeled:
            for label in self.labels:
                self.class_counts[label] = self.class_counts.get(label, 0) + 1
            
            # 转换为类别名称
            self.class_counts_by_name = {self.classes[label]: count for label, count in self.class_counts.items()}
    
    def __len__(self):
        """返回数据集大小"""
        return len(self.images)
    
    def __getitem__(self, idx):
        """获取指定索引的图片和标签"""
        img_path = self.images[idx]
        label = self.labels[idx]
        
        # 加载图片并转换为RGB格式
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"加载图片失败: {img_path}, 错误: {e}")
            # 如果加载失败，返回随机图片
            image = Image.new("RGB", (224, 224), color=(255, 255, 255))
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        return image, label


class DataManager:
    """
    数据管理器类，负责数据加载、拆分和管理
    """
    
    def __init__(self, train_transform=None, val_test_transform=None):
        """
        参数:
            train_transform: 训练集变换
            val_test_transform: 验证集和测试集变换
        """
        self.train_transform = train_transform
        self.val_test_transform = val_test_transform
        
        # 数据集对象
        self.core_dataset = None       # 核心小样本数据集
        self.semi_dataset = None       # 半监督数据集
        self.pseudo_dataset = None     # 伪标签数据集
        
        # 拆分后的数据集
        self.train_dataset = None      # 训练集
        self.val_dataset = None        # 验证集
        self.test_dataset = None       # 测试集
    
    def load_core_dataset(self, is_labeled=True, data_dir=None, classes=None):
        """加载核心小样本数据集"""
        print("\n📊 加载核心小样本数据集...")
        
        # 使用传入的参数或默认值
        dataset_dir = data_dir if data_dir is not None else DATA_CONFIG["core_data_dir"]
        dataset_classes = classes if classes is not None else DATA_CONFIG["emotion_classes"]
        
        self.core_dataset = AnimeEmotionDataset(
            data_dir=dataset_dir,
            transform=self.train_transform,
            classes=dataset_classes,
            is_labeled=is_labeled
        )
        
        print(f"  核心数据集总图片数: {len(self.core_dataset)}")
        print(f"  情感类别数: {len(self.core_dataset.class_to_idx)}")
        print(f"  类别映射: {self.core_dataset.class_to_idx}")
        
        if hasattr(self.core_dataset, 'class_counts_by_name'):
            print(f"  类别分布: {self.core_dataset.class_counts_by_name}")
        
        return self.core_dataset
    
    def load_semi_dataset(self, is_labeled=False):
        """加载半监督数据集"""
        print("\n📊 加载半监督数据集...")
        
        # 获取半监督数据集子目录
        semi_data_path = DATA_CONFIG["semi_data_dir"]
        
        # 根据新的数据集结构：第二行为半监督数据
        # 只使用'动画GAN'作为半监督数据集
        unlabeled_subdirs = ["动画GAN"] if "动画GAN" in os.listdir(semi_data_path) else []
        
        print(f"  找到半监督子目录: {unlabeled_subdirs}")
        
        # 为每个无标签子目录创建数据集
        all_images = []
        all_labels = []
        
        for subdir in unlabeled_subdirs:
            subdir_path = os.path.join(semi_data_path, subdir)
            
            # 加载该子目录下的所有图片
            files = os.listdir(subdir_path)
            image_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))]
            
            print(f"  子目录: {subdir} | 图片数: {len(image_files)}")
            
            for img_file in image_files:
                img_path = os.path.join(subdir_path, img_file)
                all_images.append(img_path)
                # 无标签数据使用-1作为占位符
                all_labels.append(-1)
        
        self.semi_dataset = CustomUnlabeledDataset(
            images=all_images,
            labels=all_labels,
            transform=self.train_transform
        )
        
        print(f"  半监督数据集总图片数: {len(self.semi_dataset)}")
        
        return self.semi_dataset
    
    def load_test_dataset(self):
        """加载测试分类的表情包数据集"""
        print("\n📊 加载测试分类数据集...")
        
        # 获取测试数据集子目录
        semi_data_path = DATA_CONFIG["semi_data_dir"]
        
        # 根据新的数据集结构：第三行为要测试分类的表情包
        test_subdirs = ["无标签数据集（二次元表情包）"] if "无标签数据集（二次元表情包）" in os.listdir(semi_data_path) else []
        
        print(f"  找到测试分类子目录: {test_subdirs}")
        
        # 为每个测试子目录创建数据集
        all_images = []
        all_labels = []
        
        for subdir in test_subdirs:
            subdir_path = os.path.join(semi_data_path, subdir)
            
            # 加载该子目录下的所有图片
            files = os.listdir(subdir_path)
            image_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))]
            
            print(f"  子目录: {subdir} | 图片数: {len(image_files)}")
            
            for img_file in image_files:
                img_path = os.path.join(subdir_path, img_file)
                all_images.append(img_path)
                # 测试数据使用-1作为占位符
                all_labels.append(-1)
        
        self.test_dataset = CustomUnlabeledDataset(
            images=all_images,
            labels=all_labels,
            transform=self.val_test_transform
        )
        
        print(f"  测试分类数据集总图片数: {len(self.test_dataset)}")
        
        return self.test_dataset
    
    def split_dataset(self, dataset, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
        """
        拆分数据集
        
        参数:
            dataset: 要拆分的数据集
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
        
        返回:
            train_dataset: 训练集
            val_dataset: 验证集
            test_dataset: 测试集
        """
        assert train_ratio + val_ratio + test_ratio == 1.0, "拆分比例必须之和为1"
        
        total_size = len(dataset)
        train_size = int(train_ratio * total_size)
        val_size = int(val_ratio * total_size)
        test_size = total_size - train_size - val_size
        
        print(f"\n🔪 拆分数据集...")
        print(f"  总样本数: {total_size}")
        print(f"  训练集比例: {train_ratio:.2f}, 样本数: {train_size}")
        print(f"  验证集比例: {val_ratio:.2f}, 样本数: {val_size}")
        print(f"  测试集比例: {test_ratio:.2f}, 样本数: {test_size}")
        
        train_dataset, val_dataset, test_dataset = random_split(
            dataset,
            [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(42)
        )
        
        # 计算拆分后的类别分布
        self._print_split_class_distribution(dataset, train_dataset, "训练集")
        self._print_split_class_distribution(dataset, val_dataset, "验证集")
        self._print_split_class_distribution(dataset, test_dataset, "测试集")
        
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        
        return train_dataset, val_dataset, test_dataset
    
    def _print_split_class_distribution(self, original_dataset, split_dataset, split_name):
        """打印拆分后的类别分布"""
        if hasattr(original_dataset, 'labels'):
            split_labels = [original_dataset.labels[i] for i in split_dataset.indices]
            split_class_counts = np.bincount(split_labels, minlength=len(original_dataset.class_to_idx))
            
            print(f"  {split_name}类别分布:")
            for idx, count in enumerate(split_class_counts):
                class_name = original_dataset.classes[idx]
                print(f"    {class_name}: {count}")
    
    def create_dataloaders(self, batch_size=32, use_semi_supervised=False, pin_memory=True, labeled_weight=1.0, num_workers=4, prefetch_factor=2):
        """
        创建数据加载器
        
        参数:
            batch_size: 批次大小
            use_semi_supervised: 是否使用半监督学习
            pin_memory: 是否使用pin_memory加速数据传输
            labeled_weight: 有标签数据的权重（用于半监督学习，默认1.0）
            num_workers: 数据加载worker数量
            prefetch_factor: 预加载因子
        
        返回:
            train_loader: 训练集数据加载器
            val_loader: 验证集数据加载器
            test_loader: 测试集数据加载器
        """
        print("\n🚚 创建数据加载器...")
        
        # 创建验证集和测试集数据加载器 - 优化显存利用率
        val_loader = DataLoader(
            self.val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,  # 使用指定的worker数量
            pin_memory=pin_memory,  # 使用指定的pin_memory设置
            prefetch_factor=prefetch_factor  # 使用指定的预加载因子
        )
        
        test_loader = DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,  # 使用指定的worker数量
            pin_memory=pin_memory,  # 使用指定的pin_memory设置
            prefetch_factor=prefetch_factor  # 使用指定的预加载因子
        )
        
        if use_semi_supervised and self.semi_dataset is not None:
            # 结合有标签和无标签数据创建半监督训练集
            semi_supervised_dataset = SemiSupervisedDataset(
                labeled_dataset=self.train_dataset,
                unlabeled_dataset=self.semi_dataset,
                labeled_weight=labeled_weight
            )
            
            train_loader = DataLoader(
                semi_supervised_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,  # 使用指定的worker数量
                pin_memory=pin_memory,  # 使用指定的pin_memory设置
                prefetch_factor=prefetch_factor  # 使用指定的预加载因子
            )
            
            print(f"  半监督训练集: {len(semi_supervised_dataset)} 张图片")
            print(f"    其中有标签数据: {len(self.train_dataset)} 张")
            print(f"    其中无标签数据: {len(self.semi_dataset)} 张")
        else:
            # 仅使用有标签数据训练
            train_loader = DataLoader(
                self.train_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,  # 使用指定的worker数量
                pin_memory=pin_memory,  # 使用指定的pin_memory设置
                prefetch_factor=prefetch_factor  # 使用指定的预加载因子
            )
            
            print(f"  仅使用有标签数据训练，样本数: {len(self.train_dataset)}")
        
        print(f"  训练集批次: {len(train_loader)} (批次大小: {batch_size})")
        print(f"  验证集批次: {len(val_loader)} (批次大小: {batch_size})")
        print(f"  测试集批次: {len(test_loader)} (批次大小: {batch_size})")
        
        return train_loader, val_loader, test_loader
    
    def create_semi_dataloader(self, batch_size=32):
        """创建半监督数据集的数据加载器"""
        if self.semi_dataset is None:
            raise ValueError("半监督数据集未加载")
        
        semi_loader = DataLoader(
            self.semi_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=1,  # 减少worker数量，降低RAM占用
            pin_memory=False  # 关闭pin_memory，减少锁定的RAM
        )
        
        return semi_loader
    
    def save_pseudo_labels(self, pseudo_labels, confidence_scores, indices):
        """
        保存伪标签数据集
        
        参数:
            pseudo_labels: 伪标签列表
            confidence_scores: 置信度分数列表
            indices: 半监督数据集中的索引列表
        """
        print("\n💾 保存伪标签数据集...")
        
        # 确保伪标签目录存在
        for cat in self.core_dataset.classes:
            os.makedirs(os.path.join(DATA_CONFIG["pseudo_data_dir"], cat), exist_ok=True)
        
        # 保存伪标签信息
        pseudo_data = []
        for idx, label_idx, score in zip(indices, pseudo_labels, confidence_scores):
            img_path = self.semi_dataset.images[idx]
            class_name = self.core_dataset.classes[label_idx]
            
            # 复制图片到伪标签目录
            img_filename = os.path.basename(img_path)
            pseudo_img_path = os.path.join(DATA_CONFIG["pseudo_data_dir"], class_name, img_filename)
            shutil.copy2(img_path, pseudo_img_path)
            
            # 记录伪标签信息
            pseudo_data.append({
                "image_path": img_path,
                "pseudo_img_path": pseudo_img_path,
                "pseudo_label": label_idx,
                "confidence_score": score,
                "class_name": class_name
            })
        
        # 保存伪标签信息到CSV文件
        pseudo_df = pd.DataFrame(pseudo_data)
        pseudo_df.to_csv(os.path.join(DATA_CONFIG["pseudo_data_dir"], "pseudo_labels.csv"), index=False)
        
        print(f"  已保存 {len(pseudo_data)} 个伪标签样本")
        return pseudo_df
    
    def load_pseudo_labels(self, transform=None):
        """加载伪标签数据集"""
        print("\n📥 加载伪标签数据集...")
        
        self.pseudo_dataset = AnimeEmotionDataset(
            data_dir=DATA_CONFIG["pseudo_data_dir"],
            transform=transform,
            classes=DATA_CONFIG["emotion_classes"],
            is_labeled=True
        )
        
        print(f"  伪标签数据集总图片数: {len(self.pseudo_dataset)}")
        return self.pseudo_dataset
    
    def set_finetuning_transform(self, image_size=336):
        """
        设置为微调专用的增强策略
        
        参数:
            image_size: 图像大小
        """
        print("🔄 切换到微调阶段专用数据增强策略...")
        # 获取微调专用的增强策略
        train_transform, _ = get_transforms(image_size=image_size, for_finetuning=True)
        self.train_transform = train_transform
        
        # 更新训练数据集的变换
        if hasattr(self, 'train_dataset') and self.train_dataset is not None:
            if hasattr(self.train_dataset, 'dataset'):  # 如果是Subset
                self.train_dataset.dataset.transform = self.train_transform
            else:
                self.train_dataset.transform = self.train_transform
        
        # 更新核心数据集的变换
        if hasattr(self, 'core_dataset') and self.core_dataset is not None:
            self.core_dataset.transform = self.train_transform
            
        print("✅ 已切换到微调阶段专用增强策略")


class SemiSupervisedDataset(Dataset):
    """
    半监督学习数据集类，结合有标签和无标签数据
    
    参数:
        labeled_dataset: 有标签数据集
        unlabeled_dataset: 无标签数据集
        labeled_weight: 有标签数据的权重（默认1.0，设置>1可提高有标签数据的采样概率）
    """
    def __init__(self, labeled_dataset, unlabeled_dataset, labeled_weight=1.0):
        self.labeled_dataset = labeled_dataset
        self.unlabeled_dataset = unlabeled_dataset
        
        # 计算有标签和无标签数据的数量
        self.labeled_count = len(labeled_dataset)
        self.unlabeled_count = len(unlabeled_dataset)
        self.labeled_weight = labeled_weight
        
        # 创建样本索引列表，根据权重重复有标签样本
        self.sample_indices = []
        
        # 添加有标签样本，根据权重重复
        for i in range(self.labeled_count):
            # 根据权重添加样本，权重越大，添加次数越多
            for _ in range(int(self.labeled_weight)):
                self.sample_indices.append((i, True))
        
        # 添加无标签样本
        for i in range(self.unlabeled_count):
            self.sample_indices.append((i, False))
    
    def __len__(self):
        """返回数据集大小"""
        return len(self.sample_indices)
    
    def __getitem__(self, idx):
        """获取指定索引的图片和标签"""
        sample_idx, is_labeled = self.sample_indices[idx]
        
        if is_labeled:
            # 返回有标签数据
            image, label = self.labeled_dataset[sample_idx]
            return image, label, True  # True表示有标签
        else:
            # 返回无标签数据
            image, _ = self.unlabeled_dataset[sample_idx]
            return image, -1, False  # False表示无标签


# ==============================================
# CUDA加速的高级数据增强功能（MixUp + CutMix）
# ==============================================
class AdvancedAugmentation:
    """高级数据增强类，支持MixUp和CutMix，确保在CUDA上执行"""
    
    def __init__(self, mixup_alpha=0.4, cutmix_alpha=1.0, prob=0.5, device=None):
        """
        参数:
            mixup_alpha: MixUp的alpha参数，>0时启用
            cutmix_alpha: CutMix的alpha参数，>0时启用
            prob: 应用增强的概率
            device: 执行增强的设备，默认为cuda（如果可用）
        """
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.prob = prob  # 应用增强的概率
        # 自动检测设备
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  增强器设备: {self.device}")
    
    def mixup(self, images, labels):
        """MixUp增强：线性混合两张图片 - 在CUDA上执行"""
        if self.mixup_alpha <= 0:
            return images, labels, 1.0
        
        lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
        batch_size = images.size(0)
        # 确保索引在同一设备上
        index = torch.randperm(batch_size).to(self.device)
        
        # 所有操作都在CUDA上执行
        mixed_images = lam * images + (1 - lam) * images[index, :]
        mixed_labels = lam * labels + (1 - lam) * labels[index]
        
        return mixed_images, mixed_labels, lam
    
    def cutmix(self, images, labels):
        """CutMix增强：切割并替换图片区域 - 在CUDA上执行"""
        if self.cutmix_alpha <= 0:
            return images, labels, 1.0, None
        
        batch_size = images.size(0)
        # 确保索引在同一设备上
        index = torch.randperm(batch_size).to(self.device)
        lam = np.random.beta(self.cutmix_alpha, self.cutmix_alpha)
        
        # 随机生成切割区域
        W, H = images.size(2), images.size(3)
        cx = np.random.uniform(0, W)
        cy = np.random.uniform(0, H)
        w = W * np.sqrt(1 - lam)
        h = H * np.sqrt(1 - lam)
        x0 = int(np.clip(cx - w/2, 0, W))
        y0 = int(np.clip(cy - h/2, 0, H))
        x1 = int(np.clip(cx + w/2, 0, W))
        y1 = int(np.clip(cy + h/2, 0, H))
        
        # 复制图片以避免原地修改原始数据
        images_copy = images.clone()
        # 应用CutMix - 在CUDA上执行
        images_copy[:, :, x0:x1, y0:y1] = images[index, :, x0:x1, y0:y1]
        
        # 重新计算lambda值
        lam = 1 - ((x1 - x0) * (y1 - y0) / (W * H))
        mixed_labels = lam * labels + (1 - lam) * labels[index]
        
        return images_copy, mixed_labels, lam, (x0, y0, x1, y1)
    
    def __call__(self, images, labels):
        """应用增强：随机选择MixUp或CutMix - 在CUDA上执行"""
        # 确保输入在正确的设备上
        images = images.to(self.device)
        labels = labels.to(self.device)
        
        if np.random.rand() < self.prob:
            if np.random.rand() < 0.5:
                return self.mixup(images, labels)
            else:
                return self.cutmix(images, labels)
        return images, labels, 1.0, None  # 返回原始图片和lambda=1.0, None区域
    
    def visualize_augmentation(self, images, labels, idx_to_class=None, num_samples=4):
        """可视化数据增强前后的对比效果"""
        # 确保图片在CPU上用于可视化
        images_cpu = images.cpu()
        labels_cpu = labels.cpu()
        
        # 获取增强后的图片
        augmented_images, augmented_labels, lam, cutmix_info = self(images, labels)
        augmented_images_cpu = augmented_images.cpu()
        
        # 可视化对比
        import matplotlib.pyplot as plt
        plt.figure(figsize=(16, 8))
        num_samples = min(num_samples, len(images_cpu))
        
        for i in range(num_samples):
            # 原始图片
            plt.subplot(2, num_samples, i+1)
            img = images_cpu[i].permute(1, 2, 0).numpy()
            img = (img - img.min()) / (img.max() - img.min())  # 归一化到[0,1]
            plt.imshow(img)
            plt.axis('off')
            
            if idx_to_class is not None:
                label = idx_to_class[labels_cpu[i].item()]
                plt.title(f"Original\nClass: {label}")
            
            # 增强后的图片
            plt.subplot(2, num_samples, num_samples + i + 1)
            aug_img = augmented_images_cpu[i].permute(1, 2, 0).numpy()
            aug_img = (aug_img - aug_img.min()) / (aug_img.max() - aug_img.min())  # 归一化到[0,1]
            plt.imshow(aug_img)
            plt.axis('off')
            
            if idx_to_class is not None:
                # 由于使用了MixUp，增强后的标签是混合标签
                aug_label = np.argmax(augmented_labels[i].cpu().numpy()) if len(augmented_labels.shape) > 1 else augmented_labels[i].cpu().item()
                if isinstance(aug_label, float):
                    aug_label = int(round(aug_label))
                plt.title(f"Augmented\nλ={lam:.3f}\nClass: {idx_to_class[aug_label]}")
        
        plt.tight_layout()
        plt.show()

# 数据变换函数
def get_transforms(image_size=224, for_finetuning=False):
    """
    获取数据变换
    
    参数:
        image_size: 图像大小
        for_finetuning: 是否为微调阶段使用
        
    返回:
        train_transform: 训练集变换
        val_test_transform: 验证集和测试集变换
    """
    if for_finetuning:
        # 微调阶段专用增强 - 完整增强策略
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.2, 
                contrast=0.2, 
                saturation=0.2,
                hue=0.1
            ),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                 std=[0.26862954, 0.26130258, 0.27577711]),
            transforms.RandomErasing(p=0.3, scale=(0.02, 0.33))
        ])
    else:
        # 训练集数据增强 - 完整增强策略
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.2, 
                contrast=0.2, 
                saturation=0.2,
                hue=0.1
            ),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                 std=[0.26862954, 0.26130258, 0.27577711]),
            transforms.RandomErasing(p=0.3, scale=(0.02, 0.33))
        ])
    
    # 验证集和测试集预处理
    val_test_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                             std=[0.26862954, 0.26130258, 0.27577711]),
    ])
    
    return train_transform, val_test_transform


# 测试数据管理器
def test_data_manager():
    """测试数据管理器"""
    # 获取数据变换
    train_transform, val_test_transform = get_transforms()
    
    # 创建数据管理器
    data_manager = DataManager(
        train_transform=train_transform,
        val_test_transform=val_test_transform
    )
    
    # 加载核心数据集
    data_manager.load_core_dataset()
    
    # 拆分数据集
    train_dataset, val_dataset, test_dataset = data_manager.split_dataset(
        data_manager.core_dataset,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15
    )
    
    # 加载半监督数据集
    data_manager.load_semi_dataset()
    
    # 创建数据加载器
    train_loader, val_loader, test_loader = data_manager.create_dataloaders(
        batch_size=32,
        use_semi_supervised=True
    )
    
    print("\n✅ 数据管理器测试完成！")
    return data_manager, train_loader, val_loader, test_loader


if __name__ == "__main__":
    test_data_manager()