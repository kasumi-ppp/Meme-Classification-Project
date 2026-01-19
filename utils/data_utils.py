"""数据工具函数"""

import os
import random
import numpy as np
import torch


def set_seed(seed=42):
    """
    设置随机种子，确保实验可复现
    
    参数:
        seed: 随机种子值
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print(f"  随机种子已设置: {seed}")


def get_device():
    """
    获取可用设备
    
    返回:
        设备对象（cuda或cpu）
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"  当前设备: {device}")
        print(f"  GPU型号: {torch.cuda.get_device_name(0)}")
        print(f"  显存总量: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f}GB")
        print(f"  显存可用: {torch.cuda.get_device_properties(0).total_memory / 1024**3 - torch.cuda.memory_allocated(0) / 1024**3:.2f}GB")
    else:
        print(f"  当前设备: {device}")
    return device


def print_gpu_usage():
    """
    打印当前GPU使用情况
    """
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        allocated_memory = torch.cuda.memory_allocated(0) / 1024**3
        reserved_memory = torch.cuda.memory_reserved(0) / 1024**3
        free_memory = total_memory - allocated_memory
        
        print(f"\n📊 GPU使用情况:")
        print(f"  设备: {torch.cuda.current_device()}")
        print(f"  型号: {gpu_name}")
        print(f"  显存总量: {total_memory:.2f}GB")
        print(f"  已分配显存: {allocated_memory:.2f}GB ({allocated_memory/total_memory*100:.1f}%)")
        print(f"  已缓存显存: {reserved_memory:.2f}GB")
        print(f"  可用显存: {free_memory:.2f}GB")
    else:
        print("\n📊 GPU未检测到")


def calculate_class_weights(labels, num_classes=None):
    """
    计算类别权重，用于处理不平衡数据集
    
    参数:
        labels: 标签列表或数组
        num_classes: 类别数量
    
    返回:
        类别权重张量
    """
    if num_classes is None:
        num_classes = max(labels) + 1
    
    # 计算每个类别的样本数
    class_counts = np.bincount(labels, minlength=num_classes)
    
    # 计算总样本数
    total_samples = len(labels)
    
    # 计算类别权重：1 / (类别样本数 / 总样本数)
    class_weights = total_samples / (num_classes * class_counts)
    
    # 转换为张量
    class_weights = torch.tensor(class_weights, dtype=torch.float32)
    
    print(f"  类别权重计算完成")
    print(f"    类别计数: {class_counts}")
    print(f"    类别权重: {class_weights.tolist()}")
    
    return class_weights