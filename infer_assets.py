#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
推理脚本：使用训练好的模型分类assets目录下的图像
"""

import torch
import os
import sys
import shutil
from PIL import Image
import glob

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.models.model_builder import ModelBuilder
from utils.data_utils import get_device
from utils.evaluation_utils import load_checkpoint

# 配置参数（与训练配置保持一致）
CONFIG = {
    "emotion_classes": ["angry", "confused", "happy", "sad", "shock", "shy"],
    "clip_model_name": "ViT-L-14-336",  # 与训练模型保持一致
    "clip_pretrained": "openai",
    "hidden_dim": 512,
    "dropout": 0.5,
    "batch_size": 48,  # 与训练配置保持一致
    "confidence_threshold": 0.5,  # 提高阈值，置信度低于0.5的分到others
    "use_prompt": True,
    "emotion_prompts": [
        "anime style, happy expression, big smile, sparkling eyes, cheerful mood, joyful atmosphere",
        "anime style, angry expression, furrowed brows, sharp eyes, clenched teeth, dark shadow on face, anger symbol",
        "anime style, confused expression, puzzled face, tilted head, question mark symbol, uncertainty",
        "anime style, sad expression, teary eyes, crying, downcast gaze, emotional sadness",
        "anime style, shy expression, blushing cheeks, looking away, embarrassed smile, timid feeling",
        "anime style, shocked expression, wide eyes, open mouth, exclamation mark, sudden surprise"
    ]
}

def load_model(checkpoint_path, device):
    """
    加载训练好的模型
    
    参数:
        checkpoint_path: 模型检查点路径
        device: 设备
    
    返回:
        model: 加载好的模型
        preprocess: 预处理函数
    """
    # 创建模型构建器
    model_builder = ModelBuilder(device=device)
    
    # 构建完整模型
    model, preprocess = model_builder.build_full_model(
        clip_model_name=CONFIG["clip_model_name"],
        clip_pretrained=CONFIG["clip_pretrained"],
        freeze_clip=True,  # 推理时冻结CLIP
        hidden_dim=CONFIG["hidden_dim"],
        num_classes=len(CONFIG["emotion_classes"]),
        dropout=CONFIG["dropout"],
        use_prompt=CONFIG["use_prompt"],
        emotion_prompts=CONFIG["emotion_prompts"]
    )
    
    # 加载检查点
    load_checkpoint(model, None, checkpoint_path)
    
    # 设置为评估模式
    model.eval()
    
    return model, preprocess

def classify_image(model, preprocess, image_path, device):
    """
    分类单张图像
    
    参数:
        model: 模型
        preprocess: 预处理函数
        image_path: 图像路径
        device: 设备
    
    返回:
        emotion: 预测的情感类别
        confidence: 置信度
    """
    # 加载图像
    image = Image.open(image_path).convert("RGB")
    
    # 预处理
    input_tensor = preprocess(image).unsqueeze(0).to(device)
    
    # 推理
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_class = torch.max(probabilities, dim=1)
    
    # 获取类别名称
    emotion = CONFIG["emotion_classes"][predicted_class.item()]
    
    return emotion, confidence.item()

def main():
    """主函数"""
    print("动漫表情包情感分类推理系统")
    print("====================================")
    
    # 获取设备
    device = get_device()
    print(f"使用设备: {device}")
    
    # 检查点路径
    checkpoint_path = "E:\项目文件\Meme Classification Project\checkpoints\stage3_best_model.pth"  # 使用阶段1的模型，与6类别配置匹配
    if not os.path.exists(checkpoint_path):
        print(f"未找到模型检查点: {checkpoint_path}")
        print("请确保模型已训练完成并保存在正确路径")
        return
    
    # 加载模型
    print(f"加载模型检查点: {checkpoint_path}")
    model, preprocess = load_model(checkpoint_path, device)
    print("模型加载完成")
    
    # 检查assets目录
    assets_dir = "E:\项目文件\Meme Classification Project\data\无标签数据集（二次元表情包）"
    if not os.path.exists(assets_dir):
        print(f"未找到assets目录: {assets_dir}")
        return
    
    # 获取所有图像文件
    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.gif", "*.bmp"]
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(assets_dir, ext)))
    
    if not image_files:
        print(f"assets目录下未找到图像文件")
        return
    
    print(f"找到 {len(image_files)} 张图像，开始分类...")
    print("====================================")
    
    # 分类结果统计
    classification_results = {}
    
    # 分类所有图像
    for image_path in image_files:
        # 获取图像文件名
        image_name = os.path.basename(image_path)
        
        try:
            # 分类图像
            emotion, confidence = classify_image(model, preprocess, image_path, device)
            
            # 应用置信度阈值，低于设定值的分到others
            if confidence < CONFIG["confidence_threshold"]:
                emotion = "others"
            
            # 保存结果
            classification_results[image_name] = {
                "emotion": emotion,
                "confidence": confidence
            }
            
            # 打印结果
            print(f"{image_name:<50} → {emotion:<10} (置信度: {confidence:.4f})")
            
        except Exception as e:
            print(f"处理图像 {image_name} 时出错: {str(e)}")
            continue
    
    print("====================================")
    # 创建输出目录结构
    output_dir = "classified_images"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 为每个情感类别创建子目录，包括others
    all_emotions = CONFIG["emotion_classes"] + ["others"]
    for emotion in all_emotions:
        emotion_dir = os.path.join(output_dir, emotion)
        if not os.path.exists(emotion_dir):
            os.makedirs(emotion_dir)
    
    # 将分类后的图片复制到对应目录
    print(f"将分类后的图片复制到 {output_dir} 目录...")
    for image_name, result in classification_results.items():
        emotion = result["emotion"]
        source_path = os.path.join(assets_dir, image_name)
        dest_path = os.path.join(output_dir, emotion, image_name)
        
        try:
            shutil.copy2(source_path, dest_path)
        except Exception as e:
            print(f"复制图片 {image_name} 时出错: {str(e)}")
            continue
    
    print("分类完成！")
    
    # 打印统计信息
    if classification_results:
        print("分类结果统计:")
        emotion_counts = {}
        for result in classification_results.values():
            emotion = result["emotion"]
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
        
        for emotion, count in sorted(emotion_counts.items()):
            percentage = (count / len(classification_results)) * 100
            print(f"   {emotion:<10}: {count} 张 ({percentage:.1f}%)")
    
    print("====================================")
    print(f"分类后的图片已保存到 {output_dir} 目录")
    print("====================================")

if __name__ == "__main__":
    main()