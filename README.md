# 视网膜血管分割 (Task 5)

## 📌 项目概述
本项目实现了一个针对眼底图像视网膜血管分割的深度学习解决方案。该任务涉及像素级的血管分类，由于微血管结构复杂、对比度低以及训练数据极少（仅20个标注样本），极具挑战性。

我们的解决方案通过结合 **深度集成学习 (Deep Ensemble Learning)**、**半监督伪标签技术 (Semi-supervised Pseudo-Labeling)** 以及 **拓扑感知损失函数 (Topology-aware Loss Functions)**，实现了高性能的分割效果。

## 🛠️ 关键技术

### 1. 数据处理策略
- **Patch-based Training (分块训练)**: 为了保留细微血管的高分辨率细节，训练时从原始大图中随机裁剪出重叠的图像块 ($512 \times 512$)。
- **强数据增强**: 使用 `Albumentations` 库进行：
  - **弹性形变与网格畸变**: 模拟血管的自然弯曲形态。
  - **CLAHE**: 增强局部对比度。
  - 几何变换 (翻转、旋转、位移)。

### 2. 双流模型集成
我们集成了两种异构架构，以同时捕捉局部细节和全局上下文：
- **模型 A: Unet++** 搭配 **EfficientNet-B6** 编码器
  - 利用密集的跳跃连接专注于细粒度的血管细节。
- **模型 B: MAnet (多尺度注意力网络)** 搭配 **ResNeSt50d** 编码器
  - 利用注意力机制捕捉长距离依赖和全局上下文。

### 3. 进阶优化
- **clDice Loss (软骨架 Dice 损失)**: 通过优化预测骨架与真实骨架的重叠度，明确惩罚血管断裂现象。
- **伪标签技术 (Pseudo-Labeling)**: 一种半监督方法，利用最佳集成模型为测试集生成标签，然后将其添加回训练循环中，以克服数据匮乏的问题。

## 📂 项目结构

```
├── task5/
│   ├── baseline/
│   │   ├── dataset.py          # 包含 Albumentations 的自定义数据集
│   │   ├── unet.py             # 模型定义
│   │   ├── loss.py             # 损失函数 (BCE + Dice + clDice)
│   │   ├── train_patch.py      # EfficientNet-B6 训练脚本
│   │   ├── train_model2.py     # ResNeSt50d 训练脚本
│   │   ├── train_pseudo.py     # 半监督训练脚本
│   │   └── ...
└── prepare_pseudo_data.py      # 伪标签数据准备脚本
```

## 🚀 性能表现
该方法通过有效恢复细血管末梢并保持血管连通性，显著提升了基线模型的性能。伪标签和集成学习的结合在小样本设置下被证明是至关重要的。

## 📋 环境要求
- Python 3.8+
- PyTorch
- Segmentation Models PyTorch (SMP)
- Albumentations
- OpenCV
