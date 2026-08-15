# MSHF-Seg: A Multi-scale Hybrid Fusion Framework for Small Object Segmentation in UAS Wildfire Infrared Imagery

[![PyTorch](https://img.shields.io/badge/PyTorch-1.10+-red.svg)](https://pytorch.org/)
[![MMSegmentation](https://img.shields.io/badge/MMSegmentation-1.x-green.svg)](https://github.com/open-mmlab/mmsegmentation)

这是论文 **"MSHF-Seg: A Multi-scale Hybrid Fusion Framework for Small Object Segmentation in UAS Wildfire Infrared Imagery"** 的官方代码实现。

## 📖 核心模块简介

MSHF-Seg 针对无人机红外火场图像中的“人员”和“车辆”极小目标，提出了三个关键创新：

1.  **MSPF (多尺度补丁融合模块):** 通过细到粗的策略，显式将浅层高频空间细节注入深层语义特征，解决特征淹没问题。
2.  **MHFD (多尺度混合融合解码器):** 搭载 **Mamba Fusion Module (MFM)**，利用线性复杂度的状态空间模型捕捉全局上下文。
3.  **PPM (位置先验模块):** 提取注意力质心并注入坐标先验，锁定散布目标，缓解注意力漂移。

---

## 🛠️ 环境安装

本项目基于 **MMSegmentation 1.x** 开发。

```bash
# 1. 创建环境
conda create -n mshf_seg python=3.10 -y
conda activate mshf_seg

# 2. 安装基础依赖 (以 CUDA 11.8 为例)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# 3. 安装 MMSeg 框架
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.0"
pip install -v -e .

# 4. 安装 Mamba 核心依赖
pip install causal-conv1d>=1.2.0
pip install mamba-ssm