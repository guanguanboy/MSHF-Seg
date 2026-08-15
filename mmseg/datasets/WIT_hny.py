# Copyright (c) OpenMMLab. All rights reserved.
import mmengine.fileio as fileio

from mmseg.datasets.basesegdataset import BaseSegDataset
from mmseg.registry import DATASETS
import os.path as osp


@DATASETS.register_module()
class WIT_hny(BaseSegDataset):
    METAINFO = dict(
        classes = ('background', 'human', 'vehicle'),
        palette=[[0, 0, 0], [120, 120, 120], [180, 120, 120]])

    def __init__(self,
                 img_suffix='.png',      # 原图像的格式
                 seg_map_suffix='.png',   # 标注mask图像的格式
                 reduce_zero_label=False, # 类别ID为0的类别是否需要除去
                 **kwargs) -> None:
        super().__init__(
            img_suffix = img_suffix,
            seg_map_suffix=seg_map_suffix,
            reduce_zero_label=reduce_zero_label,
            **kwargs)