# Copyright (c) OpenMMLab. All rights reserved.
import mmengine.fileio as fileio

from mmseg.datasets.basesegdataset import BaseSegDataset
from mmseg.registry import DATASETS
import os.path as osp


@DATASETS.register_module()
class PCB_hny(BaseSegDataset):
    METAINFO = dict(
        classes = ('background', 'mouse_bite', 'exposed_copper', 'open', 'hole', 'spur', 'short', 'spurious_copper'),
        palette=[[0, 0, 0], [120, 120, 120], [180, 120, 120], [6, 230, 230], [80, 50, 50], [4, 200, 3],
                 [120, 120, 80], [140, 140, 140]])

    def __init__(self,
                 img_suffix='.jpg',
                 seg_map_suffix='.png',
                 reduce_zero_label=False,
                 **kwargs) -> None:
        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            reduce_zero_label=reduce_zero_label,
            **kwargs)
        assert fileio.exists(
            self.data_prefix['img_path'], backend_args=self.backend_args)
