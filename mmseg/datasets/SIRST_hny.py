from mmseg.registry import DATASETS
from .basesegdataset import BaseSegDataset

@DATASETS.register_module()
class SIRST_hny(BaseSegDataset):
    # 根据论文 3.1 节描述：这是一个二决策问题 [cite: 103, 104]
    # 类别仅包含背景和目标（Target）
    METAINFO = dict(
        classes=('background', 'target'),
        palette=[[0, 0, 0], [255, 255, 255]]) # 通常目标在掩码中表现为白色

    def __init__(self,
                 img_suffix='.png',      # 原图格式为 .png [cite: 91]
                 seg_map_suffix='.png',   # 标注掩码格式为 .png
                 reduce_zero_label=False, # 背景通常为0，不应除去
                 **kwargs) -> None:
        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            reduce_zero_label=reduce_zero_label,
            **kwargs)