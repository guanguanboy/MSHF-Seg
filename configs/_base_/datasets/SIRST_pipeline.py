# ---------------------------------------------------------------
# SIRST 数据集专用 Pipeline 配置
# ---------------------------------------------------------------

# 数据集路径设置
dataset_type = 'SIRST_hny'  # 请确保你已经注册了这个类
data_root = '/home/hny/work/dataset/SIRST'  # 修改为你的 SIRST 实际路径

# 论文中使用的输入尺寸为 480x480
# 这是一个适合红外小目标的尺寸，既保留了细节，又符合 ResNet 的下采样需求
img_scale = (480, 480)

# 训练预处理
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=False),  # SIRST 背景是0，绝对不能 reduce

    # --- 关键修改 1: 尺寸控制 ---
    # 不要使用巨大的 RandomResize (2048x1024)，这会让小目标失真
    # 直接调整到论文推荐的尺寸。keep_ratio=False 强制变成正方形，方便网络处理
    dict(type='Resize', scale=img_scale, keep_ratio=False),

    # --- 关键修改 2: 移除 RandomCrop ---
    # 原来的 RandomCrop 极易把原本就很少的目标(sparse target)裁丢 [cite: 109]
    # 一旦裁丢，Mask 就是全黑的，Mask2Former 就会报 NaN。
    # 如果显存不够必须 Crop，请使用 'Pad' 而不是 'Crop'，或者减小 img_scale

    dict(type='RandomFlip', prob=0.5),

    # 论文提到目标对比度低 [cite: 114]，光度畸变增强有助于提升鲁棒性
    dict(type='PhotoMetricDistortion'),

    dict(type='PackSegInputs')
]

# 验证/测试预处理
test_pipeline = [
    dict(type='LoadImageFromFile'),
    # 验证集保持和训练集一致的尺寸，避免推理时的尺寸不匹配问题
    dict(type='Resize', scale=img_scale, keep_ratio=False),
    dict(type='LoadAnnotations', reduce_zero_label=False),
    dict(type='PackSegInputs')
]

# TTA (Test Time Augmentation) 后处理
# 针对小目标，过度的缩放可能导致目标消失，所以缩减了 ratio 范围
img_ratios = [0.75, 1.0, 1.25]
tta_pipeline = [
    dict(type='LoadImageFromFile', file_client_args=dict(backend='disk')),
    dict(
        type='TestTimeAug',
        transforms=[
            [
                dict(type='Resize', scale=img_scale, keep_ratio=False)
                # 注意：这里如果开启多尺度，需要配合 scale_factor，
                # 但简单起见，建议先跑通 fixed size
            ],
            [
                dict(type='RandomFlip', prob=0., direction='horizontal'),
                dict(type='RandomFlip', prob=1., direction='horizontal')
            ],
            [dict(type='LoadAnnotations')],
            [dict(type='PackSegInputs')]
        ])
]

# 训练 Dataloader
train_dataloader = dict(
    batch_size=4,  # 图片变小了(480x480)，Batch Size 可以适当调大，有助于 BN 层稳定
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(
            img_path='/home/hny/work/dataset/SIRST/img_dir/train',
            seg_map_path='/home/hny/work/dataset/SIRST/ann_dir/train'),
        pipeline=train_pipeline))

# 验证 Dataloader
val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(
            img_path='/home/hny/work/dataset/SIRST/img_dir/val',
            seg_map_path='/home/hny/work/dataset/SIRST/ann_dir/val'),
        pipeline=test_pipeline))

# 测试 Dataloader
test_dataloader = val_dataloader

# 评估器
# 论文推荐使用 nIoU，但 mmseg 默认只有 mIoU。
# 对于小目标，mFscore (F1-score) 和 mDice 通常比 mIoU 更有参考价值
val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU', 'mDice', 'mFscore'])
test_evaluator = val_evaluator