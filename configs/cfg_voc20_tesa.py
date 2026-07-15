_base_ = './base_config.py'

# model settings
model = dict(
    name_path='./configs/cls_voc20.txt',
    slide_crop=0,

    # NACLIP settings
    arch='reduced',
    attn_strategy='naclip',

    # Text embedding refinement
    tfd_beta=0.02,        # Inter-class decorrelation strength
    cte_alpha=0.15,       # CTE blending weight

    # Spatially grounded matching
    ssca_temp=2.0,        # SSCA cross-attention temperature
    ssca_lambda=0.85,     # SSCA blending weight
    omega_scale=1.0,      # Attention bias scaling (no scaling)
    residual_alpha=0.10,  # PRF: residual restoration
    ffn_alpha=0.30,       # PRF: FFN restoration
    # lla_tau not set → BSLA disabled (no background class)

    # Best mIoU: 84.43 (with PAMR)
)

# dataset settings
dataset_type = 'PascalVOC20Dataset'
data_root = 'data/VOCdevkit/VOC2012'

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(2048, 336), keep_ratio=True),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs')
]

test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(
            img_path='JPEGImages', seg_map_path='SegmentationClass'),
        ann_file='ImageSets/Segmentation/val.txt',
        pipeline=test_pipeline))
