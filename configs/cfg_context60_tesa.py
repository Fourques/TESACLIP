_base_ = './base_config.py'

# model settings
model = dict(
    name_path='./configs/cls_context60.txt',
    prob_thd=0.1,

    # NACLIP settings
    arch='reduced',
    attn_strategy='naclip',

    # Text embedding refinement
    # NOTE: TFD, SSCA harmful due to background class
    tfd_beta=0,           # Decorrelation disabled (background class)
    cte_alpha=0.20,       # CTE blending weight

    # Spatially grounded matching
    ssca_temp=0,          # SSCA disabled (background class)
    ssca_lambda=0.91,     # SSCA blending weight (unused)
    omega_scale=1.0,      # Attention bias scaling (no scaling)
    residual_alpha=0.05,  # PRF: residual restoration
    ffn_alpha=0.30,       # PRF: FFN restoration
    # lla_tau not set → BSLA disabled on Context60

    # Best mIoU: 36.21 (with PAMR)
)

# dataset settings
dataset_type = 'PascalContext60Dataset'
data_root = 'data/VOCdevkit/VOC2010'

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
            img_path='JPEGImages', seg_map_path='SegmentationClassContext'),
        ann_file='ImageSets/SegmentationContext/val.txt',
        pipeline=test_pipeline))
