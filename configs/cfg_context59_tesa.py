_base_ = './base_config.py'

# model settings
model = dict(
    name_path='./configs/cls_context59.txt',

    # NACLIP settings
    arch='reduced',
    attn_strategy='naclip',

    # Text embedding refinement
    tfd_beta=0.01,        # Inter-class decorrelation strength
    cte_alpha=0.30,       # CTE blending weight

    # Spatially grounded matching
    ssca_temp=2.0,        # SSCA cross-attention temperature
    ssca_lambda=0.80,     # SSCA blending weight
    omega_scale=1.0,      # Attention bias scaling (no scaling)
    residual_alpha=0.05,  # PRF: residual restoration
    ffn_alpha=0.20,       # PRF: FFN restoration
    # lla_tau not set → BSLA disabled (no background class)

    # Best mIoU: 40.99 (with PAMR)
)

# dataset settings
dataset_type = 'PascalContext59Dataset'
data_root = 'data/VOCdevkit/VOC2010'

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(2048, 336), keep_ratio=True),
    dict(type='LoadAnnotations', reduce_zero_label=True),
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
