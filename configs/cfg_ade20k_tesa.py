_base_ = './base_config.py'

# model settings
model = dict(
    name_path='./configs/cls_ade20k.txt',

    # NACLIP settings
    arch='reduced',
    attn_strategy='naclip',

    # Text embedding refinement
    tfd_beta=0,           # Decorrelation disabled (150 classes)
    cte_alpha=0.35,       # CTE blending weight

    # Spatially grounded matching
    ssca_temp=1.5,        # SSCA cross-attention temperature
    ssca_lambda=0.91,     # SSCA blending weight
    omega_scale=1.0,      # Attention bias scaling (no scaling)
    residual_alpha=0.15,  # PRF: residual restoration
    ffn_alpha=0.40,       # PRF: FFN restoration
    # lla_tau not set → BSLA disabled (no background class)

    # Best mIoU: 20.66 (with PAMR)
)

# dataset settings
dataset_type = 'ADE20KDataset'
data_root = 'data/ADEChallengeData2016'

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
            img_path='images/validation',
            seg_map_path='annotations/validation'),
        pipeline=test_pipeline))
