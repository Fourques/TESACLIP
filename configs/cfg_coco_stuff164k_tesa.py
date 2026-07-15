_base_ = './base_config.py'

# model settings
model = dict(
    name_path='./configs/cls_coco_stuff.txt',

    # NACLIP settings
    arch='reduced',
    attn_strategy='naclip',

    # Text embedding refinement
    tfd_beta=0,           # Decorrelation disabled (171 classes)
    cte_alpha=0.25,       # CTE blending weight

    # Spatially grounded matching
    ssca_temp=0,          # SSCA disabled (harmful on COCO-Stuff)
    ssca_lambda=0.91,     # SSCA blending weight (unused)
    omega_scale=1.0,      # Attention bias scaling (no scaling)
    residual_alpha=0.05,  # PRF: residual restoration
    ffn_alpha=0.20,       # PRF: FFN restoration
    # lla_tau not set → BSLA disabled (no background class)

    # Best mIoU: 26.25 (with PAMR)
)

# dataset settings
dataset_type = 'COCOStuffDataset'
data_root = 'data/coco_stuff164k'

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
            img_path='images/val2017', seg_map_path='annotations/val2017'),
        pipeline=test_pipeline))
