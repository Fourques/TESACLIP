_base_ = './base_config.py'

# model settings
model = dict(
    name_path='./configs/cls_coco_object.txt',
    prob_thd=0.1,

    # NACLIP settings
    arch='reduced',
    attn_strategy='naclip',

    # Text embedding refinement
    # NOTE: TFD, SSCA, CTE all harmful due to background class
    tfd_beta=0,           # Decorrelation disabled (background class)
    cte_alpha=0,          # CTE disabled

    # Spatially grounded matching
    ssca_temp=0,          # SSCA disabled (background class)
    ssca_lambda=0.91,     # SSCA blending weight (unused)
    omega_scale=1.0,      # Attention bias scaling (no scaling)
    residual_alpha=0.10,  # PRF: residual restoration
    ffn_alpha=0.30,       # PRF: FFN restoration
    lla_tau=0.015,        # BSLA: background logit calibration

    # Best mIoU: 37.16 (with PAMR)
)

# dataset settings
dataset_type = 'COCOObjectDataset'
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
        reduce_zero_label=False,
        data_prefix=dict(
            img_path='images/val2017', seg_map_path='annotations/val2017'),
        pipeline=test_pipeline))
