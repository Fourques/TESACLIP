_base_ = './base_config.py'

model = dict(
    name_path='./configs/cls_city_scapes.txt',

    # NACLIP settings
    arch='reduced',
    attn_strategy='naclip',

    # Text embedding refinement
    tfd_beta=0.03,        # Inter-class decorrelation strength
    cte_alpha=0.22,       # CTE blending weight

    # Spatially grounded matching
    ssca_temp=1.0,        # SSCA cross-attention temperature
    ssca_lambda=0.91,     # SSCA blending weight
    omega_scale=1.5,      # Attention bias scaling
    residual_alpha=0.10,  # PRF: residual restoration
    ffn_alpha=0.20,       # PRF: FFN restoration
    # lla_tau not set → BSLA disabled (no background class)

    # Best mIoU: 41.10 (with PAMR)
)

# dataset settings
dataset_type = 'CityscapesDataset'
data_root = 'data/cityscapes'

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(2048, 560), keep_ratio=True),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs')
]

test_dataloader = dict(
    batch_size=1, num_workers=4, persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type, data_root=data_root,
        data_prefix=dict(img_path='leftImg8bit/val', seg_map_path='gtFine/val'),
        pipeline=test_pipeline)
)
