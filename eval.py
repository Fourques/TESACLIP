import argparse

from mmengine.config import Config
from mmengine.runner import Runner

import datasets  # This and the following should be loaded here because of mmseg module registration
import tesa


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluation with MMSeg')
    parser.add_argument('--config', required=True, help='Path to an evaluation config.')
    parser.add_argument(
        '--data-root',
        default='',
        help='Override the dataset root defined in the config file.',
    )
    parser.add_argument('--backbone', default='')
    parser.add_argument('--arch', default='')
    parser.add_argument('--attn', default='')
    parser.add_argument('--std', default='')
    parser.add_argument('--pamr', default='')
    parser.add_argument('--adaptive', default='', choices=['on', 'off'],
            help='Enable/disable content-adaptive neighbourhood (adaptive sigma). If set, override cfg.model[adaptive_neighbour].')
    parser.add_argument('--sigma-min', default='', help='Minimum sigma for adaptive neighbourhood (e.g., 1.5)')
    parser.add_argument('--sigma-max', default='', help='Maximum sigma for adaptive neighbourhood (e.g., 7.0)')
    parser.add_argument('--sigma-alpha', default='', help='Alpha for adaptive sigma mapping (e.g., 4.0)')
    parser.add_argument('--neigh-k', default='', choices=['4','8'], help='Neighbourhood type for boundary index (4 or 8).')
    parser.add_argument('--omega-scale', default='', help="Scale neighbourhood bias ω. Use 'auto' or a float (e.g., 0.5, 1.0, 2.0).")
    parser.add_argument('--kk-norm', default='', choices=['on','off'], help="Normalize k to cosine similarity for kk/naclip (on/off).")

    parser.add_argument('--domain-prompts', default='', choices=['on','off'],
            help="Use domain-specific prompt bank (on) or generic OpenAI templates only (off).")
    parser.add_argument('--tfd-beta', default='', help='Text Feature Decorrelation beta (e.g., 0.02). 0 or empty=off.')
    parser.add_argument('--attn-temp', default='', help='Attention temperature for KK attention (e.g., 0.8). 1.0=off.')
    parser.add_argument('--ssca-temp', default='', help='SSCA cross-attention temperature (e.g., 0.1). 0=off.')
    parser.add_argument('--ssca-lambda', default='', help='SSCA blending weight (e.g., 1.0). Controls SSCA contribution.')
    parser.add_argument('--cte-alpha', default='', help='CTE (Contrastive Text Enhancement) blending weight (e.g., 0.3). 0=off.')
    parser.add_argument('--mlfa-layers', default='', help='MLFA: number of layers to aggregate (1=off, e.g. 4).')
    parser.add_argument('--mlfa-weights', default='', help='MLFA: comma-separated weights (e.g. 0.3,0.5,0.8,1.0).')
    parser.add_argument('--residual-alpha', default='', help='Residual blending alpha for reduced arch (0=off, e.g. 0.1).')
    parser.add_argument('--ffn-alpha', default='', help='FFN blending alpha for reduced arch (0=off, e.g. 0.1).')
    parser.add_argument('--sharp-gamma', default='', help='Logit spatial sharpening gamma (0=off, e.g. 0.5).')
    parser.add_argument('--lla-tau', default='', help='LLA: Logit-Level Aggregation temperature (0=off/original, e.g. 0.01).')
    parser.add_argument('--lla-mode', default='', choices=['off', 'logsumexp', 'max', 'mean'],
            help='LLA: background aggregation mode before softmax.')
    parser.add_argument('--logit-scale', default='', help='Logit scale for softmax (default 40).')
    parser.add_argument('--slide-stride', default='', help='Sliding window stride (default 112).')
    parser.add_argument('--work-dir', default='./work_logs/')
    parser.add_argument('--show-dir', default='', help='directory to save visualization images')

    parser.add_argument('--weather', default='', choices=['fog','night','rain','snow'],
            help='ACDC weather split shortcut. If set, override dataset data_prefix to rgb_anon/<weather>/val & gt/<weather>/val')

    args = parser.parse_args()
    return args


def visualization_hook(cfg, show_dir):
    if show_dir == '':
        cfg.default_hooks.pop('visualization', None)
        return
    if 'visualization' not in cfg.default_hooks:
        raise RuntimeError('VisualizationHook must be included in default_hooks, see base_config.py')
    else:
        hook = cfg.default_hooks['visualization']
        hook['draw'] = True

        hook['interval'] = 50

        visualizer = cfg.visualizer
        visualizer['save_dir'] = show_dir
        # cfg.model['pamr_steps'] = 50
        # cfg.model['pamr_stride'] = [1, 2, 4, 8, 12, 24]


def safe_set_arg(cfg, arg, name, func=lambda x: x):
    if arg != '':
        cfg.model[name] = func(arg)


def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    cfg.work_dir = args.work_dir

    if args.data_root:
        cfg.test_dataloader.dataset.data_root = args.data_root

    safe_set_arg(cfg, args.backbone, 'clip_path')
    safe_set_arg(cfg, args.arch, 'arch')
    safe_set_arg(cfg, args.attn, 'attn_strategy')
    safe_set_arg(cfg, args.std, 'gaussian_std', float)
    # Adaptive neighbourhood (content-adaptive sigma)
    if args.adaptive == 'on':
        cfg.model['adaptive_neighbour'] = True
    elif args.adaptive == 'off':
        cfg.model['adaptive_neighbour'] = False
    safe_set_arg(cfg, args.sigma_min, 'sigma_min', float)
    safe_set_arg(cfg, args.sigma_max, 'sigma_max', float)
    safe_set_arg(cfg, args.sigma_alpha, 'sigma_alpha', float)
    safe_set_arg(cfg, args.neigh_k, 'neigh_k', int)
    # Stabilizers
    if args.omega_scale != '':
        cfg.model['omega_scale_mode'] = (args.omega_scale if args.omega_scale == 'auto' else float(args.omega_scale))
    if args.kk_norm == 'on':
        cfg.model['kk_norm'] = True
    elif args.kk_norm == 'off':
        cfg.model['kk_norm'] = False

    if args.domain_prompts == 'on':
        cfg.model['use_domain_prompts'] = True
    elif args.domain_prompts == 'off':
        cfg.model['use_domain_prompts'] = False

    safe_set_arg(cfg, args.tfd_beta, 'tfd_beta', float)
    safe_set_arg(cfg, args.attn_temp, 'attn_temp', float)
    safe_set_arg(cfg, args.ssca_temp, 'ssca_temp', float)
    safe_set_arg(cfg, args.ssca_lambda, 'ssca_lambda', float)
    safe_set_arg(cfg, args.cte_alpha, 'cte_alpha', float)
    safe_set_arg(cfg, args.logit_scale, 'logit_scale', float)
    safe_set_arg(cfg, args.slide_stride, 'slide_stride', int)

    # MLFA parameters
    safe_set_arg(cfg, args.mlfa_layers, 'mlfa_layers', int)
    if args.mlfa_weights != '':
        cfg.model['mlfa_weights'] = [float(w) for w in args.mlfa_weights.split(',')]
    safe_set_arg(cfg, args.residual_alpha, 'residual_alpha', float)
    safe_set_arg(cfg, args.ffn_alpha, 'ffn_alpha', float)
    safe_set_arg(cfg, args.sharp_gamma, 'sharp_gamma', float)
    safe_set_arg(cfg, args.lla_tau, 'lla_tau', float)
    safe_set_arg(cfg, args.lla_mode, 'lla_mode')

    if args.pamr == 'off':
        cfg.model['pamr_steps'] = 0
    elif args.pamr == 'on':
        cfg.model['pamr_steps'] = 10
    visualization_hook(cfg, args.show_dir)

    if args.weather != '':
        # Apply the weather override only to ACDC configurations.
        ds = cfg.test_dataloader.get('dataset', {})
        if ds.get('type', '') == 'ACDCDataset':
            ds.setdefault('data_prefix', {})
            ds['data_prefix']['img_path'] = f"rgb_anon/{args.weather}/val"
            ds['data_prefix']['seg_map_path'] = f"gt/{args.weather}/val"
            cfg.test_dataloader['dataset'] = ds
            print(f"[eval.py] Override ACDC split -> {args.weather}/val")


    runner = Runner.from_cfg(cfg)
    runner.test()


if __name__ == '__main__':
    main()
