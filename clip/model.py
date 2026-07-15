### CLIP source code from OpenAI:
# https://github.com/openai/CLIP/blob/main/clip/clip.py

from collections import OrderedDict
from typing import Tuple, Union

import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor):
        self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]

    def forward(self, x: torch.Tensor):
        x = x + self.attention(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor = None):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)])

    def forward(self, x: torch.Tensor):
        return self.resblocks(x)


class VisionTransformer(nn.Module):
    def __init__(self, input_resolution: int, patch_size: int, width: int, layers: int, heads: int, output_dim: int):
        super().__init__()
        self.input_resolution = input_resolution
        self.patch_size = patch_size
        self.output_dim = output_dim
        self.width = width
        self.heads = heads
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=width, kernel_size=patch_size, stride=patch_size, bias=False)

        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width))
        self.ln_pre = LayerNorm(width)

        self.transformer = Transformer(width, layers, heads)

        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

        self.arch, self.attn_strategy, self.gaussian_std = None, None, 0
        self.addition_cache = dict()
        # Adaptive neighbourhood (content-adaptive sigma) settings
        self.adaptive_neighbour = False
        self.sigma_min = 1.5
        self.sigma_max = 7.0
        self.sigma_alpha = 4.0
        self.neigh_k = 4  # 4 or 8 neighbours for boundary index
        # Optional stabilizers
        self.omega_scale_mode = 'none'  # 'none' | 'auto' | float
        self.kk_norm = False
        # Cache for patch-grid distance matrices (squared Euclidean distance in patch coordinate space)
        self.dist_cache = dict()

    # nonly: Neighbourhood Only, kk: KK-Similarity, csa: SCLIP, vanilla: CLIP
    def set_params(self, arch, attn_strategy, gaussian_std,
                   adaptive_neighbour=False, sigma_min=1.5, sigma_max=7.0, sigma_alpha=4.0, neigh_k=4,
                   omega_scale_mode='none', kk_norm=False,
                   attn_temp=1.0,
                   mlfa_layers=1, mlfa_weights=None,
                   residual_alpha=0.0, ffn_alpha=0.0):
        assert arch in ['reduced', 'vanilla']
        assert attn_strategy in ['clip', 'naclip', 'nonly', 'kk', 'csa', 'vanilla']
        assert attn_strategy != 'csa' or arch == 'vanilla'
        assert adaptive_neighbour or gaussian_std > 0 or attn_strategy not in ['naclip', 'nonly']
        self.arch, self.attn_strategy, self.gaussian_std = arch, attn_strategy, gaussian_std
        # Adaptive neighbourhood settings (only used when attn_strategy in ['naclip','nonly'])
        self.adaptive_neighbour = bool(adaptive_neighbour)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.sigma_alpha = float(sigma_alpha)
        self.neigh_k = int(neigh_k)
        assert self.neigh_k in [4, 8], f'neigh_k must be 4 or 8, got {self.neigh_k}'
        assert self.sigma_min > 0 and self.sigma_max > 0 and self.sigma_max >= self.sigma_min, f'invalid sigma range: [{self.sigma_min}, {self.sigma_max}]'
        # Stabilizers
        self.omega_scale_mode = omega_scale_mode
        self.kk_norm = bool(kk_norm)
        if isinstance(self.omega_scale_mode, str):
            assert self.omega_scale_mode in ['none', 'auto'], f'omega_scale_mode must be none/auto/float, got {self.omega_scale_mode}'
        else:
            self.omega_scale_mode = float(self.omega_scale_mode)
        self.attn_temp = float(attn_temp)
        assert self.attn_temp > 0, f'attn_temp must be positive, got {self.attn_temp}'
        # MLFA: Multi-Layer Feature Aggregation
        self.mlfa_layers = int(mlfa_layers)
        assert self.mlfa_layers >= 1, f'mlfa_layers must be >= 1, got {self.mlfa_layers}'
        if mlfa_weights is not None:
            self.mlfa_weights = [float(w) for w in mlfa_weights]
        else:
            # Default: linearly increasing weights
            self.mlfa_weights = None
        # Residual blending: in reduced mode, blend back a fraction of pre-attention input
        self.residual_alpha = float(residual_alpha)
        # FFN blending: in reduced mode, optionally apply partial FFN after custom_attn
        self.ffn_alpha = float(ffn_alpha)


    def forward(self, x: torch.Tensor, return_all=False):
        B, nc, w, h = x.shape
        n_patches = (w // self.patch_size, h // self.patch_size)

        x = self.conv1(x)  # shape = [*, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
        x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]

        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)  # shape = [*, grid ** 2 + 1, width]

        if x.shape[1] != self.positional_embedding.shape[0]:
            x = x + self.interpolate_pos_encoding(x, w, h).to(x.dtype)
        else:
            x = x + self.positional_embedding.to(x.dtype)

        x = self.ln_pre(x)

        x = x.permute(1, 0, 2)  # NLD -> LND

        # MLFA: determine which intermediate layers to collect
        num_blocks = len(self.transformer.resblocks)
        if return_all and self.mlfa_layers > 1:
            # Collect outputs from the last mlfa_layers layers
            # e.g. mlfa_layers=4, 12 blocks -> collect layers 8,9,10 (intermediate) + layer 11 (custom_attn)
            collect_start = num_blocks - self.mlfa_layers  # first layer index to collect
            intermediate_outputs = []
        else:
            collect_start = -1  # don't collect anything

        for i, blk in enumerate(self.transformer.resblocks[:-1]):
            x = blk(x)
            # Collect intermediate layer output (excluding the last layer which gets special treatment)
            if collect_start >= 0 and i >= collect_start:
                intermediate_outputs.append(x)

        blk = self.transformer.resblocks[-1]

        # Native CLIP baseline: use the original final transformer block.
        if self.attn_strategy == 'clip':
            x = blk(x)
        else:
            if self.arch == 'vanilla':
                # NACLIP/vanilla: replace final-block attention with custom attention.
                x = x + self.custom_attn(blk.attn, blk.ln_1(x), n_patches)
                x = x + blk.mlp(blk.ln_2(x))
            elif self.arch == 'reduced':
                # NACLIP-reduced: optionally blend the residual and FFN back in.
                x_res = x  # always save for potential use
                x_attn = self.custom_attn(blk.attn, blk.ln_1(x), n_patches)

                if self.residual_alpha > 0:
                    x = (1 - self.residual_alpha) * x_attn + self.residual_alpha * x_res
                else:
                    x = x_attn

                # Optionally apply partial FFN
                if self.ffn_alpha > 0:
                    x = x + self.ffn_alpha * blk.mlp(blk.ln_2(x))
            else:
                raise NotImplemented


        x = x.permute(1, 0, 2)  # LND -> NLD

        if return_all:
            # Project last layer output
            last_proj = self.ln_post(x) @ self.proj  # (B, 1+N, output_dim)

            if self.mlfa_layers > 1 and len(intermediate_outputs) > 0:
                # Project each intermediate layer and aggregate with last layer
                # Determine weights
                total_layers = len(intermediate_outputs) + 1  # intermediates + last
                if self.mlfa_weights is not None:
                    weights = self.mlfa_weights[:total_layers]
                    # Pad if fewer weights than layers
                    while len(weights) < total_layers:
                        weights.append(weights[-1])
                else:
                    # Default: linearly increasing weights
                    weights = [(i + 1) / total_layers for i in range(total_layers)]

                # Normalize weights to sum to 1
                w_sum = sum(weights)
                weights = [w / w_sum for w in weights]

                # Project intermediate layers: LND -> NLD -> ln_post -> proj
                aggregated = weights[-1] * last_proj
                for idx, inter_x in enumerate(intermediate_outputs):
                    inter_nld = inter_x.permute(1, 0, 2)  # LND -> NLD
                    inter_proj = self.ln_post(inter_nld) @ self.proj
                    aggregated = aggregated + weights[idx] * inter_proj

                return aggregated

            return last_proj

        x = self.ln_post(x[:, 0, :])
        if self.proj is not None:
            x = x @ self.proj

        return x

    def interpolate_pos_encoding(self, x, w, h):
        npatch = x.shape[1] - 1
        N = self.positional_embedding.shape[0] - 1
        if npatch == N and w == h:
            return self.positional_embedding
        class_pos_embed = self.positional_embedding[[0]]
        patch_pos_embed = self.positional_embedding[1:]
        dim = x.shape[-1]
        w0 = w // self.patch_size
        h0 = h // self.patch_size
        w0, h0 = w0 + 0.1, h0 + 0.1
        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.reshape(1, int(math.sqrt(N)), int(math.sqrt(N)), dim).permute(0, 3, 1, 2), mode='bicubic',
            scale_factor=(w0 / math.sqrt(N), h0 / math.sqrt(N)), align_corners=False, recompute_scale_factor=False
        )
        assert int(w0) == patch_pos_embed.shape[-2] and int(h0) == patch_pos_embed.shape[-1]
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1)

    @staticmethod
    def gaussian_window(dim1, dim2, std=1.):
        constant = 1 / (std * math.sqrt(2))
        ks = list()
        for dim in [dim1, dim2]:
            start = -(dim - 1) / 2.0
            k = torch.linspace(start=start * constant,
                               end=(start + (dim - 1)) * constant,
                               steps=dim,
                               dtype=torch.float)
            ks.append(k)
        dist_square_to_mu = (torch.stack(torch.meshgrid(*ks, indexing='ij')) ** 2).sum(0)
        return torch.exp(-dist_square_to_mu)

    @staticmethod
    def get_attention_addition(dim1, dim2, window, adjust_for_cls=True):
        m = torch.einsum('ij,kl->ijkl', torch.eye(dim1), torch.eye(dim2))
        m = m.permute((0, 3, 1, 2)).contiguous()  # m[ijkl] = 1 iff (i, j) == (k, l)
        out = F.conv2d(m.view(-1, dim1, dim2).unsqueeze(1), window.unsqueeze(0).unsqueeze(1), padding='same').squeeze(1)
        out = out.view(dim1 * dim2, dim1 * dim2)
        if adjust_for_cls:
            v_adjusted = torch.vstack([torch.zeros((1, dim1 * dim2)), out])
            out = torch.hstack([torch.zeros((dim1 * dim2 + 1, 1)), v_adjusted])
        return out

    def _get_patch_dist2(self, n_patches, device, dtype):
        """Return squared Euclidean distance matrix in patch coordinate space for a given patch grid size."""
        dist2 = self.dist_cache.get(n_patches)
        if dist2 is None or dist2.device != device or dist2.dtype != dtype:
            h, w = n_patches  # (H_patches, W_patches)
            ys = torch.arange(h, device=device, dtype=dtype)
            xs = torch.arange(w, device=device, dtype=dtype)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
            coords = torch.stack([grid_y.reshape(-1), grid_x.reshape(-1)], dim=-1)  # (P, 2)
            diffs = coords[:, None, :] - coords[None, :, :]  # (P, P, 2)
            dist2 = (diffs ** 2).sum(dim=-1)  # (P, P)
            self.dist_cache[n_patches] = dist2
        return dist2

    def _compute_boundary_index(self, k_patch, n_patches):
        """Compute a content-based boundary/variation index from patch keys.

        Args:
            k_patch: (B, P, D) normalized patch key features (no CLS).
            n_patches: (H, W) patch grid size where P=H*W.
        Returns:
            b_norm: (B, P) in [0, 1], higher means more boundary-like (higher local variation).
        """
        B, P, D = k_patch.shape
        H, W = n_patches
        assert P == H * W, f'Patches mismatch: P={P}, H*W={H*W}'
        k2d = k_patch.view(B, H, W, D)
        # accumulate cosine distances to neighbours
        b = k2d.new_zeros((B, H, W))
        cnt = k2d.new_zeros((B, H, W))
        # horizontal neighbours
        if W > 1:
            cos_h = (k2d[:, :, :-1, :] * k2d[:, :, 1:, :]).sum(dim=-1)
            dist_h = (1.0 - cos_h).clamp(min=0.0, max=2.0)
            b[:, :, :-1] += dist_h
            b[:, :, 1:] += dist_h
            cnt[:, :, :-1] += 1
            cnt[:, :, 1:] += 1
        # vertical neighbours
        if H > 1:
            cos_v = (k2d[:, :-1, :, :] * k2d[:, 1:, :, :]).sum(dim=-1)
            dist_v = (1.0 - cos_v).clamp(min=0.0, max=2.0)
            b[:, :-1, :] += dist_v
            b[:, 1:, :] += dist_v
            cnt[:, :-1, :] += 1
            cnt[:, 1:, :] += 1
        if self.neigh_k == 8 and H > 1 and W > 1:
            # diagonal neighbours
            cos_d1 = (k2d[:, :-1, :-1, :] * k2d[:, 1:, 1:, :]).sum(dim=-1)
            dist_d1 = (1.0 - cos_d1).clamp(min=0.0, max=2.0)
            b[:, :-1, :-1] += dist_d1
            b[:, 1:, 1:] += dist_d1
            cnt[:, :-1, :-1] += 1
            cnt[:, 1:, 1:] += 1

            cos_d2 = (k2d[:, :-1, 1:, :] * k2d[:, 1:, :-1, :]).sum(dim=-1)
            dist_d2 = (1.0 - cos_d2).clamp(min=0.0, max=2.0)
            b[:, :-1, 1:] += dist_d2
            b[:, 1:, :-1] += dist_d2
            cnt[:, :-1, 1:] += 1
            cnt[:, 1:, :-1] += 1

        cnt = cnt.clamp(min=1.0)
        b = b / cnt
        # normalize to [0,1] (cosine distance range is [0,2])
        b_norm = (b / 2.0).clamp(0.0, 1.0)
        return b_norm.view(B, P)

    def _adaptive_attention_addition(self, k, q, n_patches, bsz, num_heads, num_tokens, head_dim, scale, dtype, device):
        """Compute adaptive neighbourhood bias (omega) using content-adaptive sigma per patch token."""
        H, W = n_patches
        P = H * W
        # reshape to (B, heads, tokens, head_dim)
        k_ = k.view(bsz, num_heads, num_tokens, head_dim)
        # average across heads for a stable boundary index
        k_patch = k_[:, :, 1:, :].mean(dim=1)  # (B, P, D)
        k_patch = F.normalize(k_patch, dim=-1)
        b_norm = self._compute_boundary_index(k_patch, n_patches)  # (B, P) in [0,1]
        # sigma: interior (b small) -> larger sigma; boundary (b large) -> smaller sigma
        sigma = self.sigma_min + (self.sigma_max - self.sigma_min) * torch.exp(-self.sigma_alpha * b_norm)
        sigma = sigma.to(dtype=dtype)
        dist2 = self._get_patch_dist2(n_patches, device=device, dtype=dtype)  # (P, P)
        # omega_patch: (B, P, P), query-specific sigma
        denom = 2.0 * (sigma[:, :, None] ** 2 + 1e-6)
        omega_patch = torch.exp(-dist2[None, :, :] / denom)
        # add CLS row/col as zeros
        omega_full = omega_patch.new_zeros((bsz, num_tokens, num_tokens))
        omega_full[:, 1:, 1:] = omega_patch
        # broadcast to heads: (B*heads, tokens, tokens)
        omega_full = omega_full.unsqueeze(1).expand(bsz, num_heads, num_tokens, num_tokens).reshape(bsz * num_heads, num_tokens, num_tokens)
        return omega_full

    def custom_attn(self, attn_layer, x, n_patches, return_attn=False, with_attn=False):
        num_heads = attn_layer.num_heads
        num_tokens, bsz, embed_dim = x.size()
        head_dim = embed_dim // num_heads
        scale = head_dim ** -0.5

        q, k, v = F.linear(x, attn_layer.in_proj_weight, attn_layer.in_proj_bias).chunk(3, dim=-1)
        q = q.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
        k = k.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
        v = v.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
        # ensure contiguous for reshaping in adaptive neighbourhood computation
        q = q.contiguous(); k = k.contiguous(); v = v.contiguous()

        if self.attn_strategy in ['naclip', 'nonly']:
            if self.adaptive_neighbour:
                # Content-adaptive sigma per patch token (no caching of omega, only cache dist2)
                addition = self._adaptive_attention_addition(
                    k=k, q=q, n_patches=n_patches, bsz=bsz, num_heads=num_heads,
                    num_tokens=num_tokens, head_dim=head_dim, scale=scale, dtype=x.dtype, device=x.device
                )
            else:
                addition = self.addition_cache.get(n_patches)
                if addition is None:
                    window_size = [side * 2 - 1 for side in n_patches]
                    window = VisionTransformer.gaussian_window(*window_size, std=self.gaussian_std)
                    addition = VisionTransformer.get_attention_addition(*n_patches, window).unsqueeze(0).to(x.dtype).to(x.device)
                    self.addition_cache[n_patches] = addition

            if self.attn_strategy == 'naclip':
                # Optionally normalize k to cosine-similarity but keep a comparable logit scale
                if self.kk_norm:
                    k_raw = k
                    k = F.normalize(k, dim=-1)
                    mean_kn = k_raw.norm(dim=2).mean(dim=1, keepdim=True)  # (BH,1)
                    kk_scale = (mean_kn * mean_kn).view(-1, 1, 1) * scale
                    attn_weights = torch.bmm(k, k.transpose(1, 2)) * kk_scale
                else:
                    attn_weights = torch.bmm(k, k.transpose(1, 2)) * scale
                omega = addition
            elif self.attn_strategy == 'nonly':
                attn_weights = torch.zeros((bsz * num_heads, num_tokens, num_tokens), dtype=x.dtype, device=x.device)
                scalar = (scale * (q.norm(dim=2).mean() * k.norm(dim=2).mean())).item()
                omega = addition * scalar
            else:
                raise NotImplemented

            # Scale neighbourhood bias to match attention logit magnitude (optional)
            if self.omega_scale_mode != 'none':
                if self.omega_scale_mode == 'auto':
                    gamma = attn_weights.detach().abs().mean(dim=(1, 2), keepdim=True)
                    omega = omega * gamma
                else:
                    omega = omega * float(self.omega_scale_mode)

            attn_weights += omega
            if self.attn_temp != 1.0:
                attn_weights = attn_weights / self.attn_temp
            attn_weights = F.softmax(attn_weights, dim=-1)

        elif self.attn_strategy == 'csa':
            q_attn = torch.bmm(q, q.transpose(1, 2)) * scale
            k_attn = torch.bmm(k, k.transpose(1, 2)) * scale
            attn_weights = F.softmax(q_attn, dim=-1) + F.softmax(k_attn, dim=-1)
        elif self.attn_strategy == 'vanilla':
            attn_weights = torch.bmm(q * scale, k.transpose(1, 2))
            attn_weights = F.softmax(attn_weights, dim=-1)
        elif self.attn_strategy == 'kk':
            attn_weights = torch.bmm(k * scale, k.transpose(1, 2))
            attn_weights = F.softmax(attn_weights, dim=-1)
        else:
            raise NotImplemented(f'attn_strategy {self.attn_strategy} is not implemented')

        if return_attn:
            return attn_weights

        attn_output = torch.bmm(attn_weights, v)
        attn_output = attn_output.transpose(0, 1).contiguous().view(-1, bsz, embed_dim)
        attn_output = attn_layer.out_proj(attn_output)

        if with_attn:
            return attn_output, attn_weights

        return attn_output


class CLIP(nn.Module):
    def __init__(self,
                 embed_dim: int,  # 512
                 # vision
                 image_resolution: int,  # 224
                 vision_layers: Union[Tuple[int, int, int, int], int],  # 12
                 vision_width: int,  # 768
                 vision_patch_size: int,  # 16
                 # text
                 context_length: int,  # 77
                 vocab_size: int,  # 49408
                 transformer_width: int,  # 512
                 transformer_heads: int,  # 8
                 transformer_layers: int  # 12
                 ):
        super().__init__()
        self.context_length = context_length

        vision_heads = vision_width // 64
        self.visual = VisionTransformer(
            input_resolution=image_resolution,
            patch_size=vision_patch_size,
            width=vision_width,
            layers=vision_layers,
            heads=vision_heads,
            output_dim=embed_dim
        )

        self.transformer = Transformer(
            width=transformer_width,
            layers=transformer_layers,
            heads=transformer_heads,
            attn_mask=self.build_attention_mask()
        )

        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, transformer_width)
        self.positional_embedding = nn.Parameter(torch.empty(self.context_length, transformer_width))
        self.ln_final = LayerNorm(transformer_width)

        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        self.initialize_parameters()

    def initialize_parameters(self):
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)

        proj_std = (self.transformer.width ** -0.5) * ((2 * self.transformer.layers) ** -0.5)
        attn_std = self.transformer.width ** -0.5
        fc_std = (2 * self.transformer.width) ** -0.5
        for block in self.transformer.resblocks:
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

        if self.text_projection is not None:
            nn.init.normal_(self.text_projection, std=self.transformer.width ** -0.5)

    def build_attention_mask(self):
        # lazily create causal attention mask, with full attention between the vision tokens
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(self.context_length, self.context_length)
        mask.fill_(float("-inf"))
        mask.triu_(1)  # zero out the lower diagonal
        return mask

    @property
    def dtype(self):
        return self.visual.conv1.weight.dtype

    def encode_image(self, image, return_all=False):
        return self.visual(image.type(self.dtype), return_all=return_all)

    def encode_text(self, text):
        x = self.token_embedding(text).type(self.dtype)  # [batch_size, n_ctx, d_model]

        x = x + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        return x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection

    def forward(self, image, text):
        image_features = self.encode_image(image)
        text_features = self.encode_text(text)

        # normalized features
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # cosine similarity as logits
        logit_scale = self.logit_scale.exp()
        logits_per_image = logit_scale * image_features @ text_features.t()
        logits_per_text = logits_per_image.t()

        # shape = [global_batch_size, global_batch_size]
        return logits_per_image, logits_per_text


def convert_weights(model: nn.Module):
    """Convert applicable model parameters to fp16"""

    def _convert_weights_to_fp16(l):
        if isinstance(l, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            l.weight.data = l.weight.data.half()
            if l.bias is not None:
                l.bias.data = l.bias.data.half()

        if isinstance(l, nn.MultiheadAttention):
            for attr in [*[f"{s}_proj_weight" for s in ["in", "q", "k", "v"]], "in_proj_bias", "bias_k", "bias_v"]:
                tensor = getattr(l, attr)
                if tensor is not None:
                    tensor.data = tensor.data.half()

        for name in ["text_projection", "proj"]:
            if hasattr(l, name):
                attr = getattr(l, name)
                if attr is not None:
                    attr.data = attr.data.half()

    model.apply(_convert_weights_to_fp16)


def build_model(state_dict: dict):
    vit = "visual.proj" in state_dict

    if vit:
        vision_width = state_dict["visual.conv1.weight"].shape[0]
        vision_layers = len([k for k in state_dict.keys() if k.startswith("visual.") and k.endswith(".attn.in_proj_weight")])
        vision_patch_size = state_dict["visual.conv1.weight"].shape[-1]
        grid_size = round((state_dict["visual.positional_embedding"].shape[0] - 1) ** 0.5)
        image_resolution = vision_patch_size * grid_size
    else:
        counts: list = [len(set(k.split(".")[2] for k in state_dict if k.startswith(f"visual.layer{b}"))) for b in [1, 2, 3, 4]]
        vision_layers = tuple(counts)
        vision_width = state_dict["visual.layer1.0.conv1.weight"].shape[0]
        output_width = round((state_dict["visual.attnpool.positional_embedding"].shape[0] - 1) ** 0.5)
        vision_patch_size = None
        assert output_width ** 2 + 1 == state_dict["visual.attnpool.positional_embedding"].shape[0]
        image_resolution = output_width * 32

    embed_dim = state_dict["text_projection"].shape[1]
    context_length = state_dict["positional_embedding"].shape[0]
    vocab_size = state_dict["token_embedding.weight"].shape[0]
    transformer_width = state_dict["ln_final.weight"].shape[0]
    transformer_heads = transformer_width // 64
    transformer_layers = len(set(k.split(".")[2] for k in state_dict if k.startswith(f"transformer.resblocks")))

    model = CLIP(
        embed_dim,
        image_resolution, vision_layers, vision_width, vision_patch_size,
        context_length, vocab_size, transformer_width, transformer_heads, transformer_layers
    )

    for key in ["input_resolution", "context_length", "vocab_size"]:
        if key in state_dict:
            del state_dict[key]

    convert_weights(model)
    model.load_state_dict(state_dict)
    return model.eval()
