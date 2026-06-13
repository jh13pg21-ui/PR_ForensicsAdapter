from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from model.layer import Fusion, PatchEmbed


class MaskProcessor(nn.Module):
    """
    将 8 个基础面部区域掩码投影到 patch 序列上，并构造额外 8 个组合掩码，共 16 个注意力头。
    基础区域顺序为：
        0 左眼、1 右眼、2 鼻子、3 上唇、4 下唇、5 左眼睫毛、6 脸部轮廓、7 右眼睫毛。
    组合头依次为：
        8: 左眼睫毛 + 左眼
        9: 右眼睫毛 + 右眼
        10: 左右眼
        11: 左右眼睫毛
        12: 左右眼 + 左右眼睫毛
        13: 上唇 + 下唇
        14: 鼻子 + 脸部轮廓
        15: 前 8 个基础区域加权和
    """

    def __init__(self, patch_size: int = 16, img_size: int = 224, num_heads: int = 16, base_regions: int = 8):
        super().__init__()
        assert num_heads >= base_regions, "Number of heads must be >= number of regions."
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2
        self.base_regions = base_regions
        self.num_heads = num_heads
        self.extra_heads = num_heads - base_regions

        self.mask_projection = nn.ModuleList([
            nn.Linear(self.num_patches, self.num_patches) for _ in range(base_regions)
        ])

        # 预定义的组合权重，使用 softmax 归一化
        self.combine_left_eye_with_lash = nn.Parameter(torch.ones(2))
        self.combine_right_eye_with_lash = nn.Parameter(torch.ones(2))
        self.combine_both_eyes = nn.Parameter(torch.ones(2))
        self.combine_both_lashes = nn.Parameter(torch.ones(2))
        self.combine_eyes_all = nn.Parameter(torch.ones(4))
        self.combine_lips = nn.Parameter(torch.ones(2))
        self.combine_nose_outline = nn.Parameter(torch.ones(2))
        self.combine_all_base = nn.Parameter(torch.ones(base_regions))

    def forward(self, masks: torch.Tensor) -> torch.Tensor:
        """
        参数:
            masks: [B, base_regions, H, W]
        返回:
            head_masks: [B, num_heads, num_patches]
        """
        B, R, H, W = masks.shape
        if R != self.base_regions:
            raise ValueError(f"Expected {self.base_regions} masks, got {R}.")

        if H != self.grid_size or W != self.grid_size:
            masks = F.interpolate(
                masks, size=(self.grid_size, self.grid_size), mode="bilinear", align_corners=False
            )

        masks_flat = masks.view(B, R, -1)  # [B, R, num_patches]
        projected_masks = [proj(masks_flat[:, i]) for i, proj in enumerate(self.mask_projection)]

        combined_masks: List[torch.Tensor] = []
        if self.extra_heads > 0:
            def weighted_sum(indices: List[int], param: torch.Tensor) -> torch.Tensor:
                weights = F.softmax(param, dim=0)
                return sum(w * projected_masks[idx] for w, idx in zip(weights, indices))

            predefined_combos: List[torch.Tensor] = [
                weighted_sum([0, 5], self.combine_left_eye_with_lash),
                weighted_sum([1, 7], self.combine_right_eye_with_lash),
                weighted_sum([0, 1], self.combine_both_eyes),
                weighted_sum([5, 7], self.combine_both_lashes),
                weighted_sum([0, 1, 5, 7], self.combine_eyes_all),
                weighted_sum([3, 4], self.combine_lips),
                weighted_sum([2, 6], self.combine_nose_outline),
                weighted_sum(list(range(self.base_regions)), self.combine_all_base),
            ]

            combined_masks.extend(predefined_combos[:self.extra_heads])

        head_masks = projected_masks + combined_masks
        head_masks = head_masks[:self.num_heads]
        return torch.stack(head_masks, dim=1)  # [B, num_heads, num_patches]

    def get_head_region_matrix(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """
        返回形状为 [num_heads, base_regions] 的矩阵，
        其中每一行表示对应注意力头对 8 个基础区域的组合权重。
        """
        base_eye = torch.eye(self.base_regions, device=device, dtype=dtype)
        rows: List[torch.Tensor] = [base_eye[i] for i in range(self.base_regions)]

        combo_specs: List[Tuple[List[int], torch.Tensor]] = [
            ([0, 5], self.combine_left_eye_with_lash),
            ([1, 7], self.combine_right_eye_with_lash),
            ([0, 1], self.combine_both_eyes),
            ([5, 7], self.combine_both_lashes),
            ([0, 1, 5, 7], self.combine_eyes_all),
            ([3, 4], self.combine_lips),
            ([2, 6], self.combine_nose_outline),
            (list(range(self.base_regions)), self.combine_all_base),
        ]

        for indices, param in combo_specs:
            if len(rows) >= self.num_heads:
                break
            weights = F.softmax(param, dim=0).to(device=device, dtype=dtype)
            row = sum(weight * base_eye[idx] for weight, idx in zip(weights, indices))
            rows.append(row)

        if len(rows) < self.num_heads:
            padding = base_eye.new_zeros(self.num_heads - len(rows), self.base_regions)
            rows.extend(list(padding))

        return torch.stack(rows, dim=0)[:self.num_heads]


class LAMM(nn.Module):
    """
    LAMM 层级掩码调制模块，逻辑与 LAMM-ViT 保持一致。
    """

    def __init__(self, dim: int, num_layers: int, num_heads: int = 16, embed_dim: int = 64):
        super().__init__()
        self.num_heads = num_heads
        self.layer_embeddings = nn.Parameter(torch.randn(num_layers, embed_dim))
        self.global_feature_fusion = nn.Linear(dim * 2, dim)
        self.context_mlp = nn.Sequential(
            nn.Linear(dim + embed_dim, dim),
            nn.GELU(),
            nn.LayerNorm(dim)
        )

        self.region_importance_mlp = nn.Sequential(
            nn.Linear(dim + num_heads, 128),
            nn.GELU(),
            nn.Linear(128, num_heads)
        )

        self.memory_gate = nn.Linear(dim, 1)
        self.new_info_gate = nn.Linear(dim, 1)

        self.lambda_generator = nn.Sequential(
            nn.Linear(dim + num_heads, 64),
            nn.Tanh(),
            nn.Linear(64, num_heads)
        )
        self.theta_generator = nn.Sequential(
            nn.Linear(dim + num_heads, 64),
            nn.Tanh(),
            nn.Linear(64, num_heads)
        )
        self.base_theta = nn.Parameter(torch.zeros(1, num_heads))

    def forward(
        self,
        x: torch.Tensor,
        layer_idx: int,
        prev_mask_weights: Optional[torch.Tensor] = None
    ):
        """
        参数:
            x: [B, N, D]
            layer_idx: 当前层编号
            prev_mask_weights: [B, H]
        返回:
            mask_weights, lambda_r, theta_r，形状均为 [B, H]
        """
        B = x.shape[0]
        if prev_mask_weights is None:
            prev_mask_weights = torch.full(
                (B, self.num_heads), 1.0 / self.num_heads, device=x.device, dtype=x.dtype
            )

        layer_embed = self.layer_embeddings[layer_idx].unsqueeze(0).expand(B, -1)
        mean_feat = x.mean(dim=1)
        max_feat = x.max(dim=1)[0]
        global_features = self.global_feature_fusion(torch.cat([mean_feat, max_feat], dim=-1))
        context_vector = self.context_mlp(torch.cat([global_features, layer_embed], dim=-1))

        current_importance = self.region_importance_mlp(
            torch.cat([context_vector, prev_mask_weights], dim=-1)
        )
        current_importance = F.softmax(current_importance, dim=-1)

        beta = torch.sigmoid(self.memory_gate(context_vector))
        gamma = torch.sigmoid(self.new_info_gate(context_vector))
        mask_weights = gamma * current_importance + beta * prev_mask_weights

        param_input = torch.cat([context_vector, mask_weights], dim=-1)
        lambda_r = F.softplus(self.lambda_generator(param_input))
        theta_r = self.base_theta + torch.tanh(self.theta_generator(param_input))
        return mask_weights, lambda_r, theta_r


class RegionGatedMultiHeadAttention(nn.Module):
    """
    区域门控多头注意力，输出注意力结果以及对应的门控张量。
    """

    def __init__(self, dim: int, num_heads: int = 16, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        masks: torch.Tensor,
        lambda_r: torch.Tensor,
        theta_r: torch.Tensor,
        mask_weights: torch.Tensor
    ):
        """
        参数:
            x: [B, N, D]
            masks: [B, H, N]
            lambda_r/theta_r/mask_weights: [B, H]
        返回:
            attn_out: [B, N, D]
            gate: [B, H, N, N]
        """
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, H, N, N]

        gate_mask = masks.unsqueeze(-1) * masks.unsqueeze(-2)  # [B, H, N, N]
        lambda_r = lambda_r.view(B, self.num_heads, 1, 1)
        theta_r = theta_r.view(B, self.num_heads, 1, 1)
        gate = torch.sigmoid(lambda_r * (gate_mask - theta_r))

        attn = attn * gate
        attn = self.dropout(F.softmax(attn, dim=-1))

        context = (attn @ v).transpose(1, 2).reshape(B, N, D)

        head_scaling = mask_weights.view(B, self.num_heads, 1).repeat_interleave(self.head_dim, dim=-1)
        head_scaling = head_scaling.view(B, 1, D)
        context = context * head_scaling

        return self.proj(context), gate


class HeadInteractionAttention(nn.Module):
    """
    头部表示之间的轻量交互注意力。
    """

    def __init__(self, dim: int, num_heads: int = 16):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv_heads = nn.Linear(self.head_dim, self.head_dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        x_heads = x.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        head_global = x_heads.mean(dim=2)

        qkv = self.qkv_heads(head_global).reshape(B, self.num_heads, 3, self.head_dim).permute(2, 0, 1, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-1, -2)) * self.scale
        attn = F.softmax(attn, dim=-1)
        interacted = (attn @ v).unsqueeze(2).expand_as(x_heads)
        interacted = interacted.permute(0, 2, 1, 3).reshape(B, N, D)
        return self.proj(interacted)


class MaskedTransformerBlock(nn.Module):
    """
    融合区域门控注意力与头部交互的 Transformer 模块。
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = RegionGatedMultiHeadAttention(dim, num_heads, dropout)
        self.head_interaction = HeadInteractionAttention(dim, num_heads)

        self.norm2 = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(
        self,
        x: torch.Tensor,
        masks: torch.Tensor,
        lambda_r: torch.Tensor,
        theta_r: torch.Tensor,
        mask_weights: torch.Tensor
    ):
        attn_out, gate = self.attn(self.norm1(x), masks, lambda_r, theta_r, mask_weights)
        x = x + self.head_interaction(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x, mask_weights, gate


class Adapter(nn.Module):
    """
    LAMM 引导的 12 层 Transformer 适配器，16 个注意力头，并与 CLIP 特征交互。
    """

    def __init__(self, vit_name, num_quires, fusion_map, mlp_dim, mlp_out_dim, head_num, device):
        super().__init__()
        del vit_name, mlp_dim, mlp_out_dim  # unused but kept for interface compatibility
        self.device = device
        self.num_layers = 12
        self.num_heads = head_num
        self.embed_dim = 768
        self.patch_size = 14
        self.img_size = 224
        self.grid_size = self.img_size // self.patch_size
        self.num_patches = self.grid_size ** 2
        self.num_quires = num_quires

        self.patch_embed = PatchEmbed(img_size=self.img_size, patch_size=self.patch_size, embed_dim=self.embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, self.embed_dim))

        self.mask_processor = MaskProcessor(patch_size=self.patch_size, img_size=self.img_size,
                                            num_heads=self.num_heads)
        self.lamm = LAMM(self.embed_dim, self.num_layers, self.num_heads)
        self.blocks = nn.ModuleList([
            MaskedTransformerBlock(self.embed_dim, self.num_heads) for _ in range(self.num_layers)
        ])

        self.norm = nn.LayerNorm(self.embed_dim)

        self.fusion_map = fusion_map
        self.fusion_modules = nn.ModuleDict()

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _prepare_inputs(self, image: torch.Tensor):
        if image.shape[-1] != self.img_size or image.shape[-2] != self.img_size:
            image = F.interpolate(image, size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
        tokens = self.patch_embed(image)
        B = tokens.shape[0]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, tokens], dim=1)
        x = x + self.pos_embed
        return x

    def _prepare_masks(
        self,
        region_masks: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        if region_masks is None:
            region_masks = torch.zeros(
                batch_size, 8, self.grid_size, self.grid_size, device=device, dtype=dtype
            )
        else:
            region_masks = region_masks.to(device=device, dtype=dtype)
            if region_masks.shape[-1] != self.grid_size or region_masks.shape[-2] != self.grid_size:
                region_masks = F.interpolate(
                    region_masks, size=(self.grid_size, self.grid_size),
                    mode='bilinear', align_corners=False
                )
        processed = self.mask_processor(region_masks)
        cls_mask = torch.zeros(batch_size, self.num_heads, 1, device=device, dtype=processed.dtype)
        processed = torch.cat([cls_mask, processed], dim=2)
        return processed

    def fuse(self, block_idx: int, x: torch.Tensor, clip_features: Dict, device: torch.device):
        if block_idx not in self.fusion_map:
            return x

        clip_layer = self.fusion_map[block_idx]
        key = str(block_idx)
        if key not in self.fusion_modules:
            clip_dim = clip_features[clip_layer].shape[2]
            self.fusion_modules[key] = Fusion(clip_dim, self.embed_dim).to(device)

        fusion_module = self.fusion_modules[key]
        patch_tokens = x[:, 1:, ...]
        fused_patches = fusion_module(patch_tokens, clip_features[clip_layer], (self.grid_size, self.grid_size))
        x = torch.cat([x[:, :1, ...], fused_patches], dim=1)
        return x

    def forward(self, data_dict, clip_features, inference=False):
        del inference  # not used but kept for interface parity
        image = data_dict['image']
        region_masks = data_dict.get('region_mask')

        x = self._prepare_inputs(image.to(self.device))
        masks = self._prepare_masks(region_masks, x.shape[0], x.device, x.dtype)

        prev_mask_weights = None
        mask_history_all: List[torch.Tensor] = []
        mask_history_recent: List[torch.Tensor] = []
        gate_history: List[torch.Tensor] = []

        for layer_idx, block in enumerate(self.blocks):
            mask_weights, lambda_r, theta_r = self.lamm(x, layer_idx, prev_mask_weights)
            x, updated_mask_weights, gate = block(x, masks, lambda_r, theta_r, mask_weights)
            prev_mask_weights = updated_mask_weights

            x = self.fuse(layer_idx + 1, x, clip_features, x.device)

            mask_history_all.append(updated_mask_weights)
            if layer_idx >= self.num_layers - 3:
                mask_history_recent.append(updated_mask_weights)
            gate_history.append(gate)

        x = self.norm(x)
        final_gate = gate_history[-1]  # [B, H, N, N]
        gate_cls_patch = final_gate[:, :, 0, 1:].reshape(x.shape[0], self.num_heads, self.grid_size, self.grid_size)

        final_mask_weights = prev_mask_weights
        if final_mask_weights is None:
            final_mask_weights = torch.full(
                (x.shape[0], self.num_heads), 1.0 / self.num_heads, device=x.device, dtype=x.dtype
            )
        norm_mask_weights = F.softmax(final_mask_weights, dim=-1)

        head_region_matrix = self.mask_processor.get_head_region_matrix(x.device, x.dtype)
        weighted_gate = gate_cls_patch * norm_mask_weights.unsqueeze(-1).unsqueeze(-1)
        region_logits = torch.einsum('bhij,hr->brij', weighted_gate, head_region_matrix)
        region_weights = norm_mask_weights @ head_region_matrix

        return {
            'gate_map': gate_cls_patch,
            'mask_weights_all': mask_history_all,
            'mask_weights_recent': mask_history_recent,
            'tokens': x,
            'region_masks': masks[:, :, 1:].reshape(masks.shape[0], self.num_heads, self.grid_size, self.grid_size),
            'region_logits': region_logits,
            'region_weights': region_weights,
            'final_mask_weights': norm_mask_weights,
        }
