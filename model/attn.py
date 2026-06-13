from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from model.layer import MLP

class ClipIntraBlock(nn.Module):
    def __init__(self,num_features):
        super().__init__()
        self.num_features = num_features
        self.conv_first =nn.Conv1d(in_channels=self.num_features, out_channels=192, kernel_size=1)
        self.relu = nn.ReLU()
        self.conv_second =nn.Conv1d(in_channels=192, out_channels=self.num_features, kernel_size=1)

    def forward(self, x, data_dict, clip_L, inference):

        intra_x = x.permute(1, 2, 0)  # LND -> NDL
        intra_x = intra_x[:, :, -clip_L:].float()  # N  clipD 256/196

        intra_x = self.conv_first(intra_x)  # N D 256
        intra_x = self.relu(intra_x)
        intra_x = intra_x.permute(0, 2, 1)  # NDL-> NLD
        if not inference:
            loss_l2, loss_l3 = self.intra_contra(intra_x, data_dict['clip_patch_label'], data_dict['label'], (16, 16))
        else:
            device = intra_x.device
            loss_l2 = torch.tensor(0.0, device=device)
            loss_l3 = torch.tensor(0.0, device=device)
        intra_x = intra_x.permute(0, 2, 1)  # NLD-> NDL
        intra_x = self.conv_second(intra_x)  # NDL
        # intra_x = self.relu(intra_x)

        intra_x = intra_x.permute(2, 0, 1)  # NDL- >LND
        # x LND
        # x[-clip_L:,...] = intra_x * 0.1 + x[-clip_L:, ...] * self.intra_scale 在B14 效果不错
        # x[-clip_L:, ...] = intra_x * self.intra_scale + x[-clip_L:, ...] * 0.9
        #x[-clip_L:, ...] = intra_x * 0.15 + x[-clip_L:, ...] * 0.95
        return intra_x, loss_l2, loss_l3

    def intra_contra(self, x, patch_labels, image_labels, spatial_shape):
        L = spatial_shape[0] * spatial_shape[1]  # 16 * 16 = 256
        device = x.device
        eps = 1e-6

        embeddings = x[:, -L:, ...]  # (N 256 D)
        embeddings = nn.functional.normalize(embeddings, dim=-1)

        fake_index = (image_labels == 1).nonzero(as_tuple=True)[0]
        real_index = (image_labels == 0).nonzero(as_tuple=True)[0]

        loss_intra = torch.tensor(0.0, device=device)
        loss_inter = torch.tensor(0.0, device=device)

        if fake_index.numel() > 0:
            fake_embeddings = embeddings[fake_index]
            ff_patch_labels = patch_labels[fake_index]
            fr_patch_labels = torch.logical_not(ff_patch_labels)

            f_fake_part = fake_embeddings * ff_patch_labels.unsqueeze(-1)
            f_real_part = fake_embeddings * fr_patch_labels.unsqueeze(-1)

            negative = torch.bmm(f_fake_part, f_real_part.permute(0, 2, 1)) / 0.5
            positive1 = torch.bmm(f_real_part, f_real_part.permute(0, 2, 1)) / 0.5

            l_neg = torch.sum(torch.exp(negative))
            l_pos1 = torch.sum(torch.exp(positive1))
            loss_real_intra = -torch.log((l_pos1 + eps) / (l_neg + l_pos1 + eps))
            loss_intra = loss_real_intra

        real_nums = len(real_index)
        fake_nums = len(fake_index)

        if real_nums != 0 and fake_nums != 0:
            fake_embeddings = embeddings[fake_index]
            real_embeddings = embeddings[real_index]

            if fake_nums >= real_nums:
                random_fake_index = torch.randperm(fake_nums, device=device)[:real_nums]
                random_fake_embeddings = fake_embeddings[random_fake_index]
                real_neg = torch.bmm(real_embeddings, random_fake_embeddings.permute(0, 2, 1)) / 0.5
                real_pos = torch.bmm(real_embeddings, real_embeddings.permute(0, 2, 1)) / 0.5
            else:
                random_real_index = torch.randperm(real_nums, device=device)[:fake_nums]
                random_real_embeddings = real_embeddings[random_real_index]
                real_neg = torch.bmm(random_real_embeddings, fake_embeddings.permute(0, 2, 1)) / 0.5
                real_pos = torch.bmm(random_real_embeddings, random_real_embeddings.permute(0, 2, 1)) / 0.5

            loss_real_neg = torch.sum(torch.exp(real_neg))
            loss_real_pos = torch.sum(torch.exp(real_pos))
            loss_inter = -torch.log((loss_real_pos + eps) / (loss_real_pos + loss_real_neg + eps))

        return loss_intra, loss_inter


class RecAttnClip(nn.Module):
    def __init__(self, vit, num_quires, device, attn_bias_scope: str = 'all'):
        super().__init__()
        self.vit = vit
        self.resblocks = self.vit.transformer.resblocks
        self.first_layer = 0
        self.clss_nums = num_quires
        self.ln_post = self.vit.ln_post
        self.proj = self.vit.proj
        self.num_features = self.vit.width
        self.device = device
        self.intra_scale = nn.Parameter(torch.zeros(1))
        self.intra_map = {6:0}
        self.clip_intra_blocks = nn.ModuleList([ClipIntraBlock(self.num_features).to(self.device) for _ in range(1)])
        self.attn_bias_scope = attn_bias_scope
        self._freeze()

    def _layer_in_scope(self, idx: int, total: int, scope: str) -> bool:
        if scope == 'all':
            return True
        # 24 层划分为前中后 8 层，若层数不同则按三等分近似
        third = max(total // 3, 1)
        if scope == 'front8':
            return idx < min(8, third)
        if scope == 'mid8':
            start = third
            end = min(start + 8, total - third)
            return start <= idx < end
        if scope == 'back8':
            return idx >= max(total - 8, total - third)
        return True

    def build_attn_mask(self, gate_map):
        num_heads = self.resblocks[0].attn.num_heads
        n, head, h, w = gate_map.shape

        assert head == num_heads, f"当前门控头数量 {head} 与 CLIP 头数 {num_heads} 不一致"

        q = self.clss_nums
        l = h * w

        gate_flat = gate_map.reshape(n, head, l).clamp(min=1e-6)
        attn_bias = torch.log(gate_flat)
        attn_bias = attn_bias.unsqueeze(2).repeat(1, 1, q, 1)
        attn_bias = attn_bias.reshape(n * head, q, l)

        attn_mask = attn_bias.new_zeros(q + 1 + l, q + 1 + l)
        attn_mask[:, :q] = -100
        attn_mask[torch.arange(q), torch.arange(q)] = 0
        attn_mask[:q, q] = -100
        attn_mask = attn_mask[None, ...].expand(
            n * head, -1, -1
        ).clone()
        attn_mask[:, :q, -l:] = attn_bias
        # attn_mask 形状为 (n*head, 1+q+l, 1+q+l)，会被复制到每一个视觉 Transformer 残差块中（ViT-L/14 为 24 个块）
        attn_biases = []
        total_layers = len(list(self.resblocks.children()))
        for idx, _ in enumerate(self.resblocks.children()):
            if self._layer_in_scope(idx, total_layers, self.attn_bias_scope):
                attn_biases.append(attn_mask)
            else:
                attn_biases.append(None)
        return attn_biases

    def _freeze(self):
        for name, param in self.named_parameters():
            if 'clip_intra_blocks' in name :
                param.requires_grad = True
            else:
                param.requires_grad = False


    def _post_process_query_tokens(self, query_tokens, normalize=False):
        query_tokens = self.ln_post(query_tokens)
        if self.proj is not None:
            query_tokens = query_tokens @ self.proj
        if normalize:
            query_tokens = F.normalize(query_tokens, dim=-1)
        return query_tokens

    def forward(self, data_dict, clip_features, gate_map, inference=False, normalize=False, return_query_layers=False):
        cls_token = clip_features[f'layer_{self.first_layer}_cls'].unsqueeze(1).permute(1, 0, 2).clone()  # ND->N1D->1ND
        vision_tokens = clip_features[self.first_layer].permute(1, 0, 2).clone()  # NLD->LND
        clss_token = cls_token.repeat(self.clss_nums, 1, 1)  # 1ND -> clss_nums, N,D

        x = torch.cat(
            [
                clss_token,
                cls_token,
                vision_tokens
            ],
            dim=0
        )  # (1+Q+L,N,D)
        x.requires_grad = True
        clip_L = vision_tokens.shape[0] #

        attn_biases = self.build_attn_mask(gate_map)

        loss_l2 = vision_tokens.new_tensor(0.0)
        loss_l3 = vision_tokens.new_tensor(0.0)
        query_layers = []
        for i, blocks in enumerate(self.resblocks.children()):

            x = blocks(x, attn_biases[i])
            if return_query_layers:
                query_layers.append(x[:self.clss_nums, ...].permute(1, 0, 2))
            if i == 6:
                intra_x, loss_l2_tmp, loss_l3_tmp = self.clip_intra_blocks[self.intra_map[i]](x, data_dict, clip_L, inference)
                loss_l2 = loss_l2 + loss_l2_tmp
                loss_l3 = loss_l3 + loss_l3_tmp
                x[-clip_L:, ...] = intra_x * 0.05 + x[-clip_L:, ...]

        x = x.permute(1, 0, 2)  # LND -> NLD
        clss_token = x[:, :self.clss_nums, :]
        clss_token = self._post_process_query_tokens(clss_token, normalize)

        if return_query_layers:
            query_layers = torch.stack(query_layers, dim=1)
            query_layers = self._post_process_query_tokens(query_layers, normalize)
            return clss_token, query_layers, loss_l2, loss_l3

        return clss_token, loss_l2, loss_l3
