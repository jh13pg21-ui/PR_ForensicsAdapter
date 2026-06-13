import numpy as np
from typing import List, Tuple
from sklearn import metrics
from torch import nn
from model.clip.clip import load
import torch
from model.adapters.adapter import Adapter
from .attn import RecAttnClip
from .layer import QueryMoLDProcess
import torch.nn.functional as F
from trainer.metrics.base_metrics_class import calculate_metrics_for_train


class DS(nn.Module):
    def __init__(self, clip_name,
                 adapter_vit_name,
                 num_quires,
                 fusion_map,
                 mlp_dim,
                 mlp_out_dim,
                 head_num,
                 device,
                 mode='video',
                 diversity_loss_weight=6.0,
                 cls_loss_weight=10.0,
                 l2_loss_weight=8.0,
                 l3_loss_weight=6.0,
                 attn_loss_weight=0.0,
                 attn_bce_pos_weight=1.0,
                 attn_pos_penalty=0.0,
                 attn_neg_penalty=0.0,
                 loss_ablation_mode: int = 5,
                 gba_scope: str = 'all',
                 attn_bias_scope: str = 'all'):
        super().__init__()
        self.device = device
        self.clip_model, self.processor = load(clip_name, device=device,download_root='/data/cuixinjie/weights')
        self.adapter = Adapter(vit_name=adapter_vit_name, num_quires=num_quires, fusion_map=fusion_map, mlp_dim=mlp_dim,
                               mlp_out_dim=mlp_out_dim, head_num=head_num, device=self.device)
        self.rec_attn_clip = RecAttnClip(self.clip_model.visual, num_quires, device=self.device, attn_bias_scope=attn_bias_scope)  # CLIP 主干保持冻结，仅保留互动作业
        clip_num_layers = len(list(self.clip_model.visual.transformer.resblocks.children()))
        clip_embed_dim = self.clip_model.visual.output_dim
        self.query_mold_process = QueryMoLDProcess(
            num_layers=clip_num_layers,
            num_quires=num_quires,
            embed_dim=clip_embed_dim,
            head_num=head_num,
            region_dim=8,
        )

        self.prob, self.label = [], []
        self.correct, self.total = 0, 0
        self.mode = mode
        self._freeze()
        self.cls_loss_weight = cls_loss_weight
        self.l2_loss_weight = l2_loss_weight
        self.l3_loss_weight = l3_loss_weight
        self.diversity_loss_weight = diversity_loss_weight
        self.attn_loss_weight = attn_loss_weight
        self.attn_bce_pos_weight = attn_bce_pos_weight
        self.attn_pos_penalty = attn_pos_penalty
        self.attn_neg_penalty = attn_neg_penalty
        self.loss_ablation_mode = loss_ablation_mode
        self.loss_flags = self._build_loss_flags(loss_ablation_mode)
        self._configure_gba_scope(gba_scope)
        if self.attn_loss_weight > 0:
            self.attn_bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(self.attn_bce_pos_weight, device=self.device))


    def _freeze(self):
        for name, param in self.named_parameters():
            if 'clip_model' in name :
                param.requires_grad = False

    def _build_loss_flags(self, mode: int):
        # l2/l3 始终参与
        enable_cls = mode in [1, 3, 4, 5]
        enable_div = mode in [2, 3, 5]
        enable_attn = mode in [2, 4, 5]
        return {
            'cls': enable_cls,
            'div': enable_div,
            'attn': enable_attn,
        }

    def _configure_gba_scope(self, scope: str):
        # 仅作用于视觉 Transformer；文本部分保持全开
        visual = getattr(self.clip_model, 'visual', None)
        if visual is None or not hasattr(visual, 'transformer'):
            return
        blocks = list(visual.transformer.resblocks)
        total = len(blocks)
        if total == 0:
            return

        def in_scope(idx: int) -> bool:
            if scope == 'all':
                return True
            if scope == 'front8':
                return idx < min(8, total)
            if scope == 'mid8':
                start = max((total // 3), 0)
                end = min(start + 8, total)
                return start <= idx < end
            if scope == 'back8':
                return idx >= max(total - 8, 0)
            return True

        for idx, block in enumerate(blocks):
            if hasattr(block, 'enable_gba'):
                block.enable_gba = in_scope(idx)

    def get_losses(self, data_dict, pred_dict):
        label = data_dict['label']  # N
        pred = pred_dict['cls']  # N x 2
        loss_l2 = pred_dict['loss_l2']
        loss_l3 = pred_dict['loss_l3']
        loss_div = pred_dict.get('loss_diversity', torch.tensor(0.0, device=pred.device))
        loss_attn = pred_dict.get('loss_attn', torch.tensor(0.0, device=pred.device))
        criterion = nn.CrossEntropyLoss()
        loss1 = criterion(pred.float(), label) if self.loss_flags['cls'] else pred.new_tensor(0.0)
        overall_loss = (
            (self.cls_loss_weight * loss1 if self.loss_flags['cls'] else 0)
            + self.l2_loss_weight * loss_l2
            + self.l3_loss_weight * loss_l3
            + (self.diversity_loss_weight * loss_div if self.loss_flags['div'] else 0)
            + (self.attn_loss_weight * loss_attn if self.loss_flags['attn'] else 0)
        )
        return {
            'cls': loss1,
            'loss_l2': loss_l2,
            'loss_l3': loss_l3,
            'loss_diversity': loss_div,
            'loss_attn': loss_attn,
            'overall': overall_loss
        }

    def get_train_metrics(self, data_dict, pred_dict):
        label = data_dict['label']
        pred = pred_dict['cls']
        auc, eer, acc, ap = calculate_metrics_for_train(label.detach(), pred.detach())
        metric_batch_dict = {'acc': acc, 'auc': auc, 'eer': eer, 'ap': ap}
        return metric_batch_dict

    def get_test_metrics(self):
        y_pred = np.concatenate(self.prob)
        y_true = np.concatenate(self.label)
        # auc
        fpr, tpr, thresholds = metrics.roc_curve(y_true, y_pred, pos_label=1)
        auc = metrics.auc(fpr, tpr)
        # eer
        fnr = 1 - tpr
        eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
        # ap
        ap = metrics.average_precision_score(y_true, y_pred)
        # acc
        acc = self.correct / self.total
        # reset the prob and label
        self.prob, self.label = [], []
        self.correct, self.total = 0, 0
        return {'acc': acc, 'auc': auc, 'eer': eer, 'ap': ap, 'pred': y_pred, 'label': y_true}

    def forward(self, data_dict, inference=False):
        images = data_dict['image']
        clip_images = F.interpolate(
            images,
            size=(224, 224),
            mode='bilinear',
            align_corners=False,
        )


        clip_features = self.clip_model.extract_features(clip_images, self.adapter.fusion_map.values())

        adapter_outputs = self.adapter(data_dict, clip_features, inference)
        gate_map = adapter_outputs['gate_map']
        mask_weights_history = adapter_outputs.get('mask_weights_all', [])
        region_logits = adapter_outputs.get('region_logits')
        region_weights = adapter_outputs.get('region_weights')
        final_mask_weights = adapter_outputs.get('final_mask_weights')

        clip_output, query_layers, loss_l2_clip, loss_l3_clip = self.rec_attn_clip(
            data_dict, clip_features, gate_map, inference, normalize=True, return_query_layers=True
        )
        if not torch.is_tensor(loss_l2_clip):
            loss_l2_clip = torch.tensor(float(loss_l2_clip), device=clip_output.device)
        if not torch.is_tensor(loss_l3_clip):
            loss_l3_clip = torch.tensor(float(loss_l3_clip), device=clip_output.device)

        loss_div = self.compute_mask_diversity_loss(mask_weights_history)

        query_mold_outputs = self.query_mold_process(
            query_layers=query_layers,
            gate_map=gate_map,
            final_mask_weights=final_mask_weights,
            region_weights=region_weights,
        )
        clip_cls_output = query_mold_outputs['logits']   # N2

        outputs = {
            'clip_cls_output': clip_cls_output,  # N 2
        }

        prob = torch.softmax(outputs['clip_cls_output'], dim=1)[:, 1]
        combined_mask = data_dict.get('combined_mask')
        loss_attn = gate_map.new_tensor(0.0)
        attn_prob_vis = None
        if self.loss_flags['attn'] and self.attn_loss_weight > 0 and combined_mask is not None:
            attn_logits = self.compute_attention_logits(gate_map, final_mask_weights)
            loss_attn, attn_prob_vis = self.compute_attention_alignment_loss(attn_logits, combined_mask, data_dict['label'])

        pred_dict = {
            'cls': outputs['clip_cls_output'],
            'prob': prob,
            'loss_l2': loss_l2_clip,
            'loss_l3': loss_l3_clip,
            'loss_diversity': loss_div,
            'gate_map': gate_map,
            'mask_weights': mask_weights_history,
            'region_logits': region_logits,
            'region_weights': region_weights,
            'final_mask_weights': final_mask_weights,
            'query_mold_layer_logits': query_mold_outputs['layer_logits'],
            'query_mold_layer_weights': query_mold_outputs['layer_weights'],
            'query_layers': query_layers.detach() if inference else None,
            'loss_attn': loss_attn,
            'attn_prob_vis': attn_prob_vis,
        }

        if inference:
            self.prob.append(
                pred_dict['prob']
                .detach()
                .squeeze()
                .cpu()
                .numpy()
            )
            self.label.append(
                data_dict['label']
                .detach()
                .squeeze()
                .cpu()
                .numpy()
            )
            # deal with acc
            _, prediction_class = torch.max(outputs['clip_cls_output'], 1)
            correct = (prediction_class == data_dict['label']).sum().item()
            self.correct += correct
            self.total += data_dict['label'].size(0)

        return pred_dict

    def compute_mask_diversity_loss(self, mask_weights_history: List[torch.Tensor]) -> torch.Tensor:
        if not mask_weights_history:
            return torch.tensor(0.0, device=self.device)

        layer_losses = []
        for weights in mask_weights_history:
            if weights is None or weights.numel() == 0:
                continue
            if weights.shape[0] < 2:
                continue
            norm_w = F.normalize(weights, p=2, dim=1)
            sim_matrix = norm_w @ norm_w.t()
            off_diag_sum = sim_matrix.sum() - torch.diagonal(sim_matrix, 0).sum()
            denom = weights.shape[0] * (weights.shape[0] - 1)
            layer_losses.append(off_diag_sum / denom)

        if not layer_losses:
            return torch.tensor(0.0, device=self.device)

        return torch.stack(layer_losses).mean()

    def compute_attention_logits(self, gate_map: torch.Tensor, final_mask_weights: torch.Tensor) -> torch.Tensor:
        weights = final_mask_weights.unsqueeze(-1).unsqueeze(-1)  # [B,H,1,1]
        attn_logits = (gate_map * weights).sum(dim=1, keepdim=True)
        return attn_logits

    def compute_attention_alignment_loss(self, attn_logits: torch.Tensor, combined_mask: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if combined_mask.dim() == 3:
            combined_mask = combined_mask.unsqueeze(1)
        gt = combined_mask.to(attn_logits.device).float()
        if gt.max() > 1.0:
            gt = (gt > 0.5).float()

        loss_bce = self.attn_bce(attn_logits, gt)
        attn_prob = torch.sigmoid(attn_logits)

        pos_mask = gt > 0.5
        neg_mask = gt <= 0.5

        if pos_mask.any():
            loss_pos = (1.0 - attn_prob)[pos_mask].mean()
        else:
            loss_pos = attn_logits.new_tensor(0.0)

        if neg_mask.any():
            loss_neg = attn_prob[neg_mask].mean()
        else:
            loss_neg = attn_logits.new_tensor(0.0)

        total_loss = loss_bce + self.attn_pos_penalty * loss_pos + self.attn_neg_penalty * loss_neg
        return total_loss, attn_prob.detach()
