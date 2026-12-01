# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from LW-DETR (https://github.com/Atten4Vis/LW-DETR)
# Copyright (c) 2024 Baidu. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Conditional DETR (https://github.com/Atten4Vis/ConditionalDETR)
# Copyright (c) 2021 Microsoft. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# ------------------------------------------------------------------------

"""
LW-DETR model and criterion classes
"""
import copy
import math
from operator import pos
from typing import Callable
import torch
import torch.nn.functional as F
from torch import nn

from rfdetr.util import box_ops
from rfdetr.util.misc import (NestedTensor, nested_tensor_from_tensor_list,
                       accuracy, get_world_size,
                       is_dist_avail_and_initialized)

from rfdetr.models.backbone import build_backbone
from rfdetr.models.matcher import build_matcher
from rfdetr.models.transformer import build_transformer
from rfdetr.models.segmentation_head import (
    CropAndResizeSegmentationHead,
    SegmentationHead,
    crop_instance_masks,
    crop_tensor_by_boxes,
    expand_normalized_boxes,
    resample_crops_between_boxes,
    get_uncertain_point_coords_with_randomness,
    paste_masks_in_image,
    point_sample,
    scale_coarse_probability_hint,
)

class LWDETR(nn.Module):
    """ This is the Group DETR v3 module that performs object detection """
    def __init__(self,
                 backbone,
                 transformer,
                 segmentation_head,
                 segmentation_refinement_head,
                 num_classes,
                 num_queries,
                 aux_loss=False,
                 group_detr=1,
                 two_stage=False,
                 lite_refpoint_refine=False,
                 bbox_reparam=False,
                 segmentation_mode='full_image',
                 segmentation_crop_size=(128, 64),
                 coarse_hint_scale=0.35,
                 segmentation_crop_box_scale=1.15,
                 coarse_hint_dropout=0.30,
                 crop_box_jitter_scale=(1.0, 1.0),
                 crop_box_jitter_shift=0.0):
        """ Initializes the model.
        Parameters:
            backbone: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            num_classes: number of object classes
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         Conditional DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
            group_detr: Number of groups to speed detr training. Default is 1.
            lite_refpoint_refine: TODO
        """
        super().__init__()
        self.num_queries = num_queries
        self.transformer = transformer
        hidden_dim = transformer.d_model
        self.class_embed = nn.Linear(hidden_dim, num_classes)
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        self.segmentation_mode = segmentation_mode
        self.segmentation_crop_size = tuple(segmentation_crop_size)
        self.coarse_hint_scale = float(coarse_hint_scale)
        self.segmentation_crop_box_scale = float(segmentation_crop_box_scale)
        self.coarse_hint_dropout = float(coarse_hint_dropout)
        # (train only) refine head crop box jitter. Without it the head only ever sees crops framed exactly by
        # the GT box (tooth = 1/segmentation_crop_box_scale of the crop) and learns to draw relative to the
        # crop frame instead of the image; at inference the crop comes from a predicted box, so a slightly
        # loose box becomes a proportionally larger mask (measured: rfdetr/scripts/crop_box_sensitivity.py).
        self.crop_box_jitter_scale = tuple(float(v) for v in crop_box_jitter_scale)
        self.crop_box_jitter_shift = float(crop_box_jitter_shift)
        if len(self.crop_box_jitter_scale) != 2 or not 0.0 < self.crop_box_jitter_scale[0] <= self.crop_box_jitter_scale[1]:
            raise ValueError("crop_box_jitter_scale must be (low, high) with 0 < low <= high.")
        if not 0.0 <= self.coarse_hint_dropout < 1.0:
            raise ValueError("coarse_hint_dropout must be in [0, 1).")
        if self.segmentation_crop_box_scale < 1.0:
            raise ValueError("segmentation_crop_box_scale must be at least 1.")
        self.segmentation_head = segmentation_head
        self.segmentation_refinement_head = segmentation_refinement_head
        
        query_dim=4
        self.refpoint_embed = nn.Embedding(num_queries * group_detr, query_dim)
        self.query_feat = nn.Embedding(num_queries * group_detr, hidden_dim)
        nn.init.constant_(self.refpoint_embed.weight.data, 0)

        self.backbone = backbone
        self.aux_loss = aux_loss
        self.group_detr = group_detr

        # iter update
        self.lite_refpoint_refine = lite_refpoint_refine
        if not self.lite_refpoint_refine:
            self.transformer.decoder.bbox_embed = self.bbox_embed
        else:
            self.transformer.decoder.bbox_embed = None

        self.bbox_reparam = bbox_reparam

        # init prior_prob setting for focal loss
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        self.class_embed.bias.data = torch.ones(num_classes) * bias_value

        # init bbox_mebed
        nn.init.constant_(self.bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(self.bbox_embed.layers[-1].bias.data, 0)

        # two_stage
        self.two_stage = two_stage
        if self.two_stage:
            self.transformer.enc_out_bbox_embed = nn.ModuleList(
                [copy.deepcopy(self.bbox_embed) for _ in range(group_detr)])
            self.transformer.enc_out_class_embed = nn.ModuleList(
                [copy.deepcopy(self.class_embed) for _ in range(group_detr)])

        self._export = False

    def reinitialize_detection_head(self, num_classes):
        base = self.class_embed.weight.shape[0]
        num_repeats = int(math.ceil(num_classes / base))
        self.class_embed.weight.data = self.class_embed.weight.data.repeat(num_repeats, 1)
        self.class_embed.weight.data = self.class_embed.weight.data[:num_classes]
        self.class_embed.bias.data = self.class_embed.bias.data.repeat(num_repeats)
        self.class_embed.bias.data = self.class_embed.bias.data[:num_classes]
        
        if self.two_stage:
            for enc_out_class_embed in self.transformer.enc_out_class_embed:
                enc_out_class_embed.weight.data = enc_out_class_embed.weight.data.repeat(num_repeats, 1)
                enc_out_class_embed.weight.data = enc_out_class_embed.weight.data[:num_classes]
                enc_out_class_embed.bias.data = enc_out_class_embed.bias.data.repeat(num_repeats)
                enc_out_class_embed.bias.data = enc_out_class_embed.bias.data[:num_classes]

    def _prepare_coarse_hint(self, probability: torch.Tensor) -> torch.Tensor:
        hint = scale_coarse_probability_hint(probability, self.coarse_hint_scale)
        if not self.training or self.coarse_hint_dropout == 0.0:
            return hint
        keep = torch.rand(
            (hint.shape[0], 1, 1, 1),
            device=hint.device,
            dtype=hint.dtype,
        ) >= self.coarse_hint_dropout
        return hint * keep

    def _predict_crop_masks(
        self,
        images: torch.Tensor,
        boxes: torch.Tensor,
        coarse_masks: torch.Tensor,
        padding_masks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits_per_image = []
        for batch_index, (image, image_boxes, image_coarse_masks) in enumerate(
            zip(images, boxes, coarse_masks)
        ):
            if padding_masks is not None:
                valid = ~padding_masks[batch_index]
                valid_h = int(valid.any(dim=1).sum().item())
                valid_w = int(valid.any(dim=0).sum().item())
                image = image[:, :valid_h, :valid_w]
            image_boxes = expand_normalized_boxes(image_boxes.detach(), self.segmentation_crop_box_scale)
            image_crops = crop_tensor_by_boxes(
                image[None],
                image_boxes[None],
                self.segmentation_crop_size,
            )[0]
            # Coarse masks cover the padded batch; ROI boxes refer to the valid image.
            probability_crops = crop_instance_masks(
                image_coarse_masks.detach().sigmoid(),
                image_boxes * image_boxes.new_tensor([
                    image.shape[-1] / images.shape[-1], image.shape[-2] / images.shape[-2],
                    image.shape[-1] / images.shape[-1], image.shape[-2] / images.shape[-2],
                ]),
                self.segmentation_crop_size,
            )[:, None]
            probability_crops = self._prepare_coarse_hint(probability_crops)
            refinement_input = torch.cat((image_crops, probability_crops), dim=1)
            refined_chunks = [
                self.segmentation_refinement_head(chunk)
                for chunk in refinement_input.split(32, dim=0)
            ]
            logits_per_image.append(torch.cat(refined_chunks, dim=0))
        return torch.stack(logits_per_image)

    @staticmethod
    def _jitter_crop_boxes(boxes: torch.Tensor, scale_range=(1.0, 1.0), max_shift: float = 0.0) -> torch.Tensor:
        """Randomly rescale (per axis) and shift normalized cxcywh GT boxes for the refine-head crops."""
        low, high = scale_range
        if low == 1.0 and high == 1.0 and max_shift == 0.0:
            return boxes
        scale = torch.empty_like(boxes[:, 2:]).uniform_(low, high)
        shift = (torch.rand_like(boxes[:, :2]) * 2.0 - 1.0) * max_shift * boxes[:, 2:]
        return torch.cat((boxes[:, :2] + shift, boxes[:, 2:] * scale), dim=-1)

    def _predict_target_crop_masks(
        self,
        images: torch.Tensor,
        targets,
        predicted_boxes: torch.Tensor,
        predicted_logits: torch.Tensor,
        coarse_masks: torch.Tensor,
        return_crop_boxes: bool = False,
    ):
        """Returns crop logits per image; with return_crop_boxes also the crop boxes per image. The crop boxes
        (expanded, jittered in training when enabled) are what the loss must use to crop the targets so
        prediction and target share one frame."""
        logits_per_image = []
        crop_boxes_per_image = []
        training = getattr(self, 'training', False)
        jitter_scale = getattr(self, 'crop_box_jitter_scale', (1.0, 1.0)) if training else (1.0, 1.0)
        jitter_shift = getattr(self, 'crop_box_jitter_shift', 0.0) if training else 0.0
        for image, target, image_boxes, image_logits, image_coarse_masks in zip(
            images, targets, predicted_boxes, predicted_logits, coarse_masks
        ):
            valid_h, valid_w = (int(value) for value in target['size'].tolist())
            image = image[:, :valid_h, :valid_w]
            boxes = target['boxes'].detach().clamp(0.0, 1.0)
            if boxes.shape[0] == 0:
                logits_per_image.append(
                    image.new_empty((0, *self.segmentation_crop_size))
                )
                crop_boxes_per_image.append(boxes.new_empty((0, 4)))
                continue

            with torch.no_grad():
                pairwise_iou, _ = box_ops.box_iou(
                    box_ops.box_cxcywh_to_xyxy(image_boxes.detach()),
                    box_ops.box_cxcywh_to_xyxy(boxes),
                )
                class_scores = image_logits.detach().sigmoid()[:, target['labels']]
                selected_queries = (pairwise_iou + 0.25 * class_scores).argmax(dim=0)

            selected_coarse_masks = image_coarse_masks[selected_queries]
            crop_boxes = expand_normalized_boxes(
                LWDETR._jitter_crop_boxes(boxes, jitter_scale, jitter_shift), self.segmentation_crop_box_scale
            )
            crop_boxes_per_image.append(crop_boxes)
            image_crops = crop_tensor_by_boxes(
                image[None],
                crop_boxes[None],
                self.segmentation_crop_size,
            )[0]
            # Sample the same physical region as image_crops on the padded coarse map.
            probability_crops = crop_instance_masks(
                selected_coarse_masks.detach().sigmoid(),
                crop_boxes * crop_boxes.new_tensor([
                    valid_w / images.shape[-1], valid_h / images.shape[-2],
                    valid_w / images.shape[-1], valid_h / images.shape[-2],
                ]),
                self.segmentation_crop_size,
            )[:, None]
            probability_crops = self._prepare_coarse_hint(probability_crops)
            refinement_input = torch.cat((image_crops, probability_crops), dim=1)
            logits_per_image.append(
                self.segmentation_refinement_head(refinement_input)
            )
        if return_crop_boxes:
            return logits_per_image, crop_boxes_per_image
        return logits_per_image

    def export(self):
        self._export = True
        self._forward_origin = self.forward
        self.forward = self.forward_export
        for name, m in self.named_modules():
            if hasattr(m, "export") and isinstance(m.export, Callable) and hasattr(m, "_export") and not m._export:
                m.export()

    def forward(self, samples: NestedTensor, targets=None):
        """ The forward expects a NestedTensor, which consists of:
               - samples.tensor: batched images, of shape [batch_size x 3 x H x W]
               - samples.mask: a binary mask of shape [batch_size x H x W], containing 1 on padded pixels

            It returns a dict with the following elements:
               - "pred_logits": the classification logits (including no-object) for all queries.
                                Shape= [batch_size x num_queries x num_classes]
               - "pred_boxes": The normalized boxes coordinates for all queries, represented as
                               (center_x, center_y, width, height). These values are normalized in [0, 1],
                               relative to the size of each individual image (disregarding possible padding).
                               See PostProcess for information on how to retrieve the unnormalized bounding box.
               - "aux_outputs": Optional, only returned when auxilary losses are activated. It is a list of
                                dictionnaries containing the two above keys for each decoder layer.
        """
        if isinstance(samples, (list, torch.Tensor)):
            samples = nested_tensor_from_tensor_list(samples)
        features, poss = self.backbone(samples)

        srcs = []
        masks = []
        for l, feat in enumerate(features):
            src, mask = feat.decompose()
            srcs.append(src)
            masks.append(mask)
            assert mask is not None

        if self.training:
            refpoint_embed_weight = self.refpoint_embed.weight
            query_feat_weight = self.query_feat.weight
        else:
            # only use one group in inference
            refpoint_embed_weight = self.refpoint_embed.weight[:self.num_queries]
            query_feat_weight = self.query_feat.weight[:self.num_queries]

        hs, ref_unsigmoid, hs_enc, ref_enc = self.transformer(
            srcs, masks, poss, refpoint_embed_weight, query_feat_weight)

        if hs is not None:
            if self.bbox_reparam:
                outputs_coord_delta = self.bbox_embed(hs)
                outputs_coord_cxcy = outputs_coord_delta[..., :2] * ref_unsigmoid[..., 2:] + ref_unsigmoid[..., :2]
                outputs_coord_wh = outputs_coord_delta[..., 2:].exp() * ref_unsigmoid[..., 2:]
                outputs_coord = torch.concat(
                    [outputs_coord_cxcy, outputs_coord_wh], dim=-1
                )
            else:
                outputs_coord = (self.bbox_embed(hs) + ref_unsigmoid).sigmoid()

            outputs_class = self.class_embed(hs)

            outputs_masks = None
            if self.segmentation_head is not None:
                outputs_masks = self.segmentation_head(
                    features[0].tensors, hs, samples.tensors.shape[-2:]
                )

            out = {'pred_logits': outputs_class[-1], 'pred_boxes': outputs_coord[-1]}
            if self.segmentation_head is not None:
                coarse_masks = outputs_masks[-1]
                out['pred_masks_coarse'] = coarse_masks
                if self.segmentation_mode == 'crop_and_resize':
                    if self.training and targets is not None:
                        out['pred_masks'] = coarse_masks
                        out['pred_mask_crops'], out['pred_mask_crop_boxes'] = self._predict_target_crop_masks(
                            samples.tensors, targets, outputs_coord[-1],
                            outputs_class[-1], coarse_masks, return_crop_boxes=True,
                        )
                    else:
                        out['pred_masks'] = self._predict_crop_masks(
                            samples.tensors, outputs_coord[-1], coarse_masks,
                            samples.mask,
                        )
                else:
                    out['pred_masks'] = coarse_masks
            if self.aux_loss:
                out['aux_outputs'] = self._set_aux_loss(
                    outputs_class, outputs_coord, outputs_masks
                )

        if self.two_stage:
            group_detr = self.group_detr if self.training else 1
            hs_enc_list = hs_enc.chunk(group_detr, dim=1)
            cls_enc = []
            for g_idx in range(group_detr):
                cls_enc_gidx = self.transformer.enc_out_class_embed[g_idx](hs_enc_list[g_idx])
                cls_enc.append(cls_enc_gidx)

            cls_enc = torch.cat(cls_enc, dim=1)

            masks_enc = None
            if self.segmentation_head is not None:
                masks_enc = self.segmentation_head(
                    features[0].tensors,
                    [hs_enc,],
                    samples.tensors.shape[-2:],
                    skip_blocks=True,
                )
                masks_enc = torch.cat(masks_enc, dim=1)

            if hs is not None:
                out['enc_outputs'] = {'pred_logits': cls_enc, 'pred_boxes': ref_enc}
                if masks_enc is not None:
                    out['enc_outputs']['pred_masks'] = masks_enc
            else:
                out = {'pred_logits': cls_enc, 'pred_boxes': ref_enc}
                if self.segmentation_head is not None:
                    if self.segmentation_mode == 'crop_and_resize':
                        out['pred_masks_coarse'] = masks_enc
                        out['pred_masks'] = self._predict_crop_masks(
                            samples.tensors, ref_enc, masks_enc, samples.mask
                        )
                    else:
                        out['pred_masks'] = masks_enc

        return out

    def forward_export(self, tensors):
        srcs, _, poss = self.backbone(tensors)
        # only use one group in inference
        refpoint_embed_weight = self.refpoint_embed.weight[:self.num_queries]
        query_feat_weight = self.query_feat.weight[:self.num_queries]

        hs, ref_unsigmoid, hs_enc, ref_enc = self.transformer(
            srcs, None, poss, refpoint_embed_weight, query_feat_weight)

        outputs_masks = None

        if hs is not None:
            if self.bbox_reparam:
                outputs_coord_delta = self.bbox_embed(hs)
                outputs_coord_cxcy = outputs_coord_delta[..., :2] * ref_unsigmoid[..., 2:] + ref_unsigmoid[..., :2]
                outputs_coord_wh = outputs_coord_delta[..., 2:].exp() * ref_unsigmoid[..., 2:]
                outputs_coord = torch.concat(
                    [outputs_coord_cxcy, outputs_coord_wh], dim=-1
                )
            else:
                outputs_coord = (self.bbox_embed(hs) + ref_unsigmoid).sigmoid()
            outputs_class = self.class_embed(hs)
            if self.segmentation_head is not None:
                coarse_masks = self.segmentation_head(
                    srcs[0], [hs,], tensors.shape[-2:]
                )[0]
                if self.segmentation_mode == 'crop_and_resize':
                    final_boxes = outputs_coord[-1] if outputs_coord.ndim == 4 else outputs_coord
                    outputs_masks = self._predict_crop_masks(
                        tensors, final_boxes, coarse_masks
                    )
                else:
                    outputs_masks = coarse_masks
        else:
            assert self.two_stage, "if not using decoder, two_stage must be True"
            outputs_class = self.transformer.enc_out_class_embed[0](hs_enc)
            outputs_coord = ref_enc
            if self.segmentation_head is not None:
                coarse_masks = self.segmentation_head(
                    srcs[0],
                    [hs_enc,],
                    tensors.shape[-2:],
                    skip_blocks=True,
                )[0]
                if self.segmentation_mode == 'crop_and_resize':
                    outputs_masks = self._predict_crop_masks(
                        tensors, outputs_coord, coarse_masks
                    )
                else:
                    outputs_masks = coarse_masks
        if outputs_masks is not None:
            return outputs_coord, outputs_class, outputs_masks
        else:
            return outputs_coord, outputs_class

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord, outputs_masks):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        if outputs_masks is not None:
            return [{'pred_logits': a, 'pred_boxes': b, 'pred_masks': c}
                    for a, b, c in zip(outputs_class[:-1], outputs_coord[:-1], outputs_masks[:-1])]
        else:
            return [{'pred_logits': a, 'pred_boxes': b}
                    for a, b in zip(outputs_class[:-1], outputs_coord[:-1])]

    def update_drop_path(self, drop_path_rate, vit_encoder_num_layers):
        """ """
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, vit_encoder_num_layers)]
        for i in range(vit_encoder_num_layers):
            if hasattr(self.backbone[0].encoder, 'blocks'): # Not aimv2
                if hasattr(self.backbone[0].encoder.blocks[i].drop_path, 'drop_prob'):
                    self.backbone[0].encoder.blocks[i].drop_path.drop_prob = dp_rates[i]
            else: # aimv2
                if hasattr(self.backbone[0].encoder.trunk.blocks[i].drop_path, 'drop_prob'):
                    self.backbone[0].encoder.trunk.blocks[i].drop_path.drop_prob = dp_rates[i]

    def update_dropout(self, drop_rate):
        for module in self.transformer.modules():
            if isinstance(module, nn.Dropout):
                module.p = drop_rate


class SetCriterion(nn.Module):
    """ This class computes the loss for Conditional DETR.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the outputs of the model
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """
    def __init__(self,
                num_classes,
                matcher,
                weight_dict,
                focal_alpha,
                losses,
                group_detr=1,
                sum_group_losses=False,
                use_varifocal_loss=False,
                use_position_supervised_loss=False,
                ia_bce_loss=False,
                mask_point_sample_ratio: int = 16,
                segmentation_mode: str = 'full_image',
                segmentation_crop_size=(128, 64),
                segmentation_crop_box_scale=1.15):
        """ Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            losses: list of all the losses to be applied. See get_loss for list of available losses.
            focal_alpha: alpha in Focal Loss
            group_detr: Number of groups to speed detr training. Default is 1.
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.focal_alpha = focal_alpha
        self.group_detr = group_detr
        self.sum_group_losses = sum_group_losses
        self.use_varifocal_loss = use_varifocal_loss
        self.use_position_supervised_loss = use_position_supervised_loss
        self.segmentation_mode = segmentation_mode
        self.segmentation_crop_size = tuple(segmentation_crop_size)
        self.segmentation_crop_box_scale = float(segmentation_crop_box_scale)
        self.ia_bce_loss = ia_bce_loss
        self.mask_point_sample_ratio = mask_point_sample_ratio

    def loss_labels(self, outputs, targets, indices, num_boxes, log=True):
        """Classification loss (Binary focal loss)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits']

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        # is_empty = 
        if self.ia_bce_loss:
            
            alpha = self.focal_alpha
            gamma = 2 
            src_boxes = outputs['pred_boxes'][idx]
            target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

            iou_targets=torch.diag(box_ops.box_iou(
                box_ops.box_cxcywh_to_xyxy(src_boxes.detach()),
                box_ops.box_cxcywh_to_xyxy(target_boxes))[0])
            pos_ious = iou_targets.clone().detach()
            prob = src_logits.sigmoid()
            #init positive weights and negative weights
            pos_weights = torch.zeros_like(src_logits)
            neg_weights =  prob ** gamma

            pos_ind=[id for id in idx]
            pos_ind.append(target_classes_o)
            

            try:
                t = prob[pos_ind].pow(alpha) * pos_ious.pow(1 - alpha)
                t = torch.clamp(t, 0.01).detach()
                pos_weights[pos_ind] = t.to(pos_weights.dtype)
                neg_weights[pos_ind] = 1 - t.to(neg_weights.dtype)
            except Exception as e:
                pass
            # a reformulation of the standard loss_ce = - pos_weights * prob.log() - neg_weights * (1 - prob).log()
            # with a focus on statistical stability by using fused logsigmoid
            loss_ce = neg_weights * src_logits - F.logsigmoid(src_logits) * (pos_weights + neg_weights)
            loss_ce = loss_ce.sum() / num_boxes

        elif self.use_position_supervised_loss:
            src_boxes = outputs['pred_boxes'][idx]
            target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

            iou_targets=torch.diag(box_ops.box_iou(
                box_ops.box_cxcywh_to_xyxy(src_boxes.detach()),
                box_ops.box_cxcywh_to_xyxy(target_boxes))[0])
            pos_ious = iou_targets.clone().detach()
            # pos_ious_func = pos_ious ** 2
            pos_ious_func = pos_ious

            cls_iou_func_targets = torch.zeros((src_logits.shape[0], src_logits.shape[1],self.num_classes),
                                        dtype=src_logits.dtype, device=src_logits.device)

            pos_ind=[id for id in idx]
            pos_ind.append(target_classes_o)
            cls_iou_func_targets[pos_ind] = pos_ious_func
            norm_cls_iou_func_targets = cls_iou_func_targets \
                / (cls_iou_func_targets.view(cls_iou_func_targets.shape[0], -1, 1).amax(1, True) + 1e-8)
            loss_ce = position_supervised_loss(src_logits, norm_cls_iou_func_targets, num_boxes, alpha=self.focal_alpha, gamma=2) * src_logits.shape[1]

        elif self.use_varifocal_loss:
            src_boxes = outputs['pred_boxes'][idx]
            target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

            iou_targets=torch.diag(box_ops.box_iou(
                box_ops.box_cxcywh_to_xyxy(src_boxes.detach()),
                box_ops.box_cxcywh_to_xyxy(target_boxes))[0])
            pos_ious = iou_targets.clone().detach()

            cls_iou_targets = torch.zeros((src_logits.shape[0], src_logits.shape[1],self.num_classes),
                                        dtype=src_logits.dtype, device=src_logits.device)

            pos_ind=[id for id in idx]
            pos_ind.append(target_classes_o)
            cls_iou_targets[pos_ind] = pos_ious
            loss_ce = sigmoid_varifocal_loss(src_logits, cls_iou_targets, num_boxes, alpha=self.focal_alpha, gamma=2) * src_logits.shape[1]
        else:
            target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                        dtype=torch.int64, device=src_logits.device)
            target_classes[idx] = target_classes_o

            target_classes_onehot = torch.zeros([src_logits.shape[0], src_logits.shape[1], src_logits.shape[2]+1],
                                                dtype=src_logits.dtype, layout=src_logits.layout, device=src_logits.device)
            target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)

            target_classes_onehot = target_classes_onehot[:,:,:-1]
            loss_ce = sigmoid_focal_loss(src_logits, target_classes_onehot, num_boxes, alpha=self.focal_alpha, gamma=2) * src_logits.shape[1]
        losses = {'loss_ce': loss_ce}

        if log:
            # TODO this should probably be a separate loss, not hacked in this one here
            losses['class_error'] = 100 - accuracy(src_logits[idx], target_classes_o)[0]
        return losses

    @torch.no_grad()
    def loss_cardinality(self, outputs, targets, indices, num_boxes):
        """ Compute the cardinality error, ie the absolute error in the number of predicted non-empty boxes
        This is not really a loss, it is intended for logging purposes only. It doesn't propagate gradients
        """
        pred_logits = outputs['pred_logits']
        device = pred_logits.device
        tgt_lengths = torch.as_tensor([len(v["labels"]) for v in targets], device=device)
        # Count the number of predictions that are NOT "no-object" (which is the last class)
        card_pred = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())
        losses = {'cardinality_error': card_err}
        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
           targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
           The target boxes are expected in format (center_x, center_y, w, h), normalized by the image size.
        """
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')

        losses = {}
        losses['loss_bbox'] = loss_bbox.sum() / num_boxes

        loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(
            box_ops.box_cxcywh_to_xyxy(src_boxes),
            box_ops.box_cxcywh_to_xyxy(target_boxes)))
        losses['loss_giou'] = loss_giou.sum() / num_boxes
        return losses
    

    def _loss_crop_masks(self, outputs, targets):
        logits_per_image = outputs.get('pred_mask_crops')
        if logits_per_image is None:
            raise KeyError("pred_mask_crops missing for crop_and_resize segmentation.")

        crop_logits = []
        crop_targets = []
        crop_overlaps = []
        crop_neighbors = []
        crop_images = []
        weight_dict = getattr(self, 'weight_dict', None) or {}
        use_edge = weight_dict.get('loss_mask_refine_edge', 0.0) > 0 and all(
            'image' in target for target in targets
        )
        use_pair = weight_dict.get('loss_mask_refine_pair', 0.0) > 0
        pair_inputs = []
        crop_boxes_per_image = outputs.get('pred_mask_crop_boxes')
        for image_index, (logits, target) in enumerate(zip(logits_per_image, targets)):
            if crop_boxes_per_image is not None:
                # the frame the model actually cropped (GT box, expanded, possibly jittered)
                target_crop_boxes = crop_boxes_per_image[image_index].detach()
            else:
                target_crop_boxes = expand_normalized_boxes(
                    target['boxes'], self.segmentation_crop_box_scale
                )
            # collate_fn pads masks, but target boxes stay normalized to target['size'].
            valid_h, valid_w = (target['size'] if 'size' in target else target['masks'].shape[-2:])
            full_masks = target['masks'][..., :int(valid_h), :int(valid_w)].float()
            target_crops = crop_instance_masks(
                full_masks,
                target_crop_boxes,
                self.segmentation_crop_size,
            )
            if logits.shape != target_crops.shape:
                raise ValueError(
                    f"Crop mask shape mismatch: {tuple(logits.shape)} != "
                    f"{tuple(target_crops.shape)}"
                )
            # Per-instance footprint that's also claimed by at least one sibling
            # instance in the same image (teeth that genuinely touch/overlap),
            # cropped with that instance's own box so it lines up with target_crops.
            covered_by_others = (full_masks.sum(dim=0, keepdim=True) - full_masks) > 0.5
            overlap_full = full_masks * covered_by_others
            overlap_crops = crop_instance_masks(
                overlap_full,
                target_crop_boxes,
                self.segmentation_crop_size,
            )
            # Pixels owned by a sibling GT tooth but NOT by this instance: predicting them
            # is bleed into the neighbour's exclusive area (the counterpart of overlap_full).
            neighbor_full = covered_by_others.float() * (1.0 - full_masks)
            neighbor_crops = crop_instance_masks(
                neighbor_full,
                target_crop_boxes,
                self.segmentation_crop_size,
            )
            if use_edge:
                gray = target['image'].float().mean(dim=0)[
                    :int(target['size'][0]), :int(target['size'][1])
                ]
                crop_images.append(crop_tensor_by_boxes(
                    gray[None, None],
                    target_crop_boxes[None].detach(),
                    self.segmentation_crop_size,
                )[0, :, 0])
            if use_pair:
                pair_inputs.append((logits, target_crops, target_crop_boxes))
            crop_logits.append(logits)
            crop_targets.append(target_crops)
            crop_overlaps.append(overlap_crops)
            crop_neighbors.append(neighbor_crops)

        if not crop_logits or sum(item.shape[0] for item in crop_logits) == 0:
            zero = outputs['pred_logits'].sum() * 0.0
            return {
                'loss_mask_refine_ce': zero,
                'loss_mask_refine_dice': zero,
                'loss_mask_refine_boundary': zero,
                'loss_mask_refine_outer': zero,
                'loss_mask_refine_overlap': zero,
                'loss_mask_refine_neighbor': zero,
                'loss_mask_refine_edge': zero,
                'loss_mask_refine_pair': zero,
            }

        src_masks = torch.cat(crop_logits, dim=0)
        target_masks = torch.cat(crop_targets, dim=0).to(src_masks.dtype)
        overlap_masks = torch.cat(crop_overlaps, dim=0).to(src_masks.dtype)
        neighbor_masks = (torch.cat(crop_neighbors, dim=0) > 0.5).to(src_masks.dtype)
        loss_mask_refine_ce = F.binary_cross_entropy_with_logits(
            src_masks, target_masks, reduction='none'
        ).mean(dim=(1, 2)).mean()

        probabilities = src_masks.sigmoid()
        numerator = 2.0 * (probabilities * target_masks).sum(dim=(1, 2)) + 1.0
        denominator = (
            probabilities.sum(dim=(1, 2)) + target_masks.sum(dim=(1, 2)) + 1.0
        )
        loss_mask_refine_dice = (1.0 - numerator / denominator).mean()

        target_4d = target_masks[:, None]
        with torch.no_grad():
            dilated = F.max_pool2d(target_4d, kernel_size=5, stride=1, padding=2)
            eroded = -F.max_pool2d(-target_4d, kernel_size=5, stride=1, padding=2)
            boundary = (dilated - eroded).clamp(0, 1)[:, 0]
            outer_ring = (dilated - target_4d).clamp(0, 1)[:, 0]
        boundary_bce = F.binary_cross_entropy_with_logits(
            src_masks, target_masks, reduction='none'
        )
        loss_mask_refine_boundary = (
            boundary_bce * (1.0 + 4.0 * boundary)
        ).mean(dim=(1, 2)).mean()
        loss_mask_refine_outer = (
            (boundary_bce * outer_ring).sum(dim=(1, 2))
            / outer_ring.sum(dim=(1, 2)).clamp_min(1.0)
        ).mean()
        # Instances with no overlapping sibling contribute 0 here (numerator and
        # clamped denominator both reflect an empty region), so this only pulls on
        # genuinely touching/overlapping teeth instead of diluting into the mean
        # over mostly-non-overlapping crops the way the plain ce/dice terms do.
        loss_mask_refine_overlap = (
            (boundary_bce * overlap_masks).sum(dim=(1, 2))
            / overlap_masks.sum(dim=(1, 2)).clamp_min(1.0)
        ).mean()

        # Symmetric counterpart of the overlap term: BCE (target = 0) averaged over the
        # neighbour-exclusive pixels of each crop. Instances with no neighbour in the crop give 0.
        loss_mask_refine_neighbor = (
            (boundary_bce * neighbor_masks).sum(dim=(1, 2))
            / neighbor_masks.sum(dim=(1, 2)).clamp_min(1.0)
        ).mean()

        if use_edge:
            loss_mask_refine_edge = self._edge_align_loss(
                probabilities, torch.cat(crop_images, dim=0), target_4d
            )
        else:
            loss_mask_refine_edge = src_masks.sum() * 0.0

        if use_pair:
            loss_mask_refine_pair = self._pair_excess_overlap_loss(pair_inputs).to(src_masks.dtype)
        else:
            loss_mask_refine_pair = src_masks.sum() * 0.0

        return {
            'loss_mask_refine_ce': loss_mask_refine_ce,
            'loss_mask_refine_dice': loss_mask_refine_dice,
            'loss_mask_refine_boundary': loss_mask_refine_boundary,
            'loss_mask_refine_outer': loss_mask_refine_outer,
            'loss_mask_refine_overlap': loss_mask_refine_overlap,
            'loss_mask_refine_neighbor': loss_mask_refine_neighbor,
            'loss_mask_refine_edge': loss_mask_refine_edge,
            'loss_mask_refine_pair': loss_mask_refine_pair,
        }

    @staticmethod
    def _pair_excess_overlap_loss(pair_inputs, min_area_px=64.0):
        """Pairwise excess-overlap loss for crop masks.

        For every ordered pair (i, j) of GT teeth in an image whose crop boxes intersect, tooth j's predicted
        probability map is resampled into tooth i's crop frame and the *jointly predicted* area that is not a
        GT overlap of the two teeth is measured:

            excess(i, j) = sum_x  p_i(x) * p_j(x) * (1 - g_i(x) * g_j(x))
            loss(i, j)   = excess(i, j) / min(area(g_i), area(g_j))        (areas in i's crop pixels)

        i.e. the over-detected overlap as a fraction of the smaller tooth -- the quantity the overlap
        evaluation reports (pred overlap outside GT overlap). Unlike the per-pixel BCE re-weightings
        (outer / neighbor) this cannot shrink a mask on its own: a pixel claimed by only one tooth has zero
        loss and zero gradient, and a genuine GT overlap (sources labelled with overlapping teeth) is not
        penalised. Both teeth receive gradient on the shared pixels; the plain BCE/dice terms decide which
        one keeps them.

        pair_inputs: list of (logits [N, H, W], target_crops [N, H, W], crop_boxes [N, 4] normalized cxcywh).
        Returns the mean over all neighbouring ordered pairs in the batch (0 if there is none).
        """
        ratios = []
        reference = None
        for logits, target_crops, boxes in pair_inputs:
            reference = logits
            if logits.shape[0] < 2:
                continue
            boxes = boxes.detach().float()
            half = boxes[:, 2:] * 0.5
            lo, hi = boxes[:, :2] - half, boxes[:, :2] + half
            inter = (torch.minimum(hi[:, None], hi[None]) - torch.maximum(lo[:, None], lo[None])).clamp_min(0.0)
            neighbours = (inter[..., 0] > 0) & (inter[..., 1] > 0)
            neighbours.fill_diagonal_(False)
            i_idx, j_idx = neighbours.nonzero(as_tuple=True)
            if i_idx.numel() == 0:
                continue
            probabilities = logits.float().sigmoid()
            gt = target_crops.detach().float()
            p_j = resample_crops_between_boxes(probabilities[j_idx], boxes[j_idx], boxes[i_idx])
            g_j = resample_crops_between_boxes(gt[j_idx], boxes[j_idx], boxes[i_idx])
            not_gt_overlap = 1.0 - (gt[i_idx] * g_j).clamp(0.0, 1.0)
            excess = (probabilities[i_idx] * p_j * not_gt_overlap).sum(dim=(1, 2))
            # crop pixel area is proportional to the (expanded) box area: express both GT areas in i's pixels
            pixel_area = (boxes[:, 2] * boxes[:, 3]).clamp_min(1e-12)
            area_px = gt.sum(dim=(1, 2))
            area_j_in_i = area_px[j_idx] * pixel_area[j_idx] / pixel_area[i_idx]
            denominator = torch.minimum(area_px[i_idx], area_j_in_i).clamp_min(min_area_px)
            ratios.append(excess / denominator)
        if not ratios:
            return reference.sum() * 0.0 if reference is not None else torch.zeros(())
        return torch.cat(ratios).mean()

    @staticmethod
    def _edge_align_loss(probabilities, image_crops, target_4d, alpha=4.0, band_kernel=7):
        """Image-texture edge alignment for crop masks.

        Inside a band around the GT boundary, the predicted mask edge (|grad p|) should lie on
        image intensity edges (|grad I|). The loss is the |grad p|-weighted average of
        exp(-alpha * normalised |grad I|): ~0 when the predicted edge sits on a real edge,
        ~1 when it cuts through flat texture (e.g. the interior of a neighbouring tooth).
        Being a ratio it is invariant to how sharp the predicted edge is, so it neither
        rewards blurring nor shrinking -- it only moves the edge. GT still decides which
        edge (the band); the image decides where exactly within it.
        """
        dtype = probabilities.dtype
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            device=probabilities.device, dtype=torch.float32,
        ) / 8.0
        kernel = torch.stack([sobel_x, sobel_x.t()])[:, None]

        def grad_mag(x):
            x = F.pad(x[:, None].float(), (1, 1, 1, 1), mode='replicate')
            g = F.conv2d(x, kernel)
            return torch.sqrt(g.pow(2).sum(dim=1) + 1e-12)

        with torch.no_grad():
            # light blur first: trabecular bone / sensor noise would otherwise count as edges
            image = F.avg_pool2d(
                F.pad(image_crops[:, None].float(), (1, 1, 1, 1), mode='replicate'), 3, 1
            )[:, 0]
            image_grad = grad_mag(image)
            # per-crop contrast normalisation (exposure differs a lot between sources)
            scale = torch.quantile(image_grad.flatten(1), 0.9, dim=1).clamp_min(1e-4)
            image_edge = (image_grad / scale[:, None, None]).clamp(0.0, 1.0)
            flatness = torch.exp(-alpha * image_edge)
            pad = band_kernel // 2
            target = target_4d.float()
            band = (
                F.max_pool2d(target, band_kernel, 1, pad)
                + F.max_pool2d(-target, band_kernel, 1, pad)
            ).clamp(0, 1)[:, 0]
        pred_edge = grad_mag(probabilities) * band
        per_instance = (pred_edge * flatness).sum(dim=(1, 2)) / pred_edge.sum(dim=(1, 2)).clamp_min(1e-6)
        valid = (band.sum(dim=(1, 2)) > 0).float()
        return ((per_instance * valid).sum() / valid.sum().clamp_min(1.0)).to(dtype)

    def loss_masks(self, outputs, targets, indices, num_boxes):
        """Compute BCE-with-logits and Dice losses for segmentation masks on matched pairs.
        Expects outputs to contain 'pred_masks' of shape [B, Q, H, W] and targets with key 'masks'.
        """
        mask_key = 'pred_masks_coarse' if 'pred_masks_coarse' in outputs else 'pred_masks'
        assert mask_key in outputs, f"{mask_key} missing in model outputs"
        pred_masks = outputs[mask_key]  # [B, Q, H, W]
        # gather matched prediction masks
        idx = self._get_src_permutation_idx(indices)
        src_masks = pred_masks[idx]  # [N, H, W]
        # handle no matches
        if src_masks.numel() == 0:
            losses = {
                'loss_mask_ce': src_masks.sum(),
                'loss_mask_dice': src_masks.sum(),
                'loss_mask_boundary': src_masks.sum(),
            }
            if 'pred_mask_crops' in outputs:
                losses.update(self._loss_crop_masks(outputs, targets))
            return losses
        # gather matched target masks
        target_masks = torch.cat([t['masks'][j] for t, (_, j) in zip(targets, indices)], dim=0)  # [N, Ht, Wt]
        
        # No need to upsample predictions as we are using normalized coordinates :)
        # N x 1 x H x W
        src_masks = src_masks.unsqueeze(1)
        target_masks = target_masks.unsqueeze(1).float()

        num_points = max(src_masks.shape[-2], src_masks.shape[-2] * src_masks.shape[-1] // self.mask_point_sample_ratio)

        with torch.no_grad():
            # sample point_coords
            point_coords = get_uncertain_point_coords_with_randomness(
                src_masks,
                lambda logits: calculate_uncertainty(logits),
                num_points,
                3,
                0.75,
            )
            # get gt labels
            point_labels = point_sample(
                target_masks,
                point_coords,
                align_corners=False,
                mode="nearest",
            ).squeeze(1)

        point_logits = point_sample(
            src_masks,
            point_coords,
            align_corners=False,
        ).squeeze(1)

        losses = {
            "loss_mask_ce": sigmoid_ce_loss_jit(point_logits, point_labels, num_boxes),
            "loss_mask_dice": dice_loss_jit(point_logits, point_labels, num_boxes),
        }

        # Boundary-aware term: pixels whose local neighborhood contains both fg/bg
        # (i.e. near the GT contour) get up-weighted in a BCE loss. This targets
        # low edge-contrast cases (metal/prosthetic artifacts) where the interior
        # of the mask is easy but the boundary is ambiguous and otherwise
        # under-supervised relative to the large flat interior region.
        with torch.no_grad():
            dilated = F.max_pool2d(target_masks, kernel_size=5, stride=1, padding=2)
            eroded = -F.max_pool2d(-target_masks, kernel_size=5, stride=1, padding=2)
            boundary_map = (dilated - eroded).clamp(0, 1)
            boundary_weight = point_sample(
                boundary_map,
                point_coords,
                align_corners=False,
            ).squeeze(1)

        bce = F.binary_cross_entropy_with_logits(point_logits, point_labels, reduction="none")
        loss_mask_boundary = (bce * (1.0 + 4.0 * boundary_weight)).sum(-1).mean() / num_boxes
        losses["loss_mask_boundary"] = loss_mask_boundary

        if 'pred_mask_crops' in outputs:
            losses.update(self._loss_crop_masks(outputs, targets))

        del src_masks
        del target_masks
        return losses
    
 
    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'cardinality': self.loss_cardinality,
            'boxes': self.loss_boxes,
            'masks': self.loss_masks,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets):
        """ This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        group_detr = self.group_detr if self.training else 1
        outputs_without_aux = {k: v for k, v in outputs.items() if k != 'aux_outputs'}

        # Retrieve the matching between the outputs of the last layer and the targets
        indices = self.matcher(outputs_without_aux, targets, group_detr=group_detr)

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_boxes = sum(len(t["labels"]) for t in targets)
        if not self.sum_group_losses:
            num_boxes = num_boxes * group_detr
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes))

        # In case of auxiliary losses, repeat detection losses for intermediate layers.
        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                indices = self.matcher(aux_outputs, targets, group_detr=group_detr)
                for loss in self.losses:
                    kwargs = {}
                    if loss == 'labels':
                        kwargs = {'log': False}
                    l_dict = self.get_loss(
                        loss, aux_outputs, targets, indices, num_boxes, **kwargs
                    )
                    l_dict = {k + f'_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

        if 'enc_outputs' in outputs:
            enc_outputs = outputs['enc_outputs']
            indices = self.matcher(enc_outputs, targets, group_detr=group_detr)
            for loss in self.losses:
                kwargs = {}
                if loss == 'labels':
                    kwargs['log'] = False
                l_dict = self.get_loss(
                    loss, enc_outputs, targets, indices, num_boxes, **kwargs
                )
                l_dict = {k + f'_enc': v for k, v in l_dict.items()}
                losses.update(l_dict)

        return losses


def sigmoid_focal_loss(inputs, targets, num_boxes, alpha: float = 0.25, gamma: float = 2):
    """
    Loss used in RetinaNet for dense detection: https://arxiv.org/abs/1708.02002.
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
        alpha: (optional) Weighting factor in range (0,1) to balance
                positive vs negative examples. Default = -1 (no weighting).
        gamma: Exponent of the modulating factor (1 - p_t) to
               balance easy vs hard examples.
    Returns:
        Loss tensor
    """
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    return loss.mean(1).sum() / num_boxes


def sigmoid_varifocal_loss(inputs, targets, num_boxes, alpha: float = 0.25, gamma: float = 2):
    prob = inputs.sigmoid()
    focal_weight = targets * (targets > 0.0).float() + \
            (1 - alpha) * (prob - targets).abs().pow(gamma) * \
            (targets <= 0.0).float()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    loss = ce_loss * focal_weight

    return loss.mean(1).sum() / num_boxes


def position_supervised_loss(inputs, targets, num_boxes, alpha: float = 0.25, gamma: float = 2):
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    loss = ce_loss * (torch.abs(targets - prob) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * (targets > 0.0).float() + (1 - alpha) * (targets <= 0.0).float()
        loss = alpha_t * loss

    return loss.mean(1).sum() / num_boxes


def dice_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_masks: float,
    ):
    """
    Compute the DICE loss, similar to generalized IOU for masks
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_masks


def _lazy_jit_script(fn):
    # Defers torch.jit.script() until first call instead of at import time,
    # since scripting needs fn's Python source and frozen builds don't ship it.
    state = {}

    def wrapper(*args, **kwargs):
        if "scripted" not in state:
            try:
                state["scripted"] = torch.jit.script(fn)
            except OSError:
                state["scripted"] = fn
        return state["scripted"](*args, **kwargs)

    return wrapper


dice_loss_jit = _lazy_jit_script(dice_loss)  # type: torch.jit.ScriptModule


def sigmoid_ce_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_masks: float,
    ):
    """
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    Returns:
        Loss tensor
    """
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")

    return loss.mean(1).sum() / num_masks


sigmoid_ce_loss_jit = _lazy_jit_script(sigmoid_ce_loss)  # type: torch.jit.ScriptModule


def calculate_uncertainty(logits):
    """
    We estimate uncerainty as L1 distance between 0.0 and the logit prediction in 'logits' for the
        foreground class in `classes`.
    Args:
        logits (Tensor): A tensor of shape (R, 1, ...) for class-specific or
            class-agnostic, where R is the total number of predicted masks in all images and C is
            the number of foreground classes. The values are logits.
    Returns:
        scores (Tensor): A tensor of shape (R, 1, ...) that contains uncertainty scores with
            the most uncertain locations having the highest uncertainty score.
    """
    assert logits.shape[1] == 1
    gt_class_logits = logits.clone()
    return -(torch.abs(gt_class_logits))


class PostProcess(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""
    def __init__(self, num_select=300, segmentation_mode='full_image',
                 segmentation_crop_box_scale=1.15) -> None:
        super().__init__()
        self.num_select = num_select
        self.segmentation_mode = segmentation_mode
        self.segmentation_crop_box_scale = float(segmentation_crop_box_scale)

    @torch.no_grad()
    def forward(self, outputs, target_sizes):
        """ Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size x 2] containing the size of each images of the batch
                          For evaluation, this must be the original image size (before any data augmentation)
                          For visualization, this should be the image size after data augment, but before padding
        """
        out_logits, out_bbox = outputs['pred_logits'], outputs['pred_boxes']
        out_masks = outputs.get('pred_masks', None)

        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

        prob = out_logits.sigmoid()
        topk_values, topk_indexes = torch.topk(prob.view(out_logits.shape[0], -1), self.num_select, dim=1)
        scores = topk_values
        topk_boxes = topk_indexes // out_logits.shape[2]
        labels = topk_indexes % out_logits.shape[2]
        boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
        mask_boxes = box_ops.box_cxcywh_to_xyxy(
            expand_normalized_boxes(out_bbox, self.segmentation_crop_box_scale)
        ) if self.segmentation_mode == 'crop_and_resize' else boxes
        boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1,1,4))
        mask_boxes = torch.gather(mask_boxes, 1, topk_boxes.unsqueeze(-1).repeat(1,1,4))

        # and from relative [0, 1] to absolute [0, height] coordinates
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]
        mask_boxes = mask_boxes * scale_fct[:, None, :]

        # Optionally gather masks corresponding to the same top-K queries and resize to original size
        results = []
        if out_masks is not None:
            for i in range(out_masks.shape[0]):
                res_i = {'scores': scores[i], 'labels': labels[i], 'boxes': boxes[i]}
                k_idx = topk_boxes[i]
                masks_i = torch.gather(out_masks[i], 0, k_idx.unsqueeze(-1).unsqueeze(-1).repeat(1, out_masks.shape[-2], out_masks.shape[-1]))  # [K, Hm, Wm]
                h, w = target_sizes[i].tolist()
                if self.segmentation_mode == 'crop_and_resize':
                    masks_i = paste_masks_in_image(
                        masks_i,
                        mask_boxes[i],
                        (int(h), int(w)),
                    )[:, None]
                else:
                    masks_i = F.interpolate(
                        masks_i.unsqueeze(1),
                        size=(int(h), int(w)),
                        mode='bilinear',
                        align_corners=False,
                    )
                res_i['masks'] = masks_i > 0.0
                results.append(res_i)
        else:
            results = [{'scores': s, 'labels': l, 'boxes': b} for s, l, b in zip(scores, labels, boxes)]

        return results


class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


def build_model(args):
    # the `num_classes` naming here is somewhat misleading.
    # it indeed corresponds to `max_obj_id + 1`, where max_obj_id
    # is the maximum id for a class in your dataset. For example,
    # COCO has a max_obj_id of 90, so we pass `num_classes` to be 91.
    # As another example, for a dataset that has a single class with id 1,
    # you should pass `num_classes` to be 2 (max_obj_id + 1).
    # For more details on this, check the following discussion
    # https://github.com/facebookresearch/detr/issues/108#issuecomment-650269223
    num_classes = args.num_classes + 1
    device = torch.device(args.device)


    backbone = build_backbone(
        encoder=args.encoder,
        vit_encoder_num_layers=args.vit_encoder_num_layers,
        pretrained_encoder=args.pretrained_encoder,
        window_block_indexes=args.window_block_indexes,
        drop_path=args.drop_path,
        out_channels=args.hidden_dim,
        out_feature_indexes=args.out_feature_indexes,
        projector_scale=args.projector_scale,
        use_cls_token=args.use_cls_token,
        hidden_dim=args.hidden_dim,
        position_embedding=args.position_embedding,
        freeze_encoder=args.freeze_encoder,
        layer_norm=args.layer_norm,
        target_shape=args.shape if hasattr(args, 'shape') else (args.resolution, args.resolution) if hasattr(args, 'resolution') else (640, 640),
        rms_norm=args.rms_norm,
        backbone_lora=args.backbone_lora,
        force_no_pretrain=args.force_no_pretrain,
        gradient_checkpointing=args.gradient_checkpointing,
        load_dinov2_weights=args.pretrain_weights is None,
        patch_size=args.patch_size,
        num_windows=args.num_windows,
        positional_encoding_size=args.positional_encoding_size,
        antialias=args.antialias,
        interp_mode=args.interp_mode,
    )
    if args.encoder_only:
        return backbone[0].encoder, None, None
    if args.backbone_only:
        return backbone, None, None

    args.num_feature_levels = len(args.projector_scale)
    transformer = build_transformer(args)

    segmentation_mode = getattr(args, 'segmentation_mode', 'full_image')
    segmentation_crop_size = tuple(
        getattr(args, 'segmentation_crop_size', (128, 64))
    )
    coarse_hint_scale = getattr(args, 'coarse_hint_scale', 0.35)
    segmentation_crop_box_scale = getattr(args, 'segmentation_crop_box_scale', 1.15)
    coarse_hint_dropout = getattr(args, 'coarse_hint_dropout', 0.30)
    crop_box_jitter_scale = tuple(getattr(args, 'crop_box_jitter_scale', (1.0, 1.0)))
    crop_box_jitter_shift = getattr(args, 'crop_box_jitter_shift', 0.0)
    if not args.segmentation_head:
        segmentation_head = None
        segmentation_refinement_head = None
    else:
        segmentation_head = SegmentationHead(
            args.hidden_dim,
            args.dec_layers,
            downsample_ratio=args.mask_downsample_ratio,
        )
        segmentation_refinement_head = (
            CropAndResizeSegmentationHead(output_size=segmentation_crop_size)
            if segmentation_mode == 'crop_and_resize'
            else None
        )

    model = LWDETR(
        backbone,
        transformer,
        segmentation_head,
        segmentation_refinement_head,
        segmentation_crop_box_scale=segmentation_crop_box_scale,
        coarse_hint_dropout=coarse_hint_dropout,
        crop_box_jitter_scale=crop_box_jitter_scale,
        crop_box_jitter_shift=crop_box_jitter_shift,
        coarse_hint_scale=coarse_hint_scale,
        num_classes=num_classes,
        num_queries=args.num_queries,
        aux_loss=args.aux_loss,
        group_detr=args.group_detr,
        two_stage=args.two_stage,
        lite_refpoint_refine=args.lite_refpoint_refine,
        bbox_reparam=args.bbox_reparam,
        segmentation_mode=segmentation_mode,
        segmentation_crop_size=segmentation_crop_size,
    )
    return model

def build_criterion_and_postprocessors(args):
    device = torch.device(args.device)
    segmentation_mode = getattr(args, 'segmentation_mode', 'full_image')
    segmentation_crop_size = tuple(
        getattr(args, 'segmentation_crop_size', (128, 64))
    )
    segmentation_crop_box_scale = getattr(
        args, 'segmentation_crop_box_scale', 1.15
    )
    matcher = build_matcher(args)
    weight_dict = {'loss_ce': args.cls_loss_coef, 'loss_bbox': args.bbox_loss_coef}
    weight_dict['loss_giou'] = args.giou_loss_coef
    if args.segmentation_head:
        weight_dict['loss_mask_ce'] = args.mask_ce_loss_coef
        weight_dict['loss_mask_dice'] = args.mask_dice_loss_coef
        weight_dict['loss_mask_boundary'] = getattr(args, 'mask_boundary_loss_coef', 2.0)
    # TODO this is a hack
    if args.aux_loss:
        aux_weight_dict = {}
        for i in range(args.dec_layers - 1):
            aux_weight_dict.update({k + f'_{i}': v for k, v in weight_dict.items()})
        if args.two_stage:
            aux_weight_dict.update({k + f'_enc': v for k, v in weight_dict.items()})
        weight_dict.update(aux_weight_dict)
    if segmentation_mode == 'crop_and_resize':
        weight_dict['loss_mask_refine_ce'] = args.mask_ce_loss_coef
        weight_dict['loss_mask_refine_dice'] = args.mask_dice_loss_coef
        weight_dict['loss_mask_refine_boundary'] = getattr(
            args, 'mask_boundary_loss_coef', 2.0
        )
        weight_dict['loss_mask_refine_outer'] = getattr(
            args, 'refine_outer_boundary_loss_coef', 4.0
        )
        weight_dict['loss_mask_refine_overlap'] = getattr(
            args, 'overlap_loss_coef', 4.0
        )
        weight_dict['loss_mask_refine_neighbor'] = getattr(
            args, 'neighbor_loss_coef', 0.0
        )
        weight_dict['loss_mask_refine_edge'] = getattr(
            args, 'edge_align_loss_coef', 0.0
        )
        weight_dict['loss_mask_refine_pair'] = getattr(
            args, 'pair_overlap_loss_coef', 0.0
        )

    losses = ['labels', 'boxes', 'cardinality']
    if args.segmentation_head:
        losses.append('masks')

    try:
        sum_group_losses = args.sum_group_losses
    except:
        sum_group_losses = False
    if args.segmentation_head:
        criterion = SetCriterion(args.num_classes + 1, matcher=matcher, weight_dict=weight_dict,
                                focal_alpha=args.focal_alpha, losses=losses, 
                                group_detr=args.group_detr, sum_group_losses=sum_group_losses,
                                use_varifocal_loss = args.use_varifocal_loss,
                                use_position_supervised_loss=args.use_position_supervised_loss,
                                ia_bce_loss=args.ia_bce_loss,
                                mask_point_sample_ratio=args.mask_point_sample_ratio,
                                segmentation_mode=segmentation_mode,
                                segmentation_crop_size=segmentation_crop_size,
                                segmentation_crop_box_scale=segmentation_crop_box_scale)
    else:
        criterion = SetCriterion(args.num_classes + 1, matcher=matcher, weight_dict=weight_dict,
                                focal_alpha=args.focal_alpha, losses=losses, 
                                group_detr=args.group_detr, sum_group_losses=sum_group_losses,
                                use_varifocal_loss = args.use_varifocal_loss,
                                use_position_supervised_loss=args.use_position_supervised_loss,
                                ia_bce_loss=args.ia_bce_loss)
    criterion.to(device)
    postprocess = PostProcess(
        num_select=args.num_select,
        segmentation_mode=segmentation_mode,
        segmentation_crop_box_scale=segmentation_crop_box_scale,
    )

    return criterion, postprocess
