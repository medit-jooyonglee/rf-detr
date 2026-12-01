# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------


import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit, prange
from typing import Callable

def scale_coarse_probability_hint(
    coarse_probability: torch.Tensor,
    scale: float = 0.35,
) -> torch.Tensor:
    """Center [0,1] probabilities at zero and limit their refinement strength."""
    if not 0.0 <= scale <= 1.0:
        raise ValueError("coarse_hint_scale must be between 0 and 1.")
    return (2.0 * coarse_probability - 1.0) * scale


def expand_normalized_boxes(
    boxes: torch.Tensor,
    scale: float = 1.15,
) -> torch.Tensor:
    """Expand normalized cxcywh boxes while keeping them inside the image."""
    if scale < 1.0:
        raise ValueError("segmentation_crop_box_scale must be at least 1.")
    cx, cy, width, height = boxes.unbind(-1)
    half_width = 0.5 * width * scale
    half_height = 0.5 * height * scale
    x0 = (cx - half_width).clamp(0.0, 1.0)
    y0 = (cy - half_height).clamp(0.0, 1.0)
    x1 = (cx + half_width).clamp(0.0, 1.0)
    y1 = (cy + half_height).clamp(0.0, 1.0)
    return torch.stack(
        ((x0 + x1) * 0.5, (y0 + y1) * 0.5, x1 - x0, y1 - y0),
        dim=-1,
    )


def _crop_grid(boxes: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
    """Build a grid_sample grid for normalized cxcywh boxes."""
    crop_h, crop_w = output_size
    boxes = boxes.clamp(0.0, 1.0)
    cx, cy, bw, bh = boxes.unbind(-1)
    bw = bw.clamp_min(1e-6)
    bh = bh.clamp_min(1e-6)

    ys = (torch.arange(crop_h, device=boxes.device, dtype=boxes.dtype) + 0.5) / crop_h
    xs = (torch.arange(crop_w, device=boxes.device, dtype=boxes.dtype) + 0.5) / crop_w
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')

    x0 = cx - 0.5 * bw
    y0 = cy - 0.5 * bh
    sample_x = x0[..., None, None] + grid_x * bw[..., None, None]
    sample_y = y0[..., None, None] + grid_y * bh[..., None, None]
    grid = torch.stack((sample_x, sample_y), dim=-1)
    return grid.mul(2.0).sub(1.0)


def crop_tensor_by_boxes(
    tensor: torch.Tensor,
    boxes: torch.Tensor,
    output_size: tuple[int, int] = (128, 64),
) -> torch.Tensor:
    """Crop BxCxHxW tensors with BxNx4 normalized cxcywh boxes."""
    if tensor.ndim != 4 or boxes.ndim != 3:
        raise ValueError("Expected tensor [B,C,H,W] and boxes [B,N,4].")
    batch_size, channels = tensor.shape[:2]
    if boxes.shape[0] != batch_size:
        raise ValueError("Tensor and boxes batch dimensions must match.")

    num_boxes = boxes.shape[1]
    crop_h, crop_w = output_size
    if num_boxes == 0:
        return tensor.new_empty((batch_size, 0, channels, crop_h, crop_w))

    source = tensor[:, None].expand(-1, num_boxes, -1, -1, -1)
    source = source.reshape(batch_size * num_boxes, channels, *tensor.shape[-2:])
    # grid_sample requires its input and grid to have the same floating dtype.
    # In particular, exported FP16 models produce FP16 boxes while training
    # targets are commonly FP32.  Build the grid in the tensor's dtype so both
    # paths remain valid.
    boxes = boxes.to(device=tensor.device, dtype=tensor.dtype)
    grid = _crop_grid(boxes, output_size).reshape(
        batch_size * num_boxes, crop_h, crop_w, 2
    )
    crops = F.grid_sample(
        source,
        grid,
        mode='bilinear',
        padding_mode='zeros',
        align_corners=False,
    )
    return crops.reshape(batch_size, num_boxes, channels, crop_h, crop_w)


def resample_crops_between_boxes(
    crops: torch.Tensor,
    src_boxes: torch.Tensor,
    dst_boxes: torch.Tensor,
) -> torch.Tensor:
    """Resample M crop maps from their own box frame into another box's crop frame.

    ``crops[m]`` is an (H, W) map covering ``src_boxes[m]`` (normalized cxcywh, the same convention as
    ``_crop_grid``: pixel centres at (i + 0.5) / size, align_corners=False). The result is that map seen on
    the crop grid of ``dst_boxes[m]``; locations outside the source box are 0 -- a crop-head prediction
    does not exist outside its own (expanded) box. Differentiable w.r.t. ``crops``.
    """
    if crops.ndim != 3 or src_boxes.shape != dst_boxes.shape or src_boxes.shape[0] != crops.shape[0]:
        raise ValueError("Expected crops [M,H,W] and boxes [M,4] for both source and destination.")
    if crops.shape[0] == 0:
        return crops
    crops = crops.float()
    src_boxes = src_boxes.detach().float().clamp(0.0, 1.0)
    dst_boxes = dst_boxes.detach().float()
    # destination crop pixel centres in image-normalized (x, y) in [0, 1]
    image_xy = _crop_grid(dst_boxes, tuple(crops.shape[-2:])).add(1.0).mul(0.5)
    cx, cy, bw, bh = src_boxes.unbind(-1)
    bw = bw.clamp_min(1e-6)
    bh = bh.clamp_min(1e-6)
    u = (image_xy[..., 0] - (cx - 0.5 * bw)[:, None, None]) / bw[:, None, None]
    v = (image_xy[..., 1] - (cy - 0.5 * bh)[:, None, None]) / bh[:, None, None]
    grid = torch.stack((u, v), dim=-1).mul(2.0).sub(1.0)
    return F.grid_sample(
        crops[:, None], grid, mode='bilinear', padding_mode='zeros', align_corners=False
    )[:, 0]


def crop_instance_masks(
    masks: torch.Tensor,
    boxes: torch.Tensor,
    output_size: tuple[int, int] = (128, 64),
) -> torch.Tensor:
    """Crop each NxHxW instance mask with its corresponding Nx4 box."""
    output_dtype = masks.dtype if masks.is_floating_point() else torch.float32
    if masks.shape[0] == 0:
        return masks.new_empty((0, *output_size), dtype=output_dtype)
    # Preserve floating-point precision for FP16 export. Integer/bool target
    # masks still need conversion because grid_sample only accepts floating
    # inputs.
    sampling_masks = masks if masks.is_floating_point() else masks.float()
    crops = crop_tensor_by_boxes(
        sampling_masks[:, None],
        boxes[:, None].detach(),
        output_size,
    )
    return crops[:, 0, 0]


def paste_masks_in_image(
    masks: torch.Tensor,
    boxes_xyxy: torch.Tensor,
    image_size: tuple[int, int],
) -> torch.Tensor:
    """Paste K ROI mask logits into K full-image canvases."""
    image_h, image_w = image_size
    pasted = masks.new_zeros((masks.shape[0], image_h, image_w))
    for index, (mask, box) in enumerate(zip(masks, boxes_xyxy)):
        x0 = max(int(torch.floor(box[0]).item()), 0)
        y0 = max(int(torch.floor(box[1]).item()), 0)
        x1 = min(int(torch.ceil(box[2]).item()), image_w)
        y1 = min(int(torch.ceil(box[3]).item()), image_h)
        if x1 <= x0 or y1 <= y0:
            continue
        resized = F.interpolate(
            mask[None, None],
            size=(y1 - y0, x1 - x0),
            mode='bilinear',
            align_corners=False,
        )[0, 0]
        pasted[index, y0:y1, x0:x1] = resized
    return pasted


def resolve_overlap_masks(masks_low: np.ndarray, masks_high: np.ndarray) -> np.ndarray:
    """Shrink masks back only where they compete for the same pixel.

    ``masks_low``/``masks_high`` are the same ``(K, H, W)`` instance stack
    binarized at a lenient and a stricter probability threshold. A pixel kept
    at the lenient threshold by two or more instances (``overlap``) is kept
    for an instance only if that instance also clears the stricter threshold
    there; a pixel claimed by just one instance is left untouched regardless
    of its probability, so non-overlap regions never regress.
    """
    if masks_low.shape[0] == 0:
        return masks_low
    overlap = masks_low.sum(axis=0) >= 2
    return masks_low & (~overlap[None] | masks_high)


def paste_masks_to_numpy(
    masks: torch.Tensor,
    boxes_xyxy: torch.Tensor,
    image_size: tuple[int, int],
    mask_logit_threshold: float,
) -> np.ndarray:
    """Threshold + paste ROI mask logits into a ``(K, H, W)`` numpy bool
    array -- mathematically identical to
    ``(paste_masks_in_image(masks, boxes_xyxy, image_size) > mask_logit_threshold).cpu().numpy()``,
    just reordered so the GPU->CPU transfer only ever moves each instance's
    own (small) box-sized crop, never the full ``(K, H, W)`` canvas.

    ``paste_masks_in_image`` resizes each instance to its box size on GPU,
    writes it into a full-image-sized GPU canvas, and the caller then
    transfers that WHOLE canvas to CPU before thresholding. For a 28-tooth
    1468x2988 image that's a ~123MB transfer costing ~65-85ms (dominated by
    data volume, not compute -- see rfdetr/deploy/profile_onepass_postprocess.py),
    even though each instance's actual content only occupies its own small
    box. Here, each instance is resized AND thresholded on GPU (still small),
    every instance's thresholded crop is packed into one flat buffer so a
    single transfer/sync covers all of them (many tiny separate `.cpu()`
    calls would each still pay their own launch/sync overhead), and the full
    ``(K, H, W)`` canvas is built on CPU, after the transfer, via cheap
    zero-array + per-instance slice assignment (the same pattern
    `two_pass_predict` already uses to paste a crop's result back into the
    full image). The background fill value replicates
    ``paste_masks_in_image``'s zero-canvas default exactly (0.0 compared
    against the threshold), not just ``False``, so this stays a correct
    drop-in even if ``mask_logit_threshold`` is ever negative.
    """
    image_h, image_w = image_size
    num = masks.shape[0]
    background = bool(0.0 > mask_logit_threshold)
    pasted = np.full((num, image_h, image_w), background, dtype=bool)
    if num == 0:
        return pasted

    int_boxes = []
    small_masks = []
    for mask, box in zip(masks, boxes_xyxy):
        x0 = max(int(torch.floor(box[0]).item()), 0)
        y0 = max(int(torch.floor(box[1]).item()), 0)
        x1 = min(int(torch.ceil(box[2]).item()), image_w)
        y1 = min(int(torch.ceil(box[3]).item()), image_h)
        int_boxes.append((x0, y0, x1, y1))
        if x1 <= x0 or y1 <= y0:
            small_masks.append(None)
            continue
        resized = F.interpolate(
            mask[None, None],
            size=(y1 - y0, x1 - x0),
            mode='bilinear',
            align_corners=False,
        )[0, 0]
        small_masks.append(resized > mask_logit_threshold)

    valid = [(index, m) for index, m in enumerate(small_masks) if m is not None]
    if not valid:
        return pasted

    flat = torch.cat([m.reshape(-1) for _, m in valid])
    flat_np = flat.cpu().numpy()

    offset = 0
    for index, m in valid:
        n = m.numel()
        x0, y0, x1, y1 = int_boxes[index]
        pasted[index, y0:y1, x0:x1] = flat_np[offset:offset + n].reshape(y1 - y0, x1 - x0)
        offset += n
    return pasted


@njit(cache=True, parallel=True)
def _paste_masks_numba_kernel(
    masks: np.ndarray,
    boxes: np.ndarray,
    out: np.ndarray,
) -> None:
    """Bilinear paste (align_corners=False, matches F.interpolate) of each
    mask into its integer box region of `out`, one compiled pass over all
    instances in parallel instead of one F.interpolate call per box."""
    mask_h, mask_w = masks.shape[1], masks.shape[2]
    for k in prange(masks.shape[0]):
        x0, y0, x1, y1 = boxes[k, 0], boxes[k, 1], boxes[k, 2], boxes[k, 3]
        out_h, out_w = y1 - y0, x1 - x0
        if out_h <= 0 or out_w <= 0:
            continue
        scale_y = mask_h / out_h
        scale_x = mask_w / out_w
        for oy in range(out_h):
            src_y = (oy + 0.5) * scale_y - 0.5
            if src_y < 0.0:
                src_y = 0.0
            iy0 = int(src_y)
            if iy0 > mask_h - 1:
                iy0 = mask_h - 1
            iy1 = iy0 + 1 if iy0 + 1 <= mask_h - 1 else mask_h - 1
            wy1 = src_y - iy0
            wy0 = 1.0 - wy1
            for ox in range(out_w):
                src_x = (ox + 0.5) * scale_x - 0.5
                if src_x < 0.0:
                    src_x = 0.0
                ix0 = int(src_x)
                if ix0 > mask_w - 1:
                    ix0 = mask_w - 1
                ix1 = ix0 + 1 if ix0 + 1 <= mask_w - 1 else mask_w - 1
                wx1 = src_x - ix0
                wx0 = 1.0 - wx1
                out[k, y0 + oy, x0 + ox] = (
                    wy0 * (wx0 * masks[k, iy0, ix0] + wx1 * masks[k, iy0, ix1])
                    + wy1 * (wx0 * masks[k, iy1, ix0] + wx1 * masks[k, iy1, ix1])
                )


def paste_masks_in_image_by_numba(
    masks: torch.Tensor,
    boxes_xyxy: torch.Tensor,
    image_size: tuple[int, int],
) -> torch.Tensor:
    """Numba-accelerated drop-in replacement for `paste_masks_in_image`.

    `paste_masks_in_image` pays two costs per box: a Python-level
    F.interpolate call and 4 `.item()` GPU->CPU syncs for the box bounds.
    This version moves masks/boxes to host memory once (a single bulk
    transfer) and runs the bilinear paste as one compiled, parallel-over-
    instances loop (`_paste_masks_numba_kernel`). The result is returned on
    CPU: the only caller (`rfdetr/engine.py`'s `crop_and_resize` branch)
    immediately thresholds it and converts it to numpy, so re-uploading to
    GPU would be a pure round-trip with no benefit. Kept alongside the
    original (not a replacement) so the two can be A/B compared; see
    `rfdetr/deploy/profile_paste_masks.py`.
    """
    image_h, image_w = image_size
    num = masks.shape[0]
    if num == 0:
        return masks.new_zeros((0, image_h, image_w)).cpu()

    masks_np = np.ascontiguousarray(
        masks.detach().to(torch.float32).cpu().numpy()
    )
    boxes_np = boxes_xyxy.detach().to(torch.float32).cpu().numpy()
    x0 = np.clip(np.floor(boxes_np[:, 0]), 0, image_w)
    y0 = np.clip(np.floor(boxes_np[:, 1]), 0, image_h)
    x1 = np.clip(np.ceil(boxes_np[:, 2]), 0, image_w)
    y1 = np.clip(np.ceil(boxes_np[:, 3]), 0, image_h)
    int_boxes = np.ascontiguousarray(
        np.stack([x0, y0, x1, y1], axis=1).astype(np.int64)
    )

    out = np.zeros((num, image_h, image_w), dtype=np.float32)
    _paste_masks_numba_kernel(masks_np, int_boxes, out)
    return torch.from_numpy(out).to(dtype=masks.dtype)


class _CropConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = min(8, out_channels)
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CropAndResizeSegmentationHead(nn.Module):
    """Binary U-Net refining image ROIs with coarse mask probabilities."""

    def __init__(self, output_size: tuple[int, int] = (128, 64), in_channels: int = 4):
        super().__init__()
        self.output_size = tuple(output_size)
        if min(self.output_size) < 4:
            raise ValueError(
                "Crop segmentation height and width must both be at least 4."
            )
        self.enc1 = _CropConvBlock(in_channels, 32)
        self.enc2 = _CropConvBlock(32, 64)
        self.bottleneck = _CropConvBlock(64, 128)
        self.dec2 = _CropConvBlock(128 + 64, 64)
        self.dec1 = _CropConvBlock(64 + 32, 32)
        self.mask_logits = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        if crops.shape[0] == 0:
            return crops.new_empty((0, *self.output_size))
        enc1 = self.enc1(crops)
        enc2 = self.enc2(F.max_pool2d(enc1, 2))
        bottleneck = self.bottleneck(F.max_pool2d(enc2, 2))
        dec2 = F.interpolate(bottleneck, size=enc2.shape[-2:], mode='bilinear', align_corners=False)
        dec2 = self.dec2(torch.cat((dec2, enc2), dim=1))
        dec1 = F.interpolate(dec2, size=enc1.shape[-2:], mode='bilinear', align_corners=False)
        dec1 = self.dec1(torch.cat((dec1, enc1), dim=1))
        return self.mask_logits(dec1)[:, 0]


class DepthwiseConvBlock(nn.Module):
    r""" Simplified ConvNeXt block without the MLP subnet
    """
    def __init__(self, dim, layer_scale_init_value=0):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim) # depthwise conv
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, dim) # pointwise/1x1 convs, implemented with linear layers
        self.act = nn.GELU()
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)), 
                                    requires_grad=True) if layer_scale_init_value > 0 else None

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1) # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2) # (N, H, W, C) -> (N, C, H, W)

        return x + input


class MLPBlock(nn.Module):
    def __init__(self, dim, layer_scale_init_value=0):
        super().__init__()
        self.norm_in = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([
            nn.Linear(dim, dim*4),
            nn.GELU(),
            nn.Linear(dim*4, dim),
        ])
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)), 
                                    requires_grad=True) if layer_scale_init_value > 0 else None

    def forward(self, x):
        input = x
        x = self.norm_in(x)
        for layer in self.layers:
            x = layer(x)
        if self.gamma is not None:
            x = self.gamma * x
        return x + input


class SegmentationHead(nn.Module):
    def __init__(self, in_dim, num_blocks: int, bottleneck_ratio: int=1, downsample_ratio: int=4):
        super().__init__()

        self.downsample_ratio = downsample_ratio
        self.interaction_dim = in_dim // bottleneck_ratio if bottleneck_ratio is not None else in_dim
        self.blocks = nn.ModuleList([DepthwiseConvBlock(in_dim) for _ in range(num_blocks)])
        self.spatial_features_proj = nn.Identity() if bottleneck_ratio is None else nn.Conv2d(in_dim, self.interaction_dim, kernel_size=1)

        self.query_features_block = MLPBlock(in_dim)
        self.query_features_proj = nn.Identity() if bottleneck_ratio is None else nn.Linear(in_dim, self.interaction_dim)

        self.bias = nn.Parameter(torch.zeros(1), requires_grad=True)

        self._export = False

    def export(self):
        self._export = True
        self._forward_origin = self.forward
        self.forward = self.forward_export
        for name, m in self.named_modules():
            if hasattr(m, "export") and isinstance(m.export, Callable) and hasattr(m, "_export") and not m._export:
                m.export()
    
    def forward(self, spatial_features: torch.Tensor, query_features: list[torch.Tensor], image_size: tuple[int, int], skip_blocks: bool=False) -> list[torch.Tensor]:
        # spatial features: (B, C, H, W)
        # query features: [(B, N, C)] for each decoder layer
        # output: (B, N, H*r, W*r)
        target_size = (image_size[0] // self.downsample_ratio, image_size[1] // self.downsample_ratio)
        spatial_features = F.interpolate(spatial_features, size=target_size, mode='bilinear', align_corners=False)

        mask_logits = []
        if not skip_blocks:
            for block, qf in zip(self.blocks, query_features):
                spatial_features = block(spatial_features)
                spatial_features_proj = self.spatial_features_proj(spatial_features)
                qf = self.query_features_proj(self.query_features_block(qf))
                mask_logits.append(torch.einsum('bchw,bnc->bnhw', spatial_features_proj, qf) + self.bias)
        else:
            assert len(query_features) == 1, "skip_blocks is only supported for length 1 query features"
            qf = self.query_features_proj(self.query_features_block(query_features[0]))
            mask_logits.append(torch.einsum('bchw,bnc->bnhw', spatial_features, qf) + self.bias)

        return mask_logits
    
    def forward_export(self, spatial_features: torch.Tensor, query_features: list[torch.Tensor], image_size: tuple[int, int], skip_blocks: bool=False) -> list[torch.Tensor]:
        assert len(query_features) == 1, "at export time, segmentation head expects exactly one query feature"
        
        target_size = (image_size[0] // self.downsample_ratio, image_size[1] // self.downsample_ratio)
        spatial_features = F.interpolate(spatial_features, size=target_size, mode='bilinear', align_corners=False)

        if not skip_blocks:
            for block in self.blocks:
                spatial_features = block(spatial_features)
        
        spatial_features_proj = self.spatial_features_proj(spatial_features)

        qf = self.query_features_proj(self.query_features_block(query_features[0]))
        return [torch.einsum('bchw,bnc->bnhw', spatial_features_proj, qf) + self.bias]


def point_sample(input, point_coords, **kwargs):
    """
    A wrapper around :function:`torch.nn.functional.grid_sample` to support 3D point_coords tensors.
    Unlike :function:`torch.nn.functional.grid_sample` it assumes `point_coords` to lie inside
    [0, 1] x [0, 1] square.

    Args:
        input (Tensor): A tensor of shape (N, C, H, W) that contains features map on a H x W grid.
        point_coords (Tensor): A tensor of shape (N, P, 2) or (N, Hgrid, Wgrid, 2) that contains
        [0, 1] x [0, 1] normalized point coordinates.

    Returns:
        output (Tensor): A tensor of shape (N, C, P) or (N, C, Hgrid, Wgrid) that contains
            features for points in `point_coords`. The features are obtained via bilinear
            interplation from `input` the same way as :function:`torch.nn.functional.grid_sample`.
    """
    add_dim = False
    if point_coords.dim() == 3:
        add_dim = True
        point_coords = point_coords.unsqueeze(2)
    output = F.grid_sample(input, 2.0 * point_coords - 1.0, **kwargs)
    if add_dim:
        output = output.squeeze(3)
    return output


def get_uncertain_point_coords_with_randomness(
    coarse_logits, uncertainty_func, num_points, oversample_ratio=3, importance_sample_ratio=0.75
):
    """
    Sample points in [0, 1] x [0, 1] coordinate space based on their uncertainty. The unceratinties
        are calculated for each point using 'uncertainty_func' function that takes point's logit
        prediction as input.
    See PointRend paper for details.

    Args:
        coarse_logits (Tensor): A tensor of shape (N, C, Hmask, Wmask) or (N, 1, Hmask, Wmask) for
            class-specific or class-agnostic prediction.
        uncertainty_func: A function that takes a Tensor of shape (N, C, P) or (N, 1, P) that
            contains logit predictions for P points and returns their uncertainties as a Tensor of
            shape (N, 1, P).
        num_points (int): The number of points P to sample.
        oversample_ratio (int): Oversampling parameter.
        importance_sample_ratio (float): Ratio of points that are sampled via importnace sampling.

    Returns:
        point_coords (Tensor): A tensor of shape (N, P, 2) that contains the coordinates of P
            sampled points.
    """
    assert oversample_ratio >= 1
    assert importance_sample_ratio <= 1 and importance_sample_ratio >= 0
    num_boxes = coarse_logits.shape[0]
    num_sampled = int(num_points * oversample_ratio)
    point_coords = torch.rand(num_boxes, num_sampled, 2, device=coarse_logits.device)
    point_logits = point_sample(coarse_logits, point_coords, align_corners=False)
    # It is crucial to calculate uncertainty based on the sampled prediction value for the points.
    # Calculating uncertainties of the coarse predictions first and sampling them for points leads
    # to incorrect results.
    # To illustrate this: assume uncertainty_func(logits)=-abs(logits), a sampled point between
    # two coarse predictions with -1 and 1 logits has 0 logits, and therefore 0 uncertainty value.
    # However, if we calculate uncertainties for the coarse predictions first,
    # both will have -1 uncertainty, and the sampled point will get -1 uncertainty.
    point_uncertainties = uncertainty_func(point_logits)
    num_uncertain_points = int(importance_sample_ratio * num_points)
    num_random_points = num_points - num_uncertain_points
    idx = torch.topk(point_uncertainties[:, 0, :], k=num_uncertain_points, dim=1)[1]
    shift = num_sampled * torch.arange(num_boxes, dtype=torch.long, device=coarse_logits.device)
    idx += shift[:, None]
    point_coords = point_coords.view(-1, 2)[idx.view(-1), :].view(
        num_boxes, num_uncertain_points, 2
    )
    if num_random_points > 0:
        point_coords = torch.cat(
            [
                point_coords,
                torch.rand(num_boxes, num_random_points, 2, device=coarse_logits.device),
            ],
            dim=1,
        )
    return point_coords
