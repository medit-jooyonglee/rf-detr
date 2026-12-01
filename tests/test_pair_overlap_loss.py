import torch

from rfdetr.models.lwdetr import SetCriterion
from rfdetr.models.segmentation_head import (
    crop_instance_masks,
    expand_normalized_boxes,
    resample_crops_between_boxes,
)

CROP = (128, 64)
H, W = 320, 640


def _boxes_from_masks(masks, box_scale=1.6):
    """[N, H, W] bool -> expanded normalized cxcywh crop boxes.

    box_scale > 1 mimics a jittered / predicted box that is looser than the GT box: a crop framed exactly by
    the GT box (x1.15) can only show a bleed of 7.5% of the tooth width, so the tests use wider crops."""
    boxes = []
    for mask in masks:
        ys, xs = torch.nonzero(mask, as_tuple=True)
        x0, x1, y0, y1 = xs.min().item(), xs.max().item() + 1, ys.min().item(), ys.max().item() + 1
        boxes.append([(x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H])
    boxes = torch.tensor(boxes)
    boxes[:, 2:] *= box_scale
    return expand_normalized_boxes(boxes, 1.15)


def _rect(x0, x1, y0=60, y1=260):
    mask = torch.zeros(H, W, dtype=torch.bool)
    mask[y0:y1, x0:x1] = True
    return mask


def _logits(pred_masks, boxes, scale=12.0):
    """Hard predicted masks -> crop logits (~0/1 probabilities)."""
    crops = crop_instance_masks(pred_masks.float(), boxes, CROP)
    return ((crops - 0.5) * 2 * scale).requires_grad_(True)


def _loss(gt_masks, pred_masks):
    boxes = _boxes_from_masks(gt_masks)
    logits = _logits(pred_masks, boxes)
    targets = crop_instance_masks(gt_masks.float(), boxes, CROP)
    return SetCriterion._pair_excess_overlap_loss([(logits, targets, boxes)]), logits, boxes


def test_resample_matches_direct_crop():
    # a blob that lies inside both boxes: resampling src crop -> dst frame == cropping the image with dst box
    image = torch.zeros(H, W)
    image[100:180, 300:340] = 1.0
    src = torch.tensor([[0.5, 0.45, 0.20, 0.50]])
    dst = torch.tensor([[0.52, 0.44, 0.14, 0.40]])
    src_crop = crop_instance_masks(image[None], src, CROP)
    direct = crop_instance_masks(image[None], dst, CROP)
    resampled = resample_crops_between_boxes(src_crop, src, dst)
    assert (resampled - direct).abs().mean() < 0.01
    assert abs(resampled.sum() - direct.sum()) / direct.sum() < 0.02


def test_resample_is_zero_outside_source_box():
    src = torch.tensor([[0.3, 0.5, 0.1, 0.4]])
    dst = torch.tensor([[0.7, 0.5, 0.1, 0.4]])  # disjoint
    assert resample_crops_between_boxes(torch.ones(1, *CROP), src, dst).abs().max() == 0


def test_zero_when_prediction_equals_non_overlapping_gt():
    gt = torch.stack([_rect(200, 260), _rect(260, 320)])  # touching, not overlapping
    loss, _, _ = _loss(gt, gt)
    assert loss.item() < 0.01


def test_penalises_bleed_into_neighbour_by_expected_ratio():
    gt = torch.stack([_rect(200, 260), _rect(260, 320)])
    pred = torch.stack([_rect(200, 275), _rect(260, 320)])  # tooth 0 bleeds 15 px into tooth 1 (width 60)
    loss, _, _ = _loss(gt, pred)
    # excess = 15 px strip of a 60 px wide tooth -> 0.25 of the smaller tooth, seen from both frames
    assert abs(loss.item() - 0.25) < 0.03


def test_genuine_gt_overlap_is_not_penalised():
    gt = torch.stack([_rect(200, 275), _rect(260, 320)])  # GT itself overlaps by 15 px
    loss, _, _ = _loss(gt, gt)
    assert loss.item() < 0.01
    # ...but predicting more overlap than the GT has is penalised
    pred = torch.stack([_rect(200, 290), _rect(260, 320)])
    more, _, _ = _loss(gt, pred)
    assert more.item() > 0.15


def test_gradient_only_on_jointly_predicted_pixels():
    gt = torch.stack([_rect(200, 260), _rect(260, 320)])
    pred = torch.stack([_rect(200, 275), _rect(260, 320)])
    boxes = _boxes_from_masks(gt)
    # soft logits so the sigmoid is not saturated and gradients are visible
    logits = _logits(pred, boxes, scale=2.0)
    targets = crop_instance_masks(gt.float(), boxes, CROP)
    loss = SetCriterion._pair_excess_overlap_loss([(logits, targets, boxes)])
    loss.backward()
    grad = logits.grad
    other = resample_crops_between_boxes(
        logits.detach().sigmoid()[[1, 0]], boxes[[1, 0]], boxes
    )
    alone = other < 0.2  # pixels the neighbour does not claim
    joint = other > 0.8
    assert grad[joint].abs().mean() > 20 * grad[alone].abs().mean()
    assert (grad[joint] >= 0).all()  # gradient descent lowers the logits on shared pixels only


def test_distant_teeth_and_single_tooth_give_zero():
    gt = torch.stack([_rect(100, 160), _rect(400, 460)])
    loss, logits, _ = _loss(gt, gt)
    assert loss.item() == 0
    loss.backward()  # still differentiable (zero graph)
    single = gt[:1]
    assert _loss(single, single)[0].item() == 0


def test_scale_invariance_across_box_sizes():
    # same relative bleed on a big tooth pair and a small tooth pair gives the same ratio
    big_gt = torch.stack([_rect(200, 260), _rect(260, 320)])
    big_pred = torch.stack([_rect(200, 275), _rect(260, 320)])
    small_gt = torch.stack([_rect(200, 230, 100, 200), _rect(230, 260, 100, 200)])
    small_pred = torch.stack([_rect(200, 238, 100, 200), _rect(230, 260, 100, 200)])  # 8/30 ~ 0.27
    big, _, _ = _loss(big_gt, big_pred)
    small, _, _ = _loss(small_gt, small_pred)
    assert abs(big.item() - 0.25) < 0.03 and abs(small.item() - 8 / 30) < 0.04
