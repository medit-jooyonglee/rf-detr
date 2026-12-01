import torch
import torch.nn as nn

from rfdetr.models.lwdetr import LWDETR, SetCriterion
from rfdetr.models.segmentation_head import crop_instance_masks, expand_normalized_boxes


def test_jitter_off_returns_boxes_unchanged():
    boxes = torch.tensor([[0.5, 0.5, 0.2, 0.4]])
    assert LWDETR._jitter_crop_boxes(boxes) is boxes


def test_jitter_stays_inside_configured_ranges():
    torch.manual_seed(0)
    boxes = torch.tensor([[0.5, 0.5, 0.2, 0.4]]).repeat(4000, 1)
    jittered = LWDETR._jitter_crop_boxes(boxes, (0.9, 1.3), 0.05)
    scale = jittered[:, 2:] / boxes[:, 2:]
    assert scale.min() >= 0.9 and scale.max() <= 1.3
    assert scale.min() < 0.92 and scale.max() > 1.28  # the whole range is used, per axis independently
    assert (scale[:, 0] - scale[:, 1]).abs().mean() > 0.05
    shift = (jittered[:, :2] - boxes[:, :2]).abs() / boxes[:, 2:]
    assert shift.max() <= 0.05 + 1e-6 and shift.max() > 0.045


def test_crop_loss_uses_the_crop_boxes_the_model_used():
    criterion = SetCriterion.__new__(SetCriterion)
    nn.Module.__init__(criterion)
    criterion.segmentation_crop_size = (128, 64)
    criterion.segmentation_crop_box_scale = 1.15
    mask = torch.zeros(1, 64, 64)
    mask[:, 20:44, 24:40] = 1.0
    gt_box = torch.tensor([[0.5, 0.5, 0.25, 0.375]])
    target = {'boxes': gt_box, 'masks': mask, 'size': torch.tensor([64, 64])}
    # the model cropped a looser, shifted (jittered) frame
    crop_boxes = expand_normalized_boxes(torch.tensor([[0.53, 0.48, 0.34, 0.45]]), 1.15)
    perfect = (crop_instance_masks(mask, crop_boxes, (128, 64)) - 0.5) * 30

    def ce(outputs):
        return criterion._loss_crop_masks(dict(outputs, pred_logits=torch.zeros(1, 1, 2)), [target])[
            'loss_mask_refine_ce'].item()

    # a prediction that is perfect in the jittered frame is only recognised as such if the loss crops the
    # target with the same boxes; with the GT-box frame it looks badly misaligned
    matched = ce({'pred_mask_crops': [perfect], 'pred_mask_crop_boxes': [crop_boxes]})
    mismatched = ce({'pred_mask_crops': [perfect]})
    assert matched < 0.2  # only the soft-boundary entropy floor remains
    assert mismatched > 5 * matched
