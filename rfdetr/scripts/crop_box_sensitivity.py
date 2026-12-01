"""refine(crop) head가 '영상 내용'이 아니라 'crop 박스 틀'을 따라 마스크를 그리는지 확인한다.

학습 때 refine head는 GT 박스 x1.15 crop만 보고(박스 jitter 없음), 추론 때는 예측 박스 x1.15 crop을 쓴다.
같은 모델/같은 영상에서 crop 박스 크기만 바꿔(GT 박스 x s) 마스크가 어떻게 변하는지 잰다.
  - area/gt   : 예측 마스크 면적 / GT 면적 (영상 내용을 따른다면 s와 무관하게 ~1)
  - recall    : GT를 덮은 비율
  - outside   : 예측 중 자기 GT 밖 비율
  - spill     : 예측 중 이웃 GT 고유영역 비율
  - ov p/g    : 예측 중첩 픽셀 / GT 중첩 픽셀 (영상 단위 합)
마지막 행 'pred box'는 실제 추론 조건(매칭된 query의 예측 박스).

Run:
  CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. /opt/conda/bin/python rfdetr/scripts/crop_box_sensitivity.py --ckpt <ckpt>
"""
import argparse
import json
import os
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools.coco import COCO

from rfdetr.models.segmentation_head import crop_instance_masks, crop_tensor_by_boxes, expand_normalized_boxes
from rfdetr.scripts.analyze_gt_overlap_by_source import DATA, source_of
from rfdetr.util import box_ops

SCALES = [0.9, 1.0, 1.1, 1.2, 1.3]


@torch.no_grad()
def refine(lw, image, boxes, coarse_sel):
    """image [3,H,W], boxes [N,4] normalized cxcywh, coarse_sel [N,h,w] logits -> hard masks [N,H,W] bool."""
    crop_boxes = expand_normalized_boxes(boxes.clamp(0, 1), lw.segmentation_crop_box_scale)
    image_crops = crop_tensor_by_boxes(image[None], crop_boxes[None], lw.segmentation_crop_size)[0]
    hint = crop_instance_masks(coarse_sel.sigmoid(), crop_boxes, lw.segmentation_crop_size)[:, None]
    hint = lw._prepare_coarse_hint(hint)
    logits = torch.cat([lw.segmentation_refinement_head(c)
                        for c in torch.cat((image_crops, hint), dim=1).split(32, dim=0)], dim=0)
    if logits.ndim == 4:
        logits = logits[:, 0]
    H, W = image.shape[-2:]
    out = torch.zeros((len(boxes), H, W), dtype=torch.bool, device=image.device)
    xyxy = box_ops.box_cxcywh_to_xyxy(crop_boxes) * crop_boxes.new_tensor([W, H, W, H])
    for i, (lg, b) in enumerate(zip(logits, xyxy)):
        x0, y0 = max(int(torch.floor(b[0])), 0), max(int(torch.floor(b[1])), 0)
        x1, y1 = min(int(torch.ceil(b[2])), W), min(int(torch.ceil(b[3])), H)
        if x1 <= x0 or y1 <= y0:
            continue
        out[i, y0:y1, x0:x1] = F.interpolate(lg[None, None].float(), size=(y1 - y0, x1 - x0), mode='bilinear',
                                             align_corners=False)[0, 0] > 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--name', default=None)
    ap.add_argument('--kind', default='pano', choices=['pano', 'peri', 'all'])
    ap.add_argument('--max_images', type=int, default=0)
    args = ap.parse_args()
    name = args.name or os.path.basename(os.path.dirname(args.ckpt))

    from rfdetr.deploy import predict as P
    wrapper = P.init_and_get_model(export=False, use_ema=True, pretrain_weights=args.ckpt)
    lw = (wrapper.model if hasattr(wrapper, "segmentation_refinement_head") is False and hasattr(wrapper, "model") else wrapper).eval()
    device = next(lw.parameters()).device
    gt_area = {r['file']: r for r in json.load(open('outputs/tooth_area_ratio/gt_per_image.json'))
               if r['split'] == 'valid'}
    splits = json.load(open(os.path.join(DATA, 'splits.json')))
    coco = COCO(os.path.join(DATA, 'valid', 'annotations.json'))

    keys = [f'gt x{s:.1f}' for s in SCALES] + ['pred box']
    agg = {k: defaultdict(lambda: defaultdict(float)) for k in keys}
    box_ratio = defaultdict(list)
    n_img = 0
    for im in coco.dataset['images']:
        anns = coco.imgToAnns[im['id']]
        fname = im['file_name'].replace('\\', '/')
        if not anns:
            continue
        kind = 'peri' if gt_area[fname]['median'] >= 0.02 else 'pano'
        if args.kind != 'all' and kind != args.kind:
            continue
        src = source_of(splits['files']['valid'][int(os.path.basename(fname).split('_')[0])])
        img = np.array(Image.open(os.path.join(DATA, 'valid', fname)).convert('L'))
        rsz, (cx0, cy0, cx1, cy1) = P.resize_image(img, stride=64)
        x = torch.from_numpy(np.repeat(rsz[None], 3, axis=0) / 255.).float().to(device)
        with torch.no_grad():
            out = lw(x[None])
        H, W = rsz.shape[:2]
        gt = np.zeros((len(anns), H, W), dtype=bool)
        for i, a in enumerate(anns):
            m = cv2.resize(coco.annToMask(a), (cx1 - cx0, cy1 - cy0), interpolation=cv2.INTER_NEAREST)
            gt[i, cy0:cy1, cx0:cx1] = m > 0
        keep = gt.reshape(len(gt), -1).sum(1) >= 16
        gt = torch.from_numpy(gt[keep]).to(device)
        if len(gt) < 2:
            continue
        boxes = []
        for m in gt:
            ys, xs = torch.nonzero(m, as_tuple=True)
            x0, x1, y0, y1 = xs.min().item(), xs.max().item() + 1, ys.min().item(), ys.max().item() + 1
            boxes.append([(x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H])
        boxes = torch.tensor(boxes, device=device)
        pred_boxes = out['pred_boxes'][0]
        scores = out['pred_logits'][0].sigmoid().max(-1).values
        iou, _ = box_ops.box_iou(box_ops.box_cxcywh_to_xyxy(pred_boxes), box_ops.box_cxcywh_to_xyxy(boxes))
        sel = (iou + 0.25 * scores[:, None]).argmax(dim=0)
        ok = iou[sel, torch.arange(len(boxes), device=device)] >= 0.5
        coarse_sel = out['pred_masks_coarse'][0][sel]
        matched_pred = pred_boxes[sel]
        box_ratio[src] += ((matched_pred[ok, 2] / boxes[ok, 2]).tolist(), (matched_pred[ok, 3] / boxes[ok, 3]).tolist()),
        cnt = gt.sum(0)
        gt_ov = cnt >= 2
        conds = [(f'gt x{s:.1f}', boxes * boxes.new_tensor([1, 1, s, s])) for s in SCALES] + [('pred box', matched_pred)]
        for key, b in conds:
            pm = refine(lw, x, b, coarse_sel)
            a = agg[key][src]
            for i in torch.nonzero(ok).flatten().tolist():
                g, p = gt[i], pm[i]
                a['n'] += 1
                a['gt'] += g.sum().item()
                a['pred'] += p.sum().item()
                a['hit'] += (p & g).sum().item()
                a['out'] += (p & ~g).sum().item()
                a['spill'] += (p & ~g & (cnt >= 1)).sum().item()
            a['pred_ov'] += (pm[ok].sum(0) >= 2).sum().item()
            a['gt_ov'] += (gt[ok].sum(0) >= 2).sum().item()
        n_img += 1
        if args.max_images and n_img >= args.max_images:
            break

    res = {}
    print(f'== {name} ({args.kind}, {n_img} images, one-pass)')
    for src in sorted(agg[keys[0]]):
        w = np.concatenate([np.array(r[0]) for r in box_ratio[src]])
        h = np.concatenate([np.array(r[1]) for r in box_ratio[src]])
        print(f'\n[{src}] 예측 박스 / GT 박스: 폭 median {np.median(w):.3f} (p90 {np.percentile(w, 90):.3f}), '
              f'높이 median {np.median(h):.3f} (p90 {np.percentile(h, 90):.3f})')
        print(f"{'crop 박스':10s} {'teeth':>6s} {'area/gt':>8s} {'recall':>7s} {'outside':>8s} {'spill':>7s} {'ov p/g':>7s}")
        for key in keys:
            a = agg[key][src]
            r = dict(teeth=int(a['n']), area_ratio=a['pred'] / a['gt'], recall=a['hit'] / a['gt'],
                     outside=a['out'] / max(1, a['pred']), spill=a['spill'] / max(1, a['pred']),
                     ov_pg=a['pred_ov'] / max(1, a['gt_ov']))
            res[f'{src}|{key}'] = r
            print(f"{key:10s} {r['teeth']:6d} {r['area_ratio']:8.3f} {r['recall'] * 100:6.1f}% {r['outside'] * 100:7.1f}% "
                  f"{r['spill'] * 100:6.2f}% {r['ov_pg']:7.2f}")
        res[f'{src}|box_ratio'] = dict(w_median=float(np.median(w)), w_p90=float(np.percentile(w, 90)),
                                       h_median=float(np.median(h)), h_p90=float(np.percentile(h, 90)))
    os.makedirs('outputs/gt_audit', exist_ok=True)
    json.dump(res, open(f'outputs/gt_audit/crop_box_sensitivity_{name}_{args.kind}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
