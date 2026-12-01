"""예측 치아 중첩(overlap) 과검출을 GT 대비 정량화한다 (배포 경로 predict_wrapper 그대로 사용: NMS, FDI refine,
two-pass, threshold 포함).

이미지마다 예측 인스턴스를 GT와 FDI로 매칭한 뒤:
  - overlap px: 2개 이상 치아가 덮는 픽셀. pred/GT 비율, precision/recall
  - false overlap 분해: GT overlap이 아닌 pred overlap 픽셀이
      (a) GT상 한 치아에만 속함  -> 이웃 치아의 고유 영역으로 번진 것 (bleed)
      (b) GT상 어떤 치아에도 안 속함 -> 치아 밖(잇몸/배경)으로 부푼 것 (outside)
  - 인접 쌍(같은 FDI 쌍) 교집합: pred / GT
  - 치아별 spill: pred 마스크 중 '다른 GT 치아의 고유 영역'에 해당하는 비율
소스(cbct_ios_dcm / seoul_univ / public)별, pano/peri별로 집계한다.

Run:
  CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. /opt/conda/bin/python rfdetr/scripts/analyze_pred_overlap.py \
      --ckpt outputs/pretrained/segmentation/xray_teeth_seg/peri_data_fusion_1106_ce/checkpoint_best_ema.pth \
      --name peri_data_fusion_1106_ce
"""
import argparse
import json
import os
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image
from pycocotools.coco import COCO

from rfdetr.scripts.analyze_gt_overlap_by_source import DATA, source_of, adjacent

OUT_DIR = 'outputs/overlap_analysis'


def analyze_image(gt, gt_fdi, pred, pred_fdi):
    out = {}
    gcount = gt.sum(0)
    gov = gcount >= 2
    gtooth = gcount >= 1
    if len(pred):
        pcount = pred.sum(0)
    else:
        pcount = np.zeros(gt.shape[1:], dtype=np.int64)
    pov = pcount >= 2
    false_ov = pov & ~gov
    out['gt_ov'] = int(gov.sum())
    out['pred_ov'] = int(pov.sum())
    out['tp_ov'] = int((pov & gov).sum())
    out['false_ov_bleed'] = int((false_ov & (gcount == 1)).sum())
    out['false_ov_outside'] = int((false_ov & ~gtooth).sum())
    out['gt_tooth_px'] = int(gtooth.sum())
    # false overlap 이 GT 접촉부(이웃 치아 경계) 근처 몇 px 안에 있는지 -- 근처면 '경계 해상도/블러'형,
    # 멀면 '의미적으로 이웃 치아를 먹는' 형.
    h, w = gt.shape[1:]
    diag = (h * h + w * w) ** 0.5
    for tag, frac in (('near_s', 0.0015), ('near_l', 0.004)):
        r = max(1, round(frac * diag))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        near = np.zeros((h, w), np.uint8)
        for g in gt:
            near += cv2.dilate(g.astype(np.uint8), kernel)
        contact = near >= 2
        out[f'false_ov_{tag}'] = int((false_ov & contact).sum())

    # FDI 매칭 (같은 FDI가 여러 개면 첫 번째 -- FDI refine 이후라 거의 유일)
    gidx = {f: i for i, f in enumerate(gt_fdi)}
    pidx = {}
    for i, f in enumerate(pred_fdi):
        pidx.setdefault(f, i)
    # spill: pred 치아 마스크 중 '다른 GT 치아만의' 영역 비율 (자기 GT 와 무관한 이웃 고유 영역 침범)
    spill_px = pred_px = 0
    for f, pi in pidx.items():
        if f not in gidx:
            continue
        gi = gidx[f]
        others = gcount - gt[gi].astype(gcount.dtype)
        neighbor_only = (others >= 1) & ~gt[gi]
        spill_px += int((pred[pi] & neighbor_only).sum())
        pred_px += int(pred[pi].sum())
        inter = int((pred[pi] & gt[gi]).sum())
        out['dice_sum'] = out.get('dice_sum', 0.0) + 2 * inter / max(1, int(pred[pi].sum()) + int(gt[gi].sum()))
        out['matched'] = out.get('matched', 0) + 1
    out['spill_px'] = spill_px
    out['matched_pred_px'] = pred_px
    # 인접 쌍 교집합
    pair_gt = pair_pred = 0
    fdis = sorted(set(gidx) & set(pidx))
    for a_i, a in enumerate(fdis):
        for b in fdis[:a_i]:
            if not adjacent(a, b):
                continue
            pair_gt += int((gt[gidx[a]] & gt[gidx[b]]).sum())
            pair_pred += int((pred[pidx[a]] & pred[pidx[b]]).sum())
    out['pair_gt_inter'] = pair_gt
    out['pair_pred_inter'] = pair_pred
    return out


def summarize(rows):
    s = defaultdict(int)
    for r in rows:
        for k, v in r.items():
            if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                s[k] += v
    s = dict(s)
    s['images'] = len(rows)
    s['pred_over_gt_overlap'] = s['pred_ov'] / max(1, s['gt_ov'])
    s['overlap_precision'] = s['tp_ov'] / max(1, s['pred_ov'])
    s['overlap_recall'] = s['tp_ov'] / max(1, s['gt_ov'])
    false_ov = s['pred_ov'] - s['tp_ov']
    s['false_ov_bleed_share'] = s['false_ov_bleed'] / max(1, false_ov)
    s['false_ov_outside_share'] = s['false_ov_outside'] / max(1, false_ov)
    s['spill_ratio'] = s['spill_px'] / max(1, s['matched_pred_px'])
    s['pair_pred_over_gt'] = s['pair_pred_inter'] / max(1, s['pair_gt_inter'])
    fov = max(1, s['pred_ov'] - s['tp_ov'])
    s['false_ov_near_s_share'] = s.get('false_ov_near_s', 0) / fov
    s['false_ov_near_l_share'] = s.get('false_ov_near_l', 0) / fov
    s['matched_dice'] = s.get('dice_sum', 0) / max(1, s.get('matched', 0))
    s['gt_ov_ratio'] = s['gt_ov'] / max(1, s['gt_tooth_px'])
    s['pred_ov_ratio'] = s['pred_ov'] / max(1, s['gt_tooth_px'])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--split', default='valid')
    ap.add_argument('--two_pass', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--mask_thr', type=float, default=None,
                    help='mask probability threshold override (배포 기본 0.5)')
    args = ap.parse_args()

    from rfdetr.deploy import predict as P
    if args.mask_thr is not None:
        # two_pass_predict/_predict_single_pass 는 기본값이 정의 시점에 바인딩되므로 global 만 바꾸면 안 먹는다.
        P.MASK_PROBABILITY_THRESHOLD = args.mask_thr
        _orig_two_pass = P.two_pass_predict

        def _two_pass_thr(*a, **k):
            k['mask_probability_threshold'] = args.mask_thr
            return _orig_two_pass(*a, **k)
        P.two_pass_predict = _two_pass_thr
    model = P.init_and_get_model(export=False, use_ema=True, pretrain_weights=args.ckpt)

    splits = json.load(open(os.path.join(DATA, 'splits.json')))
    coco = COCO(os.path.join(DATA, args.split, 'annotations.json'))
    # GT category_id 는 모델 label index(1..32)와 같다. 예측 instance_results['fdi']는 label_to_fdi 로
    # 변환된 FDI(11..48)이므로 GT도 같은 함수로 FDI로 바꿔 매칭한다.
    from rfdetr.datasets.xraypanoramic import label_to_fdi
    cat_name = {c['id']: int(label_to_fdi(np.array([c['id']]))[0]) for c in coco.dataset['categories']}
    groups = defaultdict(list)
    per_image = []
    images = coco.dataset['images']
    for n, im in enumerate(images):
        anns = coco.imgToAnns[im['id']]
        if not anns:
            continue
        fname = im['file_name'].replace('\\', '/')
        index = int(os.path.basename(fname).split('_')[0])
        src = source_of(splits['files'][args.split][index])
        kind = 'peri' if im['width'] <= 1000 and im['height'] <= 1000 else 'pano'
        img = np.array(Image.open(os.path.join(DATA, args.split, fname)).convert('L'))
        _, _, inst = P.predict_wrapper(img, model, render=False, return_instance_results=True,
                                       two_pass=args.two_pass)
        gt = np.stack([coco.annToMask(a).astype(bool) for a in anns])
        gt_fdi = [cat_name[a['category_id']] for a in anns]
        pred = np.asarray(inst['masks'], dtype=bool) if inst is not None and len(inst['masks']) else np.zeros((0,) + gt.shape[1:], bool)
        pred_fdi = [int(f) for f in (inst['fdi'] if inst is not None else [])]
        row = analyze_image(gt, gt_fdi, pred, pred_fdi)
        row_full = dict(row, file=fname, source=src, kind=kind)
        per_image.append(row_full)
        groups[f'{src}|{kind}'].append(row)
        groups['ALL'].append(row)
        if n % 20 == 0:
            print(n, '/', len(images), flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    summary = {k: summarize(v) for k, v in sorted(groups.items())}
    tag = f"{args.name}_{args.split}{'' if args.two_pass else '_onepass'}"
    if args.mask_thr is not None:
        tag += f'_thr{args.mask_thr:g}'
    json.dump(dict(ckpt=args.ckpt, summary=summary, per_image=per_image),
              open(os.path.join(OUT_DIR, f'pred_overlap_{tag}.json'), 'w'), indent=2)
    print(f"\n== {tag}")
    print(f"{'group':26s} {'img':>4s} {'GTov%':>6s} {'PRov%':>6s} {'pred/gt':>7s} {'prec':>6s} {'rec':>6s} "
          f"{'bleed':>6s} {'outsd':>6s} {'nearS':>6s} {'nearL':>6s} {'spill%':>6s} {'pair p/g':>8s} {'dice':>6s}")
    for k, s in summary.items():
        print(f"{k:26s} {s['images']:4d} {s['gt_ov_ratio']*100:5.2f}% {s['pred_ov_ratio']*100:5.2f}% "
              f"{s['pred_over_gt_overlap']:7.2f} {s['overlap_precision']*100:5.1f}% {s['overlap_recall']*100:5.1f}% "
              f"{s['false_ov_bleed_share']*100:5.1f}% {s['false_ov_outside_share']*100:5.1f}% "
              f"{s['false_ov_near_s_share']*100:5.1f}% {s['false_ov_near_l_share']*100:5.1f}% "
              f"{s['spill_ratio']*100:5.2f}% {s['pair_pred_over_gt']:8.2f} {s['matched_dice']:6.4f}")


if __name__ == '__main__':
    main()
