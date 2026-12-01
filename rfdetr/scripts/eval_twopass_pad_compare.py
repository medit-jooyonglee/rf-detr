"""two-pass 배포 경로(predict_wrapper)로 baseline vs ft(상하 패딩 유/무)를 같은 valid 이미지에서 비교한다.

configs (--models name=ckpt, --configs name:model:pad 로 변경 가능):
  base / ft_best / ft_best_pad / ft_last / ft_last_pad
  pad = pad_square(W=H, pano는 상/하 패딩) -- two-pass 1차/2차 모두 적용
--zoom: 설정 간 이미지 overlap F1 차이가 --zoom_f1_gap 이상인 이미지에서, 설정마다 overlap 예측이 갈리는
  영역을 원본 해상도로 잘라 확대 저장 (zoom/, zoom_index.json -- gap 큰 순).
지표 (이미지 단위 집계 -> 소스|kind 그룹):
  - 치아 검출: class-agnostic mask IoU>=0.5 greedy 매칭 -> det precision / recall
  - FDI 인식: 매칭된 치아 중 FDI 일치율, FDI까지 맞아야 TP인 strict P/R/F1
  - segmentation: 매칭 쌍 mean IoU / dice
  - overlap 과검출: analyze_pred_overlap.analyze_image (pred/gt, prec, rec, spill, pair)
pano 이미지는 GT | base | ft | ft_pad concat 이미지로 저장.

Run:
  CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. /opt/conda/bin/python rfdetr/scripts/eval_twopass_pad_compare.py
"""
import argparse
import json
import os
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pycocotools.coco import COCO

from rfdetr.scripts.analyze_gt_overlap_by_source import DATA, source_of
from rfdetr.scripts.analyze_pred_overlap import analyze_image, summarize

FONT_PATH = '/opt/conda/lib/python3.11/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf'
BASE_CKPT = 'outputs/peri_data_fusion_1106_ce/checkpoint_best_ema.pth'
FT_CKPT = 'outputs/peri_data_fusion_1127_edge_ft/checkpoint_best_ema.pth'
PANEL_W, PANEL_H, LABEL_H = 720, 350, 46


def _boundary_band(mask: np.ndarray, d: int) -> np.ndarray:
    """mask 내부에서 경계(contour)로부터 d px 이내의 띠만 남긴다 (Boundary IoU/Dice, Cheng et al. 2021 방식).
    전체 마스크가 아니라 윤곽선 주변만 보므로 refine head의 '경계에서만' 수축/확장되는 편향을 분리해서 잡아낸다."""
    if d <= 0 or not mask.any():
        return mask
    m = mask.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
    eroded = cv2.erode(m, kernel, iterations=1).astype(bool)
    return mask & ~eroded


def _instance_boundary_d(area: float, ratio: float = 0.1, d_min: int = 2, d_max: int = 15) -> int:
    """개별 치아 크기(면적)에 비례해 경계 띠 폭을 정한다 -- 이미지/치아 해상도가 pano/peri/소스별로
    크게 달라 고정 픽셀 폭을 쓰면 치아가 작을수록 띠가 상대적으로 두꺼워지는 편향이 생기기 때문."""
    d = int(round(ratio * np.sqrt(max(area, 1))))
    return min(max(d, d_min), d_max)


def tooth_metrics(gt, gt_fdi, pred, pred_fdi, iou_thr=0.5):
    """마스크 IoU 기반 매칭. segmentation(mean_iou/dice)은 이 매칭에 의존해야 하지만,
    refine head가 마스크를 수축/확장시키면 매칭 자체가 바뀌어 det/FDI가 '분류 오류'가 아닌
    '마스크 크기 변화'로 흔들릴 수 있다 (2026-11-30 seoul pano 실측, docs/eval_20261130.md).
    분류/검출 자체의 변화를 보려면 tooth_metrics_box (박스 IoU 매칭)를 같이 본다.
    dice_b_sum/dice_b_n: 매칭된 쌍마다 윤곽선 주변 띠(_boundary_band)만으로 계산한 dice -- 전체
    마스크 dice(dice_sum)는 치아 몸통이 넓어 경계 오차가 희석되므로, 경계부 정확도만 따로 본다."""
    out = dict(n_gt=len(gt), n_pred=len(pred), det_tp=0, fdi_tp=0, iou_sum=0.0, dice_sum=0.0,
               dice_b_sum=0.0, dice_b_n=0)
    if not len(gt) or not len(pred):
        return out
    g = gt.reshape(len(gt), -1).astype(np.float32)
    p = pred.reshape(len(pred), -1).astype(np.float32)
    inter = p @ g.T
    union = p.sum(1)[:, None] + g.sum(1)[None] - inter
    iou = inter / np.maximum(union, 1)
    used_p, used_g = set(), set()
    for flat in np.argsort(-iou, axis=None):
        pi, gi = divmod(int(flat), iou.shape[1])
        if iou[pi, gi] < iou_thr:
            break
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        out['det_tp'] += 1
        out['fdi_tp'] += int(pred_fdi[pi] == gt_fdi[gi])
        out['iou_sum'] += float(iou[pi, gi])
        area_g, area_p = float(g[gi].sum()), float(p[pi].sum())
        out['dice_sum'] += float(2 * inter[pi, gi] / max(1, area_p + area_g))
        d_i = _instance_boundary_d((area_g + area_p) / 2.0)
        gb, pb = _boundary_band(gt[gi], d_i), _boundary_band(pred[pi], d_i)
        denom_b = gb.sum() + pb.sum()
        if denom_b > 0:
            out['dice_b_sum'] += float(2 * (gb & pb).sum() / denom_b)
            out['dice_b_n'] += 1
    return out


def _xyxy_iou(a, b):
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def tooth_metrics_box(gt_boxes, gt_fdi, pred_boxes, pred_fdi, iou_thr=0.5):
    """박스 IoU 기반 매칭(mask 모양과 무관) -- 검출/FDI 분류 자체만 분리해서 본다."""
    out = dict(n_gt=len(gt_boxes), n_pred=len(pred_boxes), det_tp_box=0, fdi_tp_box=0)
    if not len(gt_boxes) or not len(pred_boxes):
        return out
    iou = _xyxy_iou(np.asarray(pred_boxes, dtype=np.float32), np.asarray(gt_boxes, dtype=np.float32))
    used_p, used_g = set(), set()
    for flat in np.argsort(-iou, axis=None):
        pi, gi = divmod(int(flat), iou.shape[1])
        if iou[pi, gi] < iou_thr:
            break
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi); used_g.add(gi)
        out['det_tp_box'] += 1
        out['fdi_tp_box'] += int(pred_fdi[pi] == gt_fdi[gi])
    return out


def _coco_bbox_to_xyxy(bbox):
    x, y, w, h = bbox
    return [x, y, x + w, y + h]


def summarize_all(rows):
    s = summarize(rows)
    t = defaultdict(float)
    for r in rows:
        for k in ('n_gt', 'n_pred', 'det_tp', 'fdi_tp', 'iou_sum', 'dice_sum', 'dice_b_sum', 'dice_b_n', 'two_pass'):
            t[k] += r[k]
    s['det_recall'] = t['det_tp'] / max(1, t['n_gt'])
    s['det_precision'] = t['det_tp'] / max(1, t['n_pred'])
    s['fdi_acc_matched'] = t['fdi_tp'] / max(1, t['det_tp'])
    s['fdi_recall'] = t['fdi_tp'] / max(1, t['n_gt'])
    s['fdi_precision'] = t['fdi_tp'] / max(1, t['n_pred'])
    s['fdi_f1'] = 2 * s['fdi_recall'] * s['fdi_precision'] / max(1e-9, s['fdi_recall'] + s['fdi_precision'])
    s['mean_iou'] = t['iou_sum'] / max(1, t['det_tp'])
    s['mean_dice'] = t['dice_sum'] / max(1, t['det_tp'])
    s['mean_dice_b'] = t['dice_b_sum'] / max(1, t['dice_b_n'])
    s['two_pass_rate'] = t['two_pass'] / max(1, len(rows))
    tb = defaultdict(float)
    for r in rows:
        for k in ('det_tp_box', 'fdi_tp_box'):
            tb[k] += r.get(k, 0)
    s['det_recall_box'] = tb['det_tp_box'] / max(1, t['n_gt'])
    s['fdi_acc_box'] = tb['fdi_tp_box'] / max(1, tb['det_tp_box'])
    s['fdi_recall_box'] = tb['fdi_tp_box'] / max(1, t['n_gt'])
    return s


def tooth_color(fdi):
    hsv = np.uint8([[[int(fdi * 137.5) % 180, 190, 230]]])
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0])


def draw_panel(rgb, masks, fdis, lines, crop_box=None, full_res=False):
    h, w = rgb.shape[:2]
    if full_res:
        return _draw_panel_full(rgb, masks, fdis, lines, crop_box)
    sc = min(PANEL_W / w, PANEL_H / h)
    nw, nh = max(1, round(w * sc)), max(1, round(h * sc))
    img = cv2.resize(rgb, (nw, nh))
    ms = [cv2.resize(m.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(bool) for m in masks]
    for m, f in zip(ms, fdis):
        img[m] = (img[m] * 0.5 + np.array(tooth_color(f)) * 0.5).astype(np.uint8)
    if len(ms) >= 2:
        ov = np.sum(ms, 0) >= 2
        img[ov] = (img[ov] * 0.25 + np.array([230, 20, 20]) * 0.75).astype(np.uint8)
    for m, f in zip(ms, fdis):
        ctrs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, ctrs, -1, tooth_color(f), 1)
        if ctrs:
            x, y, bw, bh = cv2.boundingRect(max(ctrs, key=cv2.contourArea))
            cv2.putText(img, str(f), (x + bw // 2 - 7, y + bh // 2 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33,
                        (255, 255, 255), 1, cv2.LINE_AA)
    if crop_box is not None:
        x0, y0, x1, y1 = (int(round(v * sc)) for v in crop_box)
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (255, 220, 0), 1)
    canvas = np.full((PANEL_H + LABEL_H, PANEL_W, 3), 20, np.uint8)
    canvas[LABEL_H + (PANEL_H - nh) // 2:LABEL_H + (PANEL_H - nh) // 2 + nh,
           (PANEL_W - nw) // 2:(PANEL_W - nw) // 2 + nw] = img
    pil = Image.fromarray(canvas)
    d = ImageDraw.Draw(pil)
    font = ImageFont.truetype(FONT_PATH, 14)
    small = ImageFont.truetype(FONT_PATH, 12)
    d.text((6, 3), lines[0], font=font, fill=(240, 240, 240))
    if len(lines) > 1:
        d.text((6, 24), lines[1], font=small, fill=(170, 220, 170))
    return np.array(pil)


def _draw_panel_full(rgb, masks, fdis, lines, crop_box=None):
    """원본 해상도 그대로 그린다 (선/글자 크기는 이미지 폭에 비례)."""
    h, w = rgb.shape[:2]
    unit = max(1.0, w / 1000)
    thick = max(1, int(round(unit)))
    img = rgb.copy()
    for m, f in zip(masks, fdis):
        img[m] = (img[m] * 0.55 + np.array(tooth_color(f)) * 0.45).astype(np.uint8)
    if len(masks) >= 2:
        ov = np.sum(masks, 0) >= 2
        img[ov] = (img[ov] * 0.25 + np.array([230, 20, 20]) * 0.75).astype(np.uint8)
    for m, f in zip(masks, fdis):
        ctrs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, ctrs, -1, tooth_color(f), thick, cv2.LINE_AA)
        if ctrs:
            x, y, bw, bh = cv2.boundingRect(max(ctrs, key=cv2.contourArea))
            fs = 0.45 * unit
            (tw, th), _ = cv2.getTextSize(str(f), cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
            org = (x + bw // 2 - tw // 2, y + bh // 2 + th // 2)
            cv2.putText(img, str(f), org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), thick + 2, cv2.LINE_AA)
            cv2.putText(img, str(f), org, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), thick, cv2.LINE_AA)
    if crop_box is not None:
        x0, y0, x1, y1 = (int(round(v)) for v in crop_box)
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (255, 220, 0), 2 * thick)
    label_h = int(round(46 * unit))
    canvas = np.full((h + label_h, w, 3), 20, np.uint8)
    canvas[label_h:] = img
    pil = Image.fromarray(canvas)
    d = ImageDraw.Draw(pil)
    d.text((int(6 * unit), int(2 * unit)), lines[0], font=ImageFont.truetype(FONT_PATH, int(18 * unit)),
           fill=(240, 240, 240))
    if len(lines) > 1:
        d.text((int(6 * unit), int(24 * unit)), lines[1], font=ImageFont.truetype(FONT_PATH, int(15 * unit)),
               fill=(170, 220, 170))
    return np.array(pil)


DEFAULT_MODELS = [
    f'base={BASE_CKPT}',
    f'ft_best={FT_CKPT}',
    'ft_last=outputs/peri_data_fusion_1127_edge_ft/checkpoint.pth',
]
DEFAULT_CONFIGS = ['base:base:0', 'ft_best:ft_best:0', 'ft_best_pad:ft_best:1',
                   'ft_last:ft_last:0', 'ft_last_pad:ft_last:1']


def overlap_f1(pred_ov, gt_ov):
    denom = int(pred_ov.sum()) + int(gt_ov.sum())
    return 1.0 if denom == 0 else 2 * int((pred_ov & gt_ov).sum()) / denom


def collect_zoom(rgb, gt, gt_fdi, preds, out_dir, stem, topk, zoom_h, min_region_px):
    """설정 간 overlap 예측이 갈리는 영역(일부 설정만 overlap으로 잡은 픽셀)을 찾아 확대 패널로 저장."""
    h, w = rgb.shape[:2]
    ovs = {c: (p.sum(0) >= 2) if len(p) else np.zeros((h, w), bool) for c, (p, _) in preds.items()}
    cnt = np.sum(list(ovs.values()), 0)
    disagree = (cnt > 0) & (cnt < len(ovs))
    if disagree.sum() < min_region_px:
        return []
    r = max(3, round(0.004 * (h * h + w * w) ** 0.5))
    merged = cv2.dilate(disagree.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
    n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(merged)
    regions = []
    for k in range(1, n_lab):
        px = int(disagree[lab == k].sum())
        if px >= min_region_px:
            ys, xs = np.nonzero(disagree & (lab == k))
            regions.append((px, stats[k], (xs.mean(), ys.mean())))
    regions.sort(key=lambda t: -t[0])
    gt_ov = gt.sum(0) >= 2
    saved = []
    for ri, (px, (x, y, bw, bh, _), (cx, cy)) in enumerate(regions[:topk]):
        # 큰 영역은 불일치 픽셀 중심 기준 max_side로 잘라 확대 배율을 보장한다.
        side = int(np.clip(max(bw, bh) * 1.3, 128, 320))
        half = side / 2
        x0, x1 = int(max(0, cx - half)), int(min(w, cx + half))
        y0, y1 = int(max(0, cy - half)), int(min(h, cy + half))
        sc = min(4.0, zoom_h / (y1 - y0))
        size = (max(1, round((x1 - x0) * sc)), max(1, round((y1 - y0) * sc)))

        def crop_masks(masks):
            out = [cv2.resize(m[y0:y1, x0:x1].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
                   for m in masks]
            return out

        crop_rgb = cv2.resize(rgb[y0:y1, x0:x1], size, interpolation=cv2.INTER_CUBIC)

        def keep(masks, fdis):
            pairs = [(m, f) for m, f in zip(crop_masks(masks), fdis) if m.any()]
            return [p[0] for p in pairs], [p[1] for p in pairs]

        g_ov_c = gt_ov[y0:y1, x0:x1]
        gm, gf = keep(gt, gt_fdi)
        panels = [_draw_panel_full(crop_rgb, [], [], ['Original (zoom)', f'x{sc:.1f}  [{x0},{y0},{x1},{y1}]']),
                  _draw_panel_full(crop_rgb, gm, gf, ['GT', f'gt_ov={int(g_ov_c.sum())}px'])]
        reg = {}
        for c, (p, pf) in preds.items():
            p_ov_c = ovs[c][y0:y1, x0:x1]
            f1 = overlap_f1(p_ov_c, g_ov_c)
            reg[c] = dict(pred_ov=int(p_ov_c.sum()), tp=int((p_ov_c & g_ov_c).sum()), f1=f1)
            pm, pfd = keep(p, pf)
            panels.append(_draw_panel_full(crop_rgb, pm, pfd, [c, f"ov={reg[c]['pred_ov']}px  F1={f1:.2f}"]))
        name = f'{stem}_r{ri}.jpg'
        cv2.imwrite(os.path.join(out_dir, name), cv2.cvtColor(np.concatenate(panels, 1), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        saved.append(dict(file=name, box=[x0, y0, x1, y1], disagree_px=px, gt_ov=int(g_ov_c.sum()), region=reg))
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--full_res', action='store_true', help='concat 패널을 원본 해상도로 그림')
    ap.add_argument('--pano_only', action='store_true', help='pano 이미지만 평가/저장')
    ap.add_argument('--split', default='valid')
    ap.add_argument('--out_dir', default='outputs/eval_twopass_pad_compare')
    ap.add_argument('--models', nargs='+', default=DEFAULT_MODELS, help='name=checkpoint (EMA 우선 로드)')
    ap.add_argument('--configs', nargs='+', default=DEFAULT_CONFIGS,
                     help='name:model:pad(0/1)[:overlap_probability_threshold] -- 마지막 필드는 '
                          '생략 가능(기본 None=미적용). 주면 중첩 픽셀만 그 값을 넘는 인스턴스로 제한한다 '
                          '(rfdetr.models.segmentation_head.resolve_overlap_masks).')
    ap.add_argument('--exclude_json', default=None,
                    help="평가에서 뺄 영상 목록 json ([{'file': ...}], 예: outputs/gt_audit/clean/valid_flagged.json)")
    ap.add_argument('--no_images', action='store_true', help='pano concat 이미지를 저장하지 않음 (수치만)')
    ap.add_argument('--zoom', action='store_true',
                    help='설정 간 이미지 overlap F1 차이가 --zoom_f1_gap 이상이면 차이 영역 확대 이미지 저장')
    ap.add_argument('--zoom_f1_gap', type=float, default=0.15)
    ap.add_argument('--zoom_topk', type=int, default=3, help='이미지당 확대 영역 수')
    ap.add_argument('--zoom_h', type=int, default=480, help='확대 패널 높이(px)')
    ap.add_argument('--zoom_min_px', type=int, default=150, help='영역 최소 불일치 픽셀')
    args = ap.parse_args()
    img_dir = os.path.join(args.out_dir, 'pano_concat')
    zoom_dir = os.path.join(args.out_dir, 'zoom')
    os.makedirs(img_dir, exist_ok=True)
    if args.zoom:
        os.makedirs(zoom_dir, exist_ok=True)

    from rfdetr.deploy import predict as P
    from rfdetr.datasets.xraypanoramic import label_to_fdi
    import torch
    models, model_info = {}, {}
    for spec in args.models:
        mname, ckpt = spec.split('=', 1)
        P.g_rfdetr_model = None  # init_and_get_model은 전역 싱글톤이라 리셋 안 하면 첫 모델이 재사용됨
        models[mname] = P.init_and_get_model(export=False, use_ema=True, pretrain_weights=ckpt)
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        model_info[mname] = dict(ckpt=ckpt, epoch=ck.get('epoch'), ema='ema_model' in ck or 'best_ema' in ckpt)
        del ck
    assert len({id(m) for m in models.values()}) == len(models)
    configs = []
    for spec in args.configs:
        parts = spec.split(':')
        cname, mname, pad = parts[0], parts[1], parts[2]
        overlap_thr = float(parts[3]) if len(parts) > 3 and parts[3] else None
        configs.append((cname, mname, pad == '1', overlap_thr))
    titles = {c: f"{i + 1}. {c} (ep{model_info[m]['epoch']}) two-pass {'pad W=H' if pad else 'no pad'}"
                 f"{f' ov_thr={ot}' if ot else ''}"
              for i, (c, m, pad, ot) in enumerate(configs)}
    print(json.dumps(model_info, indent=1))

    splits = json.load(open(os.path.join(DATA, 'splits.json')))
    coco = COCO(os.path.join(DATA, args.split, 'annotations.json'))
    cat_fdi = {c['id']: int(label_to_fdi(np.array([c['id']]))[0]) for c in coco.dataset['categories']}
    groups = {c: defaultdict(list) for c, _, _, _ in configs}
    # pano/peri 분류: GT 치아 면적 비율(영상별 중앙값) 2% 기준. 파일명 기준은 오분류가 있음 (예: '513564 pano 2'는 peri)
    ratio_path = 'outputs/tooth_area_ratio/gt_per_image.json'
    gt_ratio = ({r['file']: r['median'] for r in json.load(open(ratio_path)) if r['split'] == args.split}
                if os.path.exists(ratio_path) else {})
    excluded = ({e['file'] for e in json.load(open(args.exclude_json))} if args.exclude_json else set())
    per_image, zoom_index = [], []
    pano_n = 0
    fr = args.full_res
    for n, im in enumerate(coco.dataset['images']):
        anns = coco.imgToAnns[im['id']]
        if not anns:
            continue
        fname = im['file_name'].replace('\\', '/')
        stem = os.path.splitext(os.path.basename(fname))[0]
        src = source_of(splits['files'][args.split][int(os.path.basename(fname).split('_')[0])])
        if fname in excluded:
            continue
        small = im['width'] <= 1000 and im['height'] <= 1000
        if fname in gt_ratio:
            kind = 'peri' if gt_ratio[fname] >= 0.02 else 'pano'
        else:
            kind = 'peri' if small or 'peri' in os.path.basename(fname).lower() else 'pano'
        if args.pano_only and kind != 'pano':
            continue
        img = np.array(Image.open(os.path.join(DATA, args.split, fname)).convert('L'))
        gt = np.stack([coco.annToMask(a).astype(bool) for a in anns])
        gt_fdi = [cat_fdi[a['category_id']] for a in anns]
        gt_boxes = np.array([_coco_bbox_to_xyxy(a['bbox']) for a in anns], dtype=np.float32)
        gt_ov = gt.sum(0) >= 2
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        panels = [draw_panel(rgb, [], [], ['Original', f'{im["width"]}x{im["height"]}'], full_res=fr),
                  draw_panel(rgb, gt, gt_fdi, [f'0. GT  {im["width"]}x{im["height"]}  [{src}]',
                                               f'teeth={len(gt)}  gt_ov={int(gt_ov.sum())}px'], full_res=fr)]
        rec = dict(file=fname, source=src, kind=kind)
        preds = {}
        for cname, mname, pad, overlap_thr in configs:
            _, _, inst, info = P.predict_wrapper(img, models[mname], render=False, return_instance_results=True,
                                                 return_two_pass_info=True, two_pass=True, pad_square=pad,
                                                 overlap_probability_threshold=overlap_thr)
            pred = (np.asarray(inst['masks'], dtype=bool) if inst is not None and len(inst['masks'])
                    else np.zeros((0,) + gt.shape[1:], bool))
            pred_fdi = [int(f) for f in (inst['fdi'] if inst is not None else [])]
            preds[cname] = (pred, pred_fdi)
            row = analyze_image(gt, gt_fdi, pred, pred_fdi)
            row.update(tooth_metrics(gt, gt_fdi, pred, pred_fdi))
            pred_boxes = (np.asarray(inst['boxes'], dtype=np.float32) if inst is not None and len(inst.get('boxes', []))
                          else np.zeros((0, 4), np.float32))
            row.update(tooth_metrics_box(gt_boxes, gt_fdi, pred_boxes, pred_fdi))
            row['two_pass'] = int(bool(info['used_two_pass']))
            row['ov_f1'] = overlap_f1(pred.sum(0) >= 2 if len(pred) else np.zeros_like(gt_ov), gt_ov)
            groups[cname][f'{src}|{kind}'].append(row)
            groups[cname][f'ALL|{kind}'].append(row)
            groups[cname]['ALL'].append(row)
            rec[cname] = row
            if kind == 'pano' and not args.no_images:
                pg = row['pred_ov'] / max(1, row['gt_ov'])
                panels.append(draw_panel(rgb, pred, pred_fdi, [
                    titles[cname],
                    f"detR={row['det_tp']}/{row['n_gt']} FP={row['n_pred'] - row['det_tp']} "
                    f"FDI={row['fdi_tp']}/{row['det_tp']} dice={row['dice_sum'] / max(1, row['det_tp']):.3f} "
                    f"dice_b={row['dice_b_sum'] / max(1, row['dice_b_n']):.3f} "
                    f"ov p/g={pg:.2f} ovF1={row['ov_f1']:.2f}"],
                    info['crop_box'] if info['used_two_pass'] else None, full_res=fr))
        per_image.append(rec)
        if kind == 'pano' and not args.no_images:
            cv2.imwrite(os.path.join(img_dir, f'{pano_n:03d}_{stem}.jpg'),
                        cv2.cvtColor(np.concatenate(panels, 1), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
            pano_n += 1
        if args.zoom:
            f1s = [rec[c]['ov_f1'] for c, _, _, _ in configs]
            gap = max(f1s) - min(f1s)
            # overlap 픽셀이 거의 없는 이미지는 F1이 0/1로 튀므로 제외
            ov_px = max([int(gt_ov.sum())] + [rec[c]['pred_ov'] for c, _, _, _ in configs])
            if gap >= args.zoom_f1_gap and ov_px >= args.zoom_min_px:
                tag = f'gap{int(round(gap * 100)):02d}_{kind}_{stem}'
                saved = collect_zoom(rgb, gt, gt_fdi, preds, zoom_dir, tag, args.zoom_topk, args.zoom_h,
                                     args.zoom_min_px)
                zoom_index.append(dict(file=fname, source=src, kind=kind, f1_gap=gap,
                                       ov_f1={c: rec[c]['ov_f1'] for c, _, _, _ in configs}, regions=saved))
        if n % 20 == 0:
            print(n, '/', len(coco.dataset['images']), flush=True)

    summary = {c: {k: summarize_all(v) for k, v in sorted(g.items())} for c, g in groups.items()}
    json.dump(dict(models=model_info, configs=configs, summary=summary, per_image=per_image),
              open(os.path.join(args.out_dir, 'summary.json'), 'w'), indent=2, default=float)
    if args.zoom:
        zoom_index.sort(key=lambda z: -z['f1_gap'])
        json.dump(zoom_index, open(os.path.join(zoom_dir, 'zoom_index.json'), 'w'), indent=2, default=float)
        print(f'zoom: {len(zoom_index)} images, {sum(len(z["regions"]) for z in zoom_index)} regions -> {zoom_dir}')
    hdr = (f"{'group':22s} {'cfg':12s} {'img':>4s} {'2p%':>5s} {'detP':>6s} {'detR':>6s} {'FDIacc':>6s} "
           f"{'FDI-F1':>6s} {'mIoU':>6s} {'dice':>6s} {'dice_b':>6s} {'ov p/g':>6s} {'ovP':>6s} {'ovR':>6s} {'ovF1':>6s} "
           f"{'spill':>6s} {'pair':>5s} | {'detR_box':>8s} {'FDIacc_b':>8s} {'FDIrec_b':>8s}")
    print(hdr)
    print('# detR/FDIacc/FDI-F1/mIoU/dice는 마스크 IoU>=0.5 매칭 기준(segmentation 변화에 민감).')
    print('# dice_b는 윤곽선 주변 띠(치아 크기에 비례한 폭)만으로 계산한 boundary dice -- 몸통이 아니라 경계부 정확도만 본다.')
    print('# detR_box/FDIacc_b/FDIrec_b는 박스 IoU>=0.5 매칭 기준 -- 분류기/검출기 자체 변화만 본다')
    print('# (refine head만 바뀐 구성에서 앞 열이 떨어져도 이 열이 base와 같으면 마스크 크기 변화로 인한 매칭 오류다).')
    for key in summary[configs[0][0]]:
        for c, _, _, _ in configs:
            s = summary[c][key]
            P_, R_ = s['overlap_precision'], s['overlap_recall']
            print(f"{key:22s} {c:12s} {s['images']:4d} {s['two_pass_rate'] * 100:4.0f}% "
                  f"{s['det_precision'] * 100:5.1f}% {s['det_recall'] * 100:5.1f}% {s['fdi_acc_matched'] * 100:5.1f}% "
                  f"{s['fdi_f1'] * 100:5.1f}% {s['mean_iou']:.4f} {s['mean_dice']:.4f} {s['mean_dice_b']:.4f} "
                  f"{s['pred_over_gt_overlap']:6.2f} {P_ * 100:5.1f}% {R_ * 100:5.1f}% "
                  f"{2 * P_ * R_ / max(1e-9, P_ + R_) * 100:5.1f}% {s['spill_ratio'] * 100:5.2f}% "
                  f"{s['pair_pred_over_gt']:5.2f} | {s['det_recall_box'] * 100:7.1f}% "
                  f"{s['fdi_acc_box'] * 100:7.1f}% {s['fdi_recall_box'] * 100:7.1f}%")
        print()


if __name__ == '__main__':
    main()
