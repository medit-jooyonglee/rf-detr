"""GT / baseline / edge-ft / edge-scratch 세 모델의 치아 중첩 예측을 나란히 시각화한다.

각 이미지마다 5-panel concat:
  [원본] | [GT + overlap 하이라이트] | [baseline 예측] | [edge-ft 예측] | [edge-scratch 예측]

overlap 픽셀은 빨간 오버레이, 각 치아 마스크는 반투명 컬러로 표시.

Run:
  CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. /opt/conda/bin/python rfdetr/scripts/compare_overlap_visual.py \
      [--n_samples 20] [--out_dir outputs/compare_overlap_visual]
"""
import argparse
import json
import os
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pycocotools.coco import COCO

from rfdetr.scripts.analyze_gt_overlap_by_source import DATA

FONT_PATH = '/opt/conda/lib/python3.11/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf'
PANEL_W = 540
PANEL_H = 400
LABEL_H = 36

CHECKPOINTS = {
    'baseline (ep171)':     'outputs/peri_data_fusion_1106_ce/checkpoint_best_ema.pth',
    'edge-ft (ep18)':       'outputs/peri_data_fusion_1127_edge_ft/checkpoint_best_ema.pth',
    'edge-scratch (ep236)': 'outputs/peri_data_fusion_1127_edge_scratch/checkpoint_best_ema.pth',
}


def tooth_color(fdi):
    hue = int(fdi * 137.5) % 180
    hsv = np.uint8([[[hue, 190, 230]]])
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0])


def draw_panel(rgb, masks, fdis, title, overlap_px=None):
    """마스크+overlap 오버레이 패널 (PIL Image 반환)."""
    h, w = rgb.shape[:2]
    scale = min(PANEL_W / w, PANEL_H / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    img = cv2.resize(rgb, (nw, nh))
    overlay = img.copy()

    # 마스크 반투명 채우기
    for mask, fdi in zip(masks, fdis):
        m = cv2.resize(mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(bool)
        c = tooth_color(fdi)
        overlay[m] = (overlay[m] * 0.45 + np.array(c) * 0.55).clip(0, 255).astype(np.uint8)

    # overlap 픽셀 빨간 오버레이
    if overlap_px is not None and overlap_px.any():
        ov = cv2.resize(overlap_px.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(bool)
        overlay[ov] = (overlay[ov] * 0.3 + np.array([220, 30, 30]) * 0.7).clip(0, 255).astype(np.uint8)

    # contour
    for mask, fdi in zip(masks, fdis):
        m = cv2.resize(mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
        ctrs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, ctrs, -1, tooth_color(fdi), 1)

    canvas = np.full((PANEL_H + LABEL_H, PANEL_W, 3), 20, np.uint8)
    y0 = (PANEL_H - nh) // 2
    x0 = (PANEL_W - nw) // 2
    canvas[LABEL_H + y0: LABEL_H + y0 + nh, x0: x0 + nw] = overlay

    # 레이블
    pil = Image.fromarray(canvas)
    try:
        font = ImageFont.truetype(FONT_PATH, 15)
    except Exception:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(pil)
    n_ov = int(overlap_px.sum()) if overlap_px is not None else 0
    sub = f'  ov={n_ov}px  teeth={len(masks)}'
    draw.text((8, 6), title, font=font, fill=(240, 240, 240))
    draw.text((8, 22), sub, font=font, fill=(180, 180, 180))
    return np.array(pil)


def overlap_map(masks):
    if not len(masks):
        return np.zeros(masks[0].shape if len(masks) else (1, 1), bool)
    cnt = np.stack(masks).astype(np.int32).sum(0)
    return cnt >= 2


def run_model(model, img_gray):
    from rfdetr.deploy import predict as P
    _, _, inst = P.predict_wrapper(img_gray, model, render=False,
                                   return_instance_results=True, two_pass=True)
    if inst is None or not len(inst['masks']):
        return [], []
    return list(np.asarray(inst['masks'], dtype=bool)), [int(f) for f in inst['fdi']]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_samples', type=int, default=24)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--split', default='valid')
    ap.add_argument('--out_dir', default='outputs/compare_overlap_visual')
    ap.add_argument('--only_peri', action='store_true', help='치근단 이미지만 (peri)')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    coco = COCO(os.path.join(DATA, args.split, 'annotations.json'))
    images = [im for im in coco.dataset['images'] if coco.imgToAnns[im['id']]]
    if args.only_peri:
        images = [im for im in images if im['width'] <= 1000 and im['height'] <= 1000]

    random.seed(args.seed)
    sample = random.sample(images, min(args.n_samples, len(images)))

    from rfdetr.datasets.xraypanoramic import label_to_fdi
    cat_fdi = {c['id']: int(label_to_fdi(np.array([c['id']]))[0]) for c in coco.dataset['categories']}

    # 모델 로드
    from rfdetr.deploy import predict as P
    models = {}
    for tag, ckpt in CHECKPOINTS.items():
        print(f'Loading {tag} ...', flush=True)
        P.g_rfdetr_model = None  # 전역 싱글톤 리셋 (안 하면 첫 모델이 재사용됨)
        models[tag] = P.init_and_get_model(export=False, use_ema=True, pretrain_weights=ckpt)

    rows = []
    for i, im in enumerate(sample):
        print(f'[{i+1}/{len(sample)}] {im["file_name"]}', flush=True)
        fname = im['file_name'].replace('\\', '/')
        img_path = os.path.join(DATA, args.split, fname)
        img_gray = np.array(Image.open(img_path).convert('L'))
        img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)

        anns = coco.imgToAnns[im['id']]
        gt_masks = [coco.annToMask(a).astype(bool) for a in anns]
        gt_fdi = [cat_fdi[a['category_id']] for a in anns]

        panels = []
        # 원본
        orig_panel = np.full((PANEL_H + LABEL_H, PANEL_W, 3), 20, np.uint8)
        h, w = img_gray.shape
        sc = min(PANEL_W / w, PANEL_H / h)
        nw, nh = max(1, round(w * sc)), max(1, round(h * sc))
        resized = cv2.resize(img_rgb, (nw, nh))
        y0, x0 = (PANEL_H - nh) // 2, (PANEL_W - nw) // 2
        orig_panel[LABEL_H + y0: LABEL_H + y0 + nh, x0: x0 + nw] = resized
        pil_orig = Image.fromarray(orig_panel)
        try:
            font = ImageFont.truetype(FONT_PATH, 15)
        except Exception:
            font = ImageFont.load_default()
        ImageDraw.Draw(pil_orig).text((8, 10), 'Original', font=font, fill=(240, 240, 240))
        panels.append(np.array(pil_orig))

        # GT
        gt_ov = overlap_map(gt_masks) if gt_masks else np.zeros(img_gray.shape, bool)
        panels.append(draw_panel(img_rgb, gt_masks, gt_fdi,
                                 f'GT  (teeth={len(gt_masks)})', gt_ov))

        # 각 모델
        for tag, model in models.items():
            pred_masks, pred_fdi = run_model(model, img_gray)
            pred_ov = overlap_map(pred_masks) if pred_masks else np.zeros(img_gray.shape, bool)
            gt_ov_px = int(gt_ov.sum())
            pred_ov_px = int(pred_ov.sum())
            ratio = pred_ov_px / max(1, gt_ov_px)
            title = f'{tag}  p/g={ratio:.2f}'
            panels.append(draw_panel(img_rgb, pred_masks, pred_fdi, title, pred_ov))

        row_img = np.concatenate(panels, axis=1)
        rows.append(row_img)

        # 개별 이미지 저장
        base = os.path.splitext(os.path.basename(fname))[0]
        cv2.imwrite(os.path.join(args.out_dir, f'{i:03d}_{base}.jpg'),
                    cv2.cvtColor(row_img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])

    # 전체 세로 concat
    final = np.concatenate(rows, axis=0)
    out_path = os.path.join(args.out_dir, 'all_concat.jpg')
    cv2.imwrite(out_path, cv2.cvtColor(final, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f'\nSaved: {out_path}  ({final.shape[1]}x{final.shape[0]})')


if __name__ == '__main__':
    main()
