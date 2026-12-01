"""파노라믹 추론 시 입력 리사이즈 옵션 비교.

현재 export 고정크기(384×704) vs 정사각형 패딩(W=H) 옵션이 파노라믹 결과에 미치는 영향 체크.

옵션별로 같은 pano 이미지를 추론하여:
  - segmAP / overlap 수치 비교
  - 시각적 concat 출력 (원본 | 384×704 | 640×640 | 704×704)

Run:
  CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. /opt/conda/bin/python rfdetr/scripts/compare_pano_resize_options.py \
      [--ckpt outputs/peri_data_fusion_1127_edge_ft/checkpoint_best_ema.pth] \
      [--n_samples 20] [--out_dir outputs/compare_pano_resize]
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
from rfdetr.deploy.predict import resize_image

FONT_PATH = '/opt/conda/lib/python3.11/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf'

# 비교할 resize 옵션: (레이블, resize_hw or None=가변)
RESIZE_OPTIONS = [
    ('384×704\n(현재export)', (384, 704)),
    ('640×640\n(square)', (640, 640)),
    ('704×704\n(square-wide)', (704, 704)),
]

PANEL_W = 580
PANEL_H = 220
LABEL_H = 48


def tooth_color(fdi):
    hue = int(fdi * 137.5) % 180
    hsv = np.uint8([[[hue, 190, 230]]])
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0])


def overlap_map(masks):
    if not len(masks):
        return np.zeros((1, 1), bool)
    return np.stack(masks).astype(np.int32).sum(0) >= 2


def draw_panel(rgb, masks, fdis, title, overlap_px=None, resize_hw=None):
    h, w = rgb.shape[:2]
    # resize_hw canvas를 미리 보여줌
    if resize_hw is not None:
        rh, rw = resize_hw
        canvas_ar = rw / rh
    else:
        canvas_ar = w / h

    scale = min(PANEL_W / w, PANEL_H / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    img = cv2.resize(rgb, (nw, nh))
    overlay = img.copy()

    for mask, fdi in zip(masks, fdis):
        m = cv2.resize(mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(bool)
        c = tooth_color(fdi)
        overlay[m] = (overlay[m] * 0.45 + np.array(c) * 0.55).clip(0, 255).astype(np.uint8)

    if overlap_px is not None and overlap_px.shape == masks[0].shape if masks else False:
        ov = cv2.resize(overlap_px.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(bool)
        overlay[ov] = (overlay[ov] * 0.3 + np.array([220, 30, 30]) * 0.7).clip(0, 255).astype(np.uint8)

    for mask, fdi in zip(masks, fdis):
        m = cv2.resize(mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
        ctrs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, ctrs, -1, tooth_color(fdi), 1)

    canvas = np.full((PANEL_H + LABEL_H, PANEL_W, 3), 20, np.uint8)
    y0 = (PANEL_H - nh) // 2
    x0 = (PANEL_W - nw) // 2
    canvas[LABEL_H + y0: LABEL_H + y0 + nh, x0: x0 + nw] = overlay

    pil = Image.fromarray(canvas)
    try:
        font = ImageFont.truetype(FONT_PATH, 13)
        font_sm = ImageFont.truetype(FONT_PATH, 11)
    except Exception:
        font = font_sm = ImageFont.load_default()
    draw = ImageDraw.Draw(pil)
    n_ov = int(overlap_px.sum()) if overlap_px is not None and hasattr(overlap_px, 'sum') else 0
    sub = f'  teeth={len(masks)}  ov={n_ov}px'
    draw.text((6, 4), title, font=font, fill=(240, 240, 240))
    draw.text((6, 28), sub, font=font_sm, fill=(160, 200, 160))
    return np.array(pil)


def run_inference(img_gray, model, resize_hw):
    import torch
    from rfdetr.deploy.predict import _predict_single_pass
    model_param = next(model.parameters(), None)
    convert_opts = {}
    if model_param is not None:
        convert_opts = {'device': model_param.device, 'dtype': model_param.dtype}
    _, _, inst = _predict_single_pass(img_gray, model, convert_opts, render=False,
                                      fdi_refinement=True, resize_hw=resize_hw,
                                      confidence_threshold=0.5)
    if inst is None or not len(inst.get('masks', [])):
        return [], []
    return list(np.asarray(inst['masks'], dtype=bool)), [int(f) for f in inst['fdi']]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='outputs/peri_data_fusion_1127_edge_ft/checkpoint_best_ema.pth')
    ap.add_argument('--n_samples', type=int, default=20)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--split', default='valid')
    ap.add_argument('--out_dir', default='outputs/compare_pano_resize')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    coco = COCO(os.path.join(DATA, args.split, 'annotations.json'))
    # pano only
    pano_imgs = [im for im in coco.dataset['images']
                 if coco.imgToAnns[im['id']] and (im['width'] > 1000 or im['height'] > 1000)]
    random.seed(args.seed)
    sample = random.sample(pano_imgs, min(args.n_samples, len(pano_imgs)))

    from rfdetr.datasets.xraypanoramic import label_to_fdi
    cat_fdi = {c['id']: int(label_to_fdi(np.array([c['id']]))[0]) for c in coco.dataset['categories']}

    from rfdetr.deploy import predict as P
    print(f'Loading {args.ckpt} ...', flush=True)
    model = P.init_and_get_model(export=False, use_ema=True, pretrain_weights=args.ckpt)

    # 집계용
    agg = {tag: {'gt_ov': 0, 'pred_ov': 0, 'tp_ov': 0, 'teeth': 0} for tag, _ in RESIZE_OPTIONS}

    rows = []
    for i, im in enumerate(sample):
        print(f'[{i+1}/{len(sample)}] {im["file_name"]} ({im["width"]}×{im["height"]})', flush=True)
        fname = im['file_name'].replace('\\', '/')
        img_path = os.path.join(DATA, args.split, fname)
        img_gray = np.array(Image.open(img_path).convert('L'))
        img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)

        anns = coco.imgToAnns[im['id']]
        gt_masks = [coco.annToMask(a).astype(bool) for a in anns]
        gt_fdi = [cat_fdi[a['category_id']] for a in anns]
        gt_ov = overlap_map(gt_masks) if gt_masks else np.zeros(img_gray.shape, bool)

        panels = []

        # 원본 패널 (GT)
        h, w = img_gray.shape
        sc = min(PANEL_W / w, PANEL_H / h)
        nw2, nh2 = max(1, round(w * sc)), max(1, round(h * sc))
        orig_c = np.full((PANEL_H + LABEL_H, PANEL_W, 3), 20, np.uint8)
        orig_c[LABEL_H + (PANEL_H - nh2)//2: LABEL_H + (PANEL_H - nh2)//2 + nh2,
               (PANEL_W - nw2)//2:(PANEL_W - nw2)//2 + nw2] = cv2.resize(img_rgb, (nw2, nh2))
        pil_o = Image.fromarray(orig_c)
        try:
            font = ImageFont.truetype(FONT_PATH, 13)
        except Exception:
            font = ImageFont.load_default()
        ImageDraw.Draw(pil_o).text((6, 10), f'GT ({im["width"]}×{im["height"]})\nteeth={len(gt_masks)}  gt_ov={gt_ov.sum()}px',
                                    font=font, fill=(240, 240, 240))
        panels.append(np.array(pil_o))

        for tag, resize_hw in RESIZE_OPTIONS:
            pred_masks, pred_fdi = run_inference(img_gray, model, resize_hw)
            pred_ov = overlap_map(pred_masks) if pred_masks else np.zeros(img_gray.shape, bool)
            gt_px = int(gt_ov.sum())
            pr_px = int(pred_ov.sum())
            tp = int((pred_ov & gt_ov).sum())
            ratio = pr_px / max(1, gt_px)
            prec = tp / max(1, pr_px) * 100
            rec = tp / max(1, gt_px) * 100
            title = f'{tag}  p/g={ratio:.2f}  P={prec:.0f}%  R={rec:.0f}%'
            # 패딩 영역 시각화용 canvas
            if resize_hw:
                rsz, cb = resize_image(img_gray, resize_hw=resize_hw)
                # 패딩 비율 표시
                pad_ratio = 1 - ((cb[2]-cb[0]) * (cb[3]-cb[1])) / (rsz.shape[0]*rsz.shape[1])
                title += f'\n pad={pad_ratio*100:.0f}%'
            panels.append(draw_panel(img_rgb, pred_masks, pred_fdi, title, pred_ov, resize_hw))
            agg[tag]['gt_ov'] += gt_px
            agg[tag]['pred_ov'] += pr_px
            agg[tag]['tp_ov'] += tp
            agg[tag]['teeth'] += len(pred_masks)

        row_img = np.concatenate(panels, axis=1)
        rows.append(row_img)
        base = os.path.splitext(os.path.basename(fname))[0]
        cv2.imwrite(os.path.join(args.out_dir, f'{i:03d}_{base}.jpg'),
                    cv2.cvtColor(row_img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])

    # 요약
    print('\n=== Summary ===')
    print(f'{"option":20s} {"pred/gt":>8s} {"prec":>7s} {"rec":>7s} {"teeth":>7s}')
    for tag, _ in RESIZE_OPTIONS:
        a = agg[tag]
        ratio = a['pred_ov'] / max(1, a['gt_ov'])
        prec = a['tp_ov'] / max(1, a['pred_ov']) * 100
        rec = a['tp_ov'] / max(1, a['gt_ov']) * 100
        print(f'{tag.replace(chr(10), " "):20s} {ratio:8.3f} {prec:7.1f}% {rec:7.1f}% {a["teeth"]:7d}')

    final = np.concatenate(rows, axis=0)
    out_path = os.path.join(args.out_dir, 'pano_resize_all_concat.jpg')
    cv2.imwrite(out_path, cv2.cvtColor(final, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f'\nSaved: {out_path}  ({final.shape[1]}x{final.shape[0]})')


if __name__ == '__main__':
    main()
