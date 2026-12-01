# RF-DETR: SOTA Real-Time Detection and Segmentation Model

[![version](https://badge.fury.io/py/rfdetr.svg)](https://badge.fury.io/py/rfdetr)
[![downloads](https://img.shields.io/pypi/dm/rfdetr)](https://pypistats.org/packages/rfdetr)
[![arXiv](https://img.shields.io/badge/arXiv-2511.09554-b31b1b.svg)](https://arxiv.org/abs/2511.09554)
[![python-version](https://img.shields.io/pypi/pyversions/rfdetr)](https://badge.fury.io/py/rfdetr)
[![license](https://img.shields.io/badge/license-Apache%202.0-blue)](https://github.com/roboflow/rfdetr/blob/main/LICENSE)

[![hf space](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/SkalskiP/RF-DETR)
[![colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/roboflow-ai/notebooks/blob/main/notebooks/how-to-finetune-rf-detr-on-detection-dataset.ipynb)
[![roboflow](https://raw.githubusercontent.com/roboflow-ai/notebooks/main/assets/badges/roboflow-blogpost.svg)](https://blog.roboflow.com/rf-detr)
[![discord](https://img.shields.io/discord/1159501506232451173?logo=discord&label=discord&labelColor=fff&color=5865f2&link=https%3A%2F%2Fdiscord.gg%2FGbfgXGJ8Bk)](https://discord.gg/GbfgXGJ8Bk)


RF-DETR is a real-time, transformer-based object detection and instance segmentation model architecture developed by Roboflow and released under the Apache 2.0 license.

RF-DETR is the first real-time model to exceed 60 AP on the [Microsoft COCO object detection benchmark](https://cocodataset.org/#home) alongside competitive performance at base sizes. It also achieves state-of-the-art performance on [RF100-VL](https://github.com/roboflow/rf100-vl), an object detection benchmark that measures model domain adaptability to real world problems. RF-DETR is fastest and most accurate for its size when compared current real-time objection models.

On image segmentation, RF-DETR Seg (Preview) is 3x faster and more accurate than the largest YOLO when evaluated on the Microsoft COCO Segmentation benchmark, defining a new real-time state-of-the-art for the industry-standard benchmark in segmentation model evaluation.

[![rf-detr-tutorial-banner](https://github.com/user-attachments/assets/555a45c3-96e8-4d8a-ad29-f23403c8edfd)](https://youtu.be/-OvpdLAElFA)

## News

- `2025/11/13`: We release a paper representing our work on RF-DETR, [RF-DETR: Neural Architecture Search for Real-Time Detection Transformers](https://arxiv.org/abs/2511.09554), on Arxiv.
- `2025/10/02`: We release RF-DETR-Seg (Preview), a preview of our instance segmentation head for RF-DETR.
- `2025/07/23`: We release three new checkpoints for RF-DETR: Nano, Small, and Medium.
    - RF-DETR Base is now deprecated. We recommend using RF-DETR Medium which offers subtantially better accuracy at comparable latency.
- `2025/05/16`: We release an 'optimize_for_inference' method which speeds up native PyTorch by up to 2x, depending on platform.
- `2025/04/03`: We release early stopping, gradient checkpointing, metrics saving, training resume, TensorBoard and W&B logging support.
- `2025/03/20`: We release RF-DETR real-time object detection model. **Code and checkpoint for RF-DETR-large and RF-DETR-base are available.**

## Results

RF-DETR achieves state-of-the-art performance on both the Microsoft COCO and the RF100-VL benchmarks.

The below tables shows how RF-DETR performs when validated on the Microsoft COCO benchmark for object detection and image segmentation.

### Object Detection Benchmarks

![rf-detr-coco-rf100-vl-9](https://media.roboflow.com/rfdetr/pareto1.png)

| Architecture | COCO AP<sub>50</sub> |  COCO AP<sub>50:95</sub>   |  RF100VL AP<sub>50</sub>   | RF100VL AP<sub>50:95</sub>  |  Latency (ms)   |   Params (M) |   Resolution  |
|:------------:|:--------------------:|:--------------------------:|:--------------------------:|:---------------------------:|:---------------:|:------------:|:-------------:|
|  RF-DETR-N   |         67.6         |            48.4            |            84.1            |            57.1             |      2.32       |         30.5 |       384x384 |
|  RF-DETR-S   |         72.1         |            53.0            |            85.9            |            59.6             |      3.52       |         32.1 |       512x512 |
|  RF-DETR-M   |         73.6         |            54.7            |            86.6            |            60.6             |      4.52       |         33.7 |       576x576 |
|   YOLO11-N   |         52.0         |            37.4            |            81.4            |            55.3             |      2.49       |          2.6 |       640x640 |
|   YOLO11-S   |         59.7         |            44.4            |            82.3            |            56.2             |      3.16       |          9.4 |       640x640 |
|   YOLO11-M   |         64.1         |            48.6            |            82.5            |            56.5             |      5.13       |         20.1 |       640x640 |
|   YOLO11-L   |         65.3         |            50.2            |             x              |              x              |      6.65       |         25.3 |       640x640 |
|   YOLO11-X   |         66.5         |            51.2            |             x              |              x              |      11.92      |         56.9 |       640x640 |
|  LW-DETR-T   |         60.7         |            42.9            |             x              |              x              |      1.91       |         12.1 |       640x640 |
|  LW-DETR-S   |         66.8         |            48.0            |            84.5            |            58.0             |      2.62       |         14.6 |       640x640 |
|  LW-DETR-M   |         72.0         |            52.6            |            85.2            |            59.4             |      4.49       |         28.2 |       640x640 |
|   D-FINE-N   |         60.2         |            42.7            |            83.6            |            57.7             |      2.12       |          3.8 |       640x640 |
|   D-FINE-S   |         67.6         |            50.7            |            84.5            |            59.9             |      3.55       |         10.2 |       640x640 |
|   D-FINE-M   |         72.6         |            55.1            |            84.6            |            60.2             |      5.68       |         19.2 |       640x640 |

[See our benchmark notes in the RF-DETR documentation.](https://rfdetr.roboflow.com/learn/benchmarks/)

_We are actively working on RF-DETR Large and X-Large models using the same techniques we used to achieve the strong accuracy that RF-DETR Medium attains. This is why RF-DETR Large and X-Large is not yet reported on our pareto charts and why we haven't benchmarked other models at similar sizes. Check back in the next few weeks for the launch of new RF-DETR Large and X-Large models._

### Instance Segmentation Benchmarks

![rf-detr-coco-rf100-vl-9](https://media.roboflow.com/rfdetr/pareto_segmentation.png)

| Model Name              | Reported Latency | Reported mAP | Measured Latency | Measured mAP |
|-------------------------|------------------|--------------|------------------|--------------|
| RF-DETR Seg-Preview@312 |                  |              | 3.3              | 39.4         |
| YOLO11n-Seg             | 1.8              | 32.0         | 3.6              | 30.0         |
| YOLOv8n-Seg             |                  | 30.5         | 3.5              | 28.3         |
| RF-DETR Seg-Preview@384 |                  |              | 4.5              | 42.7         |
| YOLO11s-Seg             | 2.9              | 37.8         | 4.6              | 35.0         |
| YOLOv8s-Seg             |                  | 36.8         | 4.2              | 34.0         |
| RF-DETR Seg-Preview@432 |                  |              | 5.6              | 44.3         |
| YOLO11m-Seg             | 6.3              | 41.5         | 6.9              | 38.5         |
| YOLOv8m-Seg             |                  | 40.8         | 7.0              | 37.3         |
| YOLO11l-Seg             | 7.8              | 42.9         | 8.3              | 39.5         |
| YOLOv8l-Seg             |                  | 42.6         | 9.7              | 39.0         |
| YOLO11x-Seg             | 15.8             | 43.8         | 13.7             | 40.1         |
| YOLOv8x-Seg             |                  | 43.4         | 14.0             | 39.5         |

For more information on measuring end-to-end latency for models, see our open source [Single Artifact Benchmarking tool](https://github.com/roboflow/single_artifact_benchmarking).

## Installation

To install RF-DETR, install the `rfdetr` package in a [**Python>=3.9**](https://www.python.org/) environment with `pip`:

```bash
pip install rfdetr
```

<details>
<summary>Install from source</summary>

<br>

By installing RF-DETR from source, you can explore the most recent features and enhancements that have not yet been officially released. Please note that these updates are still in development and may not be as stable as the latest published release.

```bash
pip install git+https://github.com/roboflow/rf-detr.git
```

</details>

## Inference

The easiest path to deployment is using Roboflow's [Inference](https://github.com/roboflow/inference) package. 

The code below lets you run `rfdetr-base` on an image:

```python
import os
import supervision as sv
from inference import get_model
from PIL import Image
from io import BytesIO
import requests

url = "https://media.roboflow.com/dog.jpeg"
image = Image.open(BytesIO(requests.get(url).content))

model = get_model("rfdetr-base")

predictions = model.infer(image, confidence=0.5)[0]

detections = sv.Detections.from_inference(predictions)

labels = [prediction.class_name for prediction in predictions.predictions]

annotated_image = image.copy()
annotated_image = sv.BoxAnnotator(color=sv.ColorPalette.ROBOFLOW).annotate(annotated_image, detections)
annotated_image = sv.LabelAnnotator(color=sv.ColorPalette.ROBOFLOW).annotate(annotated_image, detections, labels)
```

To use segmentation, use the `rfdetr-seg-preview` model ID. This model will return segmentation masks from a RF-DETR-Seg (Preview) model trained on the Microsoft COCO dataset.

## Predict

You can also use the .predict method to perform inference during local development. The `.predict()` method accepts various input formats, including file paths, PIL images, NumPy arrays, and torch tensors. Please ensure inputs use RGB channel order. For `torch.Tensor` inputs specifically, they must have a shape of `(3, H, W)` with values normalized to the `[0..1)` range. If you don't plan to modify the image or batch size dynamically at runtime, you can also use `.optimize_for_inference()` to get up to 2x end-to-end speedup, depending on platform.

```python
import io
import requests
import supervision as sv
from PIL import Image
from rfdetr import RFDETRBase
from rfdetr.util.coco_classes import COCO_CLASSES

model = RFDETRBase()

model.optimize_for_inference()

url = "https://media.roboflow.com/notebooks/examples/dog-2.jpeg"

image = Image.open(io.BytesIO(requests.get(url).content))
detections = model.predict(image, threshold=0.5)

labels = [
    f"{COCO_CLASSES[class_id]} {confidence:.2f}"
    for class_id, confidence
    in zip(detections.class_id, detections.confidence)
]

annotated_image = image.copy()
annotated_image = sv.BoxAnnotator().annotate(annotated_image, detections)
annotated_image = sv.LabelAnnotator().annotate(annotated_image, detections, labels)

sv.plot_image(annotated_image)
```

### Train a Model

You can fine-tune an RF-DETR Nano, Small, Medium, and Base model with a custom dataset using the `rfdetr` Python package.

[Learn how to train an RF-DETR model.](https://rfdetr.roboflow.com/learn/train/)

## Documentation

Visit our [documentation website](https://rfdetr.roboflow.com) to learn more about how to use RF-DETR.

## License

Both the code and the weights pretrained on the COCO dataset are released under the [Apache 2.0 license](https://github.com/roboflow/r-flow/blob/main/LICENSE).

## Acknowledgements

Our work is built upon [LW-DETR](https://arxiv.org/pdf/2406.03459), [DINOv2](https://arxiv.org/pdf/2304.07193), and [Deformable DETR](https://arxiv.org/pdf/2010.04159). Thanks to their authors for their excellent work!

## Citation

If you find our work helpful for your research, please consider citing the following BibTeX entry.

```bibtex
@misc{rf-detr,
    title={RF-DETR: Neural Architecture Search for Real-Time Detection Transformers}, 
    author={Isaac Robinson and Peter Robicheaux and Matvei Popov and Deva Ramanan and Neehar Peri},
    year={2025},
    eprint={2511.09554},
    archivePrefix={arXiv},
    primaryClass={cs.CV},
    url={https://arxiv.org/abs/2511.09554}, 
}
```

## Contribute

We welcome and appreciate all contributions! If you notice any issues or bugs, have questions, or would like to suggest new features, please [open an issue](https://github.com/roboflow/rf-detr/issues/new) or pull request. By sharing your ideas and improvements, you help make RF-DETR better for everyone.

<div align="center">
      <a href="https://youtube.com/roboflow">
          <img
            src="https://media.roboflow.com/notebooks/template/icons/purple/youtube.png?ik-sdk-version=javascript-1.4.3&updatedAt=1672949634652"
            width="3%"
          />
      </a>
      <img src="https://raw.githubusercontent.com/ultralytics/assets/main/social/logo-transparent.png" width="3%"/>
      <a href="https://roboflow.com">
          <img
            src="https://media.roboflow.com/notebooks/template/icons/purple/roboflow-app.png?ik-sdk-version=javascript-1.4.3&updatedAt=1672949746649"
            width="3%"
          />
      </a>
      <img src="https://raw.githubusercontent.com/ultralytics/assets/main/social/logo-transparent.png" width="3%"/>
      <a href="https://www.linkedin.com/company/roboflow-ai/">
          <img
            src="https://media.roboflow.com/notebooks/template/icons/purple/linkedin.png?ik-sdk-version=javascript-1.4.3&updatedAt=1672949633691"
            width="3%"
          />
      </a>
      <img src="https://raw.githubusercontent.com/ultralytics/assets/main/social/logo-transparent.png" width="3%"/>
      <a href="https://docs.roboflow.com">
          <img
            src="https://media.roboflow.com/notebooks/template/icons/purple/knowledge.png?ik-sdk-version=javascript-1.4.3&updatedAt=1672949634511"
            width="3%"
          />
      </a>
      <img src="https://raw.githubusercontent.com/ultralytics/assets/main/social/logo-transparent.png" width="3%"/>
      <a href="https://discuss.roboflow.com">
          <img
            src="https://media.roboflow.com/notebooks/template/icons/purple/forum.png?ik-sdk-version=javascript-1.4.3&updatedAt=1672949633584"
            width="3%"
          />
      <img src="https://raw.githubusercontent.com/ultralytics/assets/main/social/logo-transparent.png" width="3%"/>
      <a href="https://blog.roboflow.com">
          <img
            src="https://media.roboflow.com/notebooks/template/icons/purple/blog.png?ik-sdk-version=javascript-1.4.3&updatedAt=1672949633605"
            width="3%"
          />
      </a>
      </a>
  </div>
</div>


--------------


xray 데이터셋



|데이터셋 이름|url|변환 코드| local 경로|
|------|---|---|---|
|Teeth Segmentation on dental X-ray images|https://www.kaggle.com/datasets/humansintheloop/teeth-segmentation-on-dental-x-ray-images|없음|E:\dataset\reverse_tomosynthesis\kaggle_xrays\xray_teeth_seg_kaggle|
|The Tufts Dental Database 2022|https://www.kaggle.com/datasets/tommyngx/the-tufts-dental-database-2022/data|rfdetr\util\dataloader.py::tufts_to_coco|E:\dataset\reverse_tomosynthesis\kaggle_xrays\kaggle_2222|
|UFBA-425|https://figshare.com/articles/dataset/UFBA-425/29827475|확인필요|-|-|
|A dual-labeled dataset|https://www.kaggle.com/datasets/zwbzwb12341234/a-dual-labeled-dataset|-|-|-|
|자체 학습 데이터셋 | 백원장님 데이터셋 & | https://github.com/medit-AI/labelme.git/  examples\instance_segmentation\labelme2coco.py |-|-|




* 변환코드는 rfdetr\datasets\xraypanoramic.py 에서 읽을수 있게 coco-format으로 변환 스크립트
* https://www.kaggle.com/datasets/zwbzwb12341234/a-dual-labeled-dataset

<!-- * 추가 확인 필요 데이터셋 :  // E:\dataset\reverse_tomosynthesis\kaggle_xrays\ufba-425 -->
두개 데이터 타입 지원


한개는 []()

* Teeth Segmentation JSON/d2 폴더 구성의 데이터셋 : "./ann" json  annotation 데이터가 포함되어 있음

다른 하나는()
* segmetation info. json파일이 큰 용량으로 지원되고, 상기 "./ann" 형식으로 변환해서 사용한다.(dataloader.py)
  rfdetr/util/dataloader.py



기타 xray 유용한 데이터셋
* xray 치아 진단 데이터
* https://www.kaggle.com/datasets/abbasseifossadat/dental-radiography-segmentation
* https://www.kaggle.com/datasets/imtkaggleteam/dental-opg-xray-dataset
* https://www.kaggle.com/code/thunderpede/dental-x-rays-caries-segmentation-unet/input?scriptVersionId=135534755&select=labels


* 모델 수정
  * 모델 경량화를 위해 divnov2 모듈 수정
    * tiny 버전 추가 - dinov2_windowed_tiny 
* 학습 환경 수정

* pretrained-weights (`outputs/pretrained`는 git submodule, 실제 weight는 git-lfs로 관리 — [medit-AI/pretrained_models](https://github.com/medit-AI/pretrained_models))
  * xray-panoramic-teeth-seg (`outputs/pretrained/segmentation/xray_teeth_seg/`)

    | 모델 | 경로 | 상태 | 비고 |
    |---|---|---|---|
    | **peri_data_fusion_1130_E1_pair15** | `peri_data_fusion_1130_E1_pair15/checkpoint_best_ema.pth` | **최신 추천 (2026-12-01 등재)** | baseline(1106_ce)에서 refine head만 재학습, 치아 중첩 과검출 감소. FDI/검출기는 baseline과 완전 동일(frozen). 상세: [docs/eval_20261130.md](docs/eval_20261130.md) |
    | peri_data_fusion_1106_ce | `peri_data_fusion_1106_ce/checkpoint_best_ema.pth` | baseline (배포 1차 버전) | pano/peri 치아 분할 + FDI, two-pass 배포 경로(`predict_wrapper`) 기준 모델. TSD/dentex 미학습 |
    | export/peri_data_fusion_1106_ce | `export/peri_data_fusion_1106_ce/pano_peri_1106_ce/{pano,peri}_model_libtorch.pt` | baseline의 libtorch export | C++ `kernel` 배포용 |
    | panoramic_overlapfix | `panoramic_overlapfix/checkpoint_best_total.pth` | 구버전 | 커밋 로그 기준 "치아 panoramic 검출 모듈, reverse-tomo에 탑재한 버전" — 이번 E1 계열과는 별개의 과거 overlap 개선 시도 |
    | bounding_bbox_regularization | `bounding_bbox_regularization/checkpoint.pth` | 구버전 | 바운딩박스 정규화 실험 버전 (가장 오래됨) |

    새 배포 모델을 추가할 때는 `outputs/pretrained` 서브모듈에 `checkpoint_best_ema.pth` + `config/*.yaml`을 같은 구조로 커밋하고, 위 표와
    부모 레포의 서브모듈 포인터를 같이 갱신한다.





## xray 데이터셋 변환 · 평가 COCO json 빌드

자세한 원인 분석은 [docs/troubleshoots/xray_coco_json_segm_eval.md](docs/troubleshoots/xray_coco_json_segm_eval.md)에 있다.

### 데이터셋별 처리

| 데이터 | 학습 라벨 | 포맷 변환 | 평가 json(`xray_coco_33_seg_v2.json`) |
|---|---|---|---|
| ① Kaggle (`xray_teeth_seg_kaggle/.../d2`) | `ann/*.json` (supervisely 원본) | 불필요 | 포함 |
| ② Tufts (`kaggle_2222`) | `ann/*.json` (`teeth_polygon.pkl`에서 변환) | **필요** (`rfdetr/util/dataloader.py`) | 포함 |
| ③ 자체 데이터 (`cbct_ios_dcm_latest_0824`) | `annotations.json` (labelme → COCO, 원본 좌표) | labelme repo `labelme2coco.py` (라벨 수정 시에만) | **제외** (train 전용, 420장 전부 train) |

빌드는 두 단계이고, **순서가 중요하다.** 평가 json의 Tufts polygon은 `kaggle_2222/ann/*.json`에서 읽으므로 ① Tufts 포맷 변환을 먼저 하고 ② 평가 json을 빌드한다.

| 단계 | 대상 | 결과 | 명령 |
|---|---|---|---|
| ① 포맷 변환 | Tufts만 | `kaggle_2222/ann/*.json` (학습 라벨) | `python -m rfdetr.cli.main --build_tufts` |
| ② 평가 GT json 빌드 | Kaggle + Tufts를 **한 파일로** | `xray_coco_33_seg_v2.json` | `python -m rfdetr.cli.main --build_json` |

- 평가 json은 반드시 Kaggle과 Tufts가 한 파일에 같이 들어가야 한다. `main.py`는 `annot_file` 하나만 넘기고, `XrayPnoaramicInstanceCoco`가 val의 ①② 이미지가 전부 그 json에 있는지 assert로 확인한다. 데이터셋별로 따로 빌드하면 assert에서 멈춘다.
- 평가 json은 **원본 이미지 좌표** 기준이다(width/height, bbox, polygon, area 모두 원본). 학습할 때는 기존처럼 resize(너비 640, stride 64)해서 사용하고, 평가 json은 학습 라벨로 쓰이지 않는다.

### 재빌드 명령 (repo 루트)

데이터 경로는 `rfdetr/cli/main.py::train_from_xray_teeth_dir`에 플랫폼별(Windows 로컬 / Linux 서버)로 들어 있는 학습 경로를 그대로 쓴다.

```bash
# Tufts 변환 + 평가 json 빌드 (한 번에)
python -m rfdetr.cli.main --build_tufts --build_json

# 따로 실행할 때
python -m rfdetr.cli.main --build_tufts   # Tufts 포맷 변환 + 변환 점검
python -m rfdetr.cli.main --build_json    # 평가 json(Kaggle + Tufts) 빌드 + 검증
```

- `--build_tufts`
  - 기존 `kaggle_2222/ann`은 `ann_backup_{시각}`으로 자동 백업한다.
  - 변환 후 원본과 비교한 결과를 출력한다. `iou(raw,converted)` 평균이 약 0.99이고 `images_missing_in_converted`가 0이면 정상이다.
- `--build_json`
  - `xray_coco_33_seg_v2.json`을 만든다. 기존 `_v2.json`은 `_v2_backup_{시각}.json`으로 자동 백업한다.
  - 빌드 후 검증 결과(이미지 크기 불일치 0, GT 자기 자신 평가 AP 약 1.0)를 출력하고, GT 시각화 20장을 `outputs/xray_coco_json_vis/`에 저장한다.
- 두 옵션을 같이 주면 Tufts 변환을 먼저 하고 json을 빌드한다. 빌드가 끝나면 학습하지 않고 종료한다.

빌드가 끝나면 서버로 복사하고 `--eval`로 확인한다.

- `kaggle_2222/ann` 폴더와 `xray_coco_33_seg_v2.json`을 `/data1/jooyonglee/reverse_tomo/xray_panoramic/`에 복사한다.
- `main.py`는 `_v2.json`이 있으면 자동으로 그 파일을 쓰고, 없으면 경고를 띄운 뒤 기존 json을 쓴다.
- `--eval` 결과에서 segm AP가 0이 아닌 정상 범위인지, bbox의 area별 지표(large 등)가 `-1`이 아닌지 확인한다.

### 검증 · 점검 도구

| 목적 | 명령 / 함수 |
|---|---|
| 평가 json 검사: 이미지 크기 일치, area 비율, GT 자기 자신 평가(bbox/segm AP 약 1.0) | `verify_xray_coco_json(json, base_dir, vis_dir=None)` (`rfdetr/datasets/xraypanoramic.py`) |
| 평가 json GT를 원본 이미지에 그려 저장 | `visualize_xray_coco_json(json, base_dir, vis_dir, num_vis=20)` |
| 데이터셋별 치아 간 중첩 라벨 통계 + 중첩 큰 순 시각화 | `python -m rfdetr.datasets.xray_overlap_stats --num_samples 100` (`--datasets kaggle tufts own tufts_raw`) |
| Tufts 원본 vs 변환본 비교 | `python -m rfdetr.datasets.xray_overlap_stats --check_tufts_conversion [--ann_dir <폴더>]` |
| 추론 결과에서 치아 간 중첩 확인 (외곽선만 그림) | `python -m rfdetr.deploy.predict --test-path <폴더> --save-dir <폴더> --drawing-mode polygon [--polygon-thickness N]` |

### 주의사항

- **서버에도 `ann`을 복사해야 한다.** 서버 학습은 `/data1/.../kaggle_2222/ann`을 읽는다. json만 올리면 학습은 기존의 깎인 Tufts 라벨로 계속 진행된다.
- **`--build_tufts`는 `kaggle_2222/ann`을 새로 만든다.** 기존 폴더는 `ann_backup_{시각}`으로 자동 백업되니, 확인 후 필요 없으면 지운다. (예전 `dataloader.py`는 import만 해도 변환이 실행됐는데, 지금은 명시적으로 실행할 때만 동작한다.)
- **기존 체크포인트의 평가 수치가 달라진다.** 기존 체크포인트는 깎인 Tufts 마스크(이전 변환 코드, 면적 평균 -12%)로 학습됐고, 새 평가 GT는 중첩이 들어간 원본 크기다. Tufts val 이미지의 segm 수치가 그만큼 낮게 나올 수 있다. 새 라벨의 효과는 재학습해야 반영된다.
- **중첩 라벨 방식이 데이터셋마다 다르다.** 파노라마에서 겹쳐 보이는 인접 치아 영역을 양쪽 치아에 모두 라벨한 비율(인접 쌍 기준, 100장 표본)은 ① Kaggle 27.6%, ② Tufts 77%, ③ 자체 9.8%다. `rfdetr/deploy/predict.py`의 mask 병합은 겹친 픽셀을 FDI 번호가 큰 치아에 주는 방식(`np.max`)이라 중첩이 보이지 않는다. 확인하려면 `--drawing-mode polygon`을 쓴다.
- **유치 번호 중복이 남아 있다.** Tufts의 유치를 영구치 번호로 매핑(`T→29` 등)하기 때문에 혼합치열 이미지에서 같은 번호가 두 개 생긴다(100장 표본에서 40쌍). Kaggle 원본에도 같은 번호 중복 라벨이 일부 있다. GT 자기 자신 평가에서 AP는 1.0이지만, AR@maxDets=1이 약 0.977로 나오는 건 이 중복 때문이다(이미지·치아번호당 예측 1개만 인정).
- **③ 자체 데이터는 평가에 들어가지 않는다.** `xraypanoramic.py::build()`가 train일 때만 `coco_directories`를 넘긴다. ③도 평가하려면 train/val split을 추가해야 한다(미구현).
- `rfdetr/datasets/xray_overlap_stats.py`의 `own` 시각화 파일명에는 환자 이름이 들어간다. 외부로 공유할 때 주의한다.




##  xray파노라믹 pa / bw 이미지로 학습하기
~~~

python -m rfdetr.cli.main \
  --pretrain_weights outputs/fine_tune_pa_teeth_roi_padding_fixed/checkpoint_best_ema.pth \
  --xray_crop_mode periapical teeth_roi \
  --xray_crop_prob 0.4 0.4 \
  --batch_size 4 \
  --device cuda:5 \
  --output_dir outputs/fine_tune_pa_teeth_roi_padding_fixed
~~~


##  데이터셋으로 crop 모드로 evaluatation 별도 수행(natual-teeth)


~~~bash
# crop 모드 학습
python -m rfdetr.cli.main \
  --pretrain_weights outputs/fine_tune_pa_teeth_roi_padding_fixed/checkpoint_best_regular.pth \
  --xray_crop_mode periapical teeth_roi \
  --xray_crop_prob 0.5 0.5 \
  --batch_size 1 \
  --device cuda:5 \
  --eval \
  --eval_save \
  --eval_xray_crop

# natual teeth predict
$env:PYTHONPATH = "."
python rfdetr/deploy/predict_teeth.py --face-crop `
  --test-path E:/dataset/smile_design/flux2/faces `
  --save-dir E:/dataset/smile_design/flux2/faces `
  --pretrain_weights outputs/teeth/checkpoint_best_ema.pth `
  --input_width 256 --segmentation_crop_size 64 48 `
  --convert labelme

~~~

## 배포 추론

~~~powershell
### 배포 추론 & labelme 데이터 변환 & drawing이미지 저장
python -m rfdetr.deploy.predict `
  --pretrain-weights "outputs/pretrained/segmentation/xray_teeth_seg/peri_data_fusion_1106_ce/checkpoint_best_ema.pth" `
  --test-path "E:/temp/temp_xrays" `
  --save-dir "E:/temp/temp_xrays_outputs" `
  --convert labelme `
  --save-drawing `
  --drawing-mode polygon `
  --two-pass

#  base_test_path 기준으로 하위 폴더 구조를 유지하며 Labelme JSON + 오버레이(_vis) 동시 저장
python -m rfdetr.deploy.predict `
  --pretrain-weights "outputs/pretrained/segmentation/xray_teeth_seg/peri_data_fusion_1106_ce/checkpoint_best_ema.pth" `
  --base-test-path "<상위_루트_경로>" `
  --test-path "<상위_루트_경로/하위_추론대상_폴더>" `
  --save-dir "<결과_저장_루트_경로>" `
  --convert labelme


#  Labelme JSON은 원본(또는 --save-dir)에 저장하고, 오버레이 이미지는 별도 폴더에 하위 구조를 유지하며 모으고 싶을 때, min-rowolution으로 필터링 처ㅇ리
python -m rfdetr.deploy.predict `
  --pretrain-weights "outputs/pretrained/segmentation/xray_teeth_seg/peri_data_fusion_1106_ce/checkpoint_best_ema.pth" `
  --base-test-path "<상위_루트_경로>" `
  --test-path "<상위_루트_경로/하위_추론대상_폴더>" `
  --save-dir "<labelme_저장_루트_경로>" `
  --drawing-save-dir "<오버레이_이미지만_모을_루트_경로>" `
  --min-resol 1000 1000 ` 
  --convert labelme


# evaluation dataset 기반 처리.
python -m rfdetr.deploy.predict `
  --pretrain-weights "outputs/pretrained/segmentation/xray_teeth_seg/peri_data_fusion_1106_ce/checkpoint_best_ema.pth" `
  --test-file-list "docs/assets/imperfect_cases_full.json" `
  --base-test-path "/data1/jooyonglee/public/xrays" `
  --test-path "E:\dataset\public\xrays" `
  --save-dir "E:\dataset\public\xrays_pred_labelme" `
  --convert labelme


python -m rfdetr.deploy.predict `
  --pretrain-weights "outputs/pretrained/segmentation/xray_teeth_seg/peri_data_fusion_1106_ce/checkpoint_best_ema.pth" `
  --test-path `
  "E:/dataset/public/xrays/DC1000_dataset/org_train_dataset/images" `
  "E:/dataset/public/xrays/DentalOPG-1550 A Panoramic Dental X-Ray Image Data" `
  "E:/dataset/public/xrays/lokisilvres/dental-disease-panoramic-detection-dataset/versions/6/YOLO/YOLO/train/images" `
  "E:/dataset/public/xrays/oralxrays_9/train2017/train2017" `
  --base-test-path "E:/dataset/public/xrays" `
  --min-resol 1000 1000 `
  --max-num-per-directory 800 `
  --save-dir "E:/dataset/public/xrays_pred_labelme_500" `
  --convert labelme
~~~
