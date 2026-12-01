> 초기 작업 계획 스크래치 노트. 진행 결과·최종 결론은 [docs/eval_20261130.md](eval_20261130.md) 참고
> (9.10 종합 결론 및 배포 추천 — E1 모델 채택, `outputs/pretrained/segmentation/xray_teeth_seg/peri_data_fusion_1130_E1_pair15`).

  rfdetr/cli/main.py

데이터셋 교체

  rfdetr/cli/main.py 280~291 ---->
/data1/jooyonglee/reverse_tomo/xray_panoramic/cbct_ios_seoul_univ_public/  파일 업로드 .





 학습 코드에 하드코딩 부분 이 경로로 대체해주고 285~291 line..                 '/data1/jooyonglee/reverse_tomo/xray_panoramic/xray_teeth_seg_kaggle/Teeth Segmentation JSON/d2/',
                '/data1/jooyonglee/reverse_tomo/xray_panoramic/kaggle_2222/',
                # '/data1/jooyonglee/reverse_tomo/xray_panoramic/kaggle_2222/' 그 외 데이터는 그대로 사용해도 되고, 


1. fine-tunning
기존 best모델에서 fine-tunning
기존 best모델에서 fine-tunning해서 모델 개선해보자.(seoul & cbct_ios... public 이렇게 좀 갱신된다.)  // 기존 best모델은 docs/performance.md 문서 참고하면된다. outputs/pretrained/segmentation/xray_teeth_seg/peri_data_fusion_1106_ce 이게 best모델이지 싶은데. 이걸 기반으호 학습하되


2. scrach 학습!!??




# 개선해야될 사항

* 치아 overlap 영역이 너무 과하게 잡히는 경향이 있음
* 치아 중첩 영역은 필연적으로 발생하지만, 좀 ㅎ과하게 추론되는/학습 경향이 있음
* 이러한 부분에 대해서 개선해보자. 







