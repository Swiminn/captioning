# News Image Captioning with Proper Nouns

이 프로젝트는 뉴스 이미지에 대해 고유명사(Named Entities)가 포함된 정확하고 풍부한 캡션을 생성하는 것을 목표로 합니다. BLIP2 모델을 사용하여 이미지의 시각적 정보를 추출하고, 이를 뉴스 기사 본문과 함께 LLaMA 3 모델에 입력하여 최종 캡션을 생성합니다.

## 📌 프로젝트 개요

뉴스 이미지는 기사의 맥락(Context)을 이해해야만 정확한 설명이 가능합니다. 단순한 이미지 캡셔닝 모델은 "사람들이 회의를 하고 있다" 정도의 설명만 가능하지만, 이 프로젝트는 뉴스 기사 내용을 활용하여 "바이든 대통령이 백악관에서 회의를 주재하고 있다"와 같이 구체적인 고유명사가 포함된 캡션을 생성합니다.

### 🚀 파이프라인 (Pipeline)
1. **Image Captioning (BLIP2):** 입력 이미지에 대해 BLIP2 모델을 사용하여 기초적인 시각적 묘사가 담긴 캡션을 생성합니다.
2. **Context Integration (LLaMA 3):** 
    - BLIP2가 생성한 캡션
    - Visual News 데이터셋의 뉴스 기사 본문
    - Few-shot 프롬프트 예시
    위 정보들을 LLaMA 3 (Meta-Llama-3.1-70B-Instruct)에 입력하여, 뉴스 문맥에 맞고 고유명사가 포함된 최종 캡션을 생성합니다.

## 📂 프로젝트 구조

```
captioning/
├── app/                    # 애플리케이션 관련 소스 코드
├── lavis/                  # LAVIS 라이브러리 (BLIP2 등 모델 관련)
├── prompt/
│   └── prompts.json        # LLaMA 모델에 입력될 프롬프트 템플릿 및 예시
├── gen_llama.py            # LLaMA 3를 활용한 캡션 생성 스크립트
├── eval_bleu.py            # 생성된 캡션 평가 스크립트
├── run_captioning.sh       # 캡션 생성 실행 쉘 스크립트
├── requirements.txt        # 필요 라이브러리 목록
└── README.md               # 프로젝트 설명 파일
```

## 🛠️ 설치 및 환경 설정

이 프로젝트는 Python 환경에서 실행됩니다. 필요한 라이브러리를 설치하려면 아래 명령어를 실행하세요.

```bash
pip install -r requirements.txt
```

## 💻 실행 방법

### 1. 캡션 생성 (Caption Generation)

`run_captioning.sh` 스크립트를 실행하여 캡션을 생성할 수 있습니다. 이 스크립트는 내부적으로 `gen_llama.py`를 호출합니다.

```bash
bash run_captioning.sh
```

또는 직접 Python 스크립트를 실행할 수도 있습니다:

```bash
python gen_llama.py \
    --input_data_file ./data_val_cleaned.json \
    --blip_captions_file ./lavis/output/BLIP2/Caption_visual_news_opt2.7b/20250910021/result/test_epochbest.json \
    --prompt_file ./prompt/prompts.json \
    --output_file ./output/llama3_generated_captions.json
```

**인자 설명:**
- `--input_data_file`: 검증 데이터셋 메타데이터 파일 경로 (`data_val_cleaned.json`)
- `--blip_captions_file`: BLIP2로 미리 생성된 캡션 결과 파일 경로
- `--prompt_file`: 프롬프트 템플릿 및 Few-shot 예제가 담긴 JSON 파일 경로
- `--output_file`: 최종 생성된 캡션을 저장할 JSON 파일 경로

### 2. 평가 (Evaluation)

생성된 캡션의 성능을 평가하려면 `eval_bleu.py`를 실행합니다. COCO Caption Evaluation 도구를 사용하여 BLEU 점수 등을 계산합니다.

```bash
python eval_bleu.py
```

*참고: 평가 스크립트 내의 `results_file` 및 `annotation_file` 경로를 실제 파일 위치에 맞게 수정해야 할 수 있습니다.*

## 📝 모델 정보

- **Image Captioning Model:** BLIP2 (Bootstrapping Language-Image Pre-training)
- **Language Model:** Meta-Llama-3.1-70B-Instruct-AWQ-INT4 (Quantized version for efficiency)
- **Dataset:** Visual News Dataset

## ⚠️ 주의사항

- LLaMA 3 70B 모델을 구동하기 위해서는 충분한 GPU 메모리가 필요합니다.
- 뉴스 기사 텍스트 파일의 경로는 `gen_llama.py` 내부의 `article_base_path` 변수에서 설정됩니다. 실행 환경에 맞게 경로를 확인해주세요.
