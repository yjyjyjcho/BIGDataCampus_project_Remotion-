<div align="center">

# ReEmotion — 감성 기반 카페 추천

**인스타그램 게시글의 감정을 읽어 카페 평점을 만들고, 협업 필터링과 콘텐츠 기반 추천을 결합한 하이브리드 추천 시스템**

한국데이터산업진흥원 데이터 청년 캠퍼스 수료 프로젝트 · Team of Senti한BERT · 2020

![Python](https://img.shields.io/badge/Python-306998?style=flat-square&logo=python&logoColor=white)
![KoBERT](https://img.shields.io/badge/KoBERT-17335D?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Selenium](https://img.shields.io/badge/Selenium-43B02A?style=flat-square&logo=selenium&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

</div>

## Overview

*"과거된 감정은 기억을 지나 추억이 된다."* — 어두웠던 기억도 좋았던 기억도 언젠가 다시 돌아가고 싶어 합니다. 그 장소를 다시 찾아주는 카페 추천, **ReEmotion**.

부산 서면 2번가 일대 카페를 대상으로, 인스타그램 게시글에 담긴 사람들의 감정을 감성 분석으로 점수화해 **카페별 평점(rating)** 을 만들고, 그 평점으로 협업 필터링과 콘텐츠 기반 추천을 결합했습니다. 별점이 없는 SNS 데이터만으로 개인화 추천이 가능한지를 확인한 프로젝트입니다.

## Pipeline

```mermaid
flowchart TD
    A["네이버 지도 크롤링<br/>Selenium + BeautifulSoup"] --> C["카페 후보 데이터<br/>이름·카테고리·좌표·메뉴·해시태그"]
    B["인스타그램 게시글 수집"] --> D["KoBERT 감성 분류<br/>happy·sad·angry·surprised"]
    D --> E["감성 점수 → 카페 rating table<br/>긍·부정 불균형 샘플링"]
    C --> F["콘텐츠 기반 CBF<br/>메뉴·카테고리 CountVectorizer + cosine"]
    E --> G["행렬분해 협업 필터링<br/>MF (SGD)"]
    F --> H["가중 결합 하이브리드<br/>CBF 7 : CF 3"]
    G --> H
    H --> I["Top-10 카페 추천"]
```

## Key Files

| 파일 | 역할 |
| --- | --- |
| `데청캠플젝_크롤링API사용.ipynb` | 네이버 지도 주변 카페 목록·상세 정보를 Selenium/BeautifulSoup으로 수집 |
| `긍부정 분포 확인 및 샘플링.ipynb`, `smote 처리2.ipynb` | 감성 라벨 분포 확인과 SMOTE 기반 불균형 처리 |
| `추천시스템_df 제작.ipynb` | 크롤링·감성 데이터를 콘텐츠 테이블과 rating 테이블로 정리 |
| `행렬분해 협업필터링.ipynb` | MF(SGD) 잠재요인 협업 필터링 — 학습 로그의 RMSE 감소 확인 |
| `아이템 기반 인접 이웃 협업 필터링 실습.ipynb`, `추천시스템 패키지 surprise.ipynb` | 아이템 기반 CF, Surprise 패키지(SVD 등) 비교 실습 |
| `컨텐츠기반형.ipynb`, `플젝작업추천.ipynb` | 메뉴·카테고리 기반 CBF와 가중 평점(weighted vote) 보정 |
| `최종추천모델링_완성.ipynb`, `추천마무리코드 실험.ipynb`, `플젝마무리.ipynb` | CF + CBF를 합친 최종 추천 코드 |
| `final_code.py` | 감성 점수 입력 → CF 리스트 + CBF 리스트 → 가중 결합 → 최종 추천까지 한 번에 실행하는 스크립트 |
| `플젝visualization.ipynb` | 카테고리·감성 분포, 카페 분포 시각화 |

## Hybrid Scoring

`final_code.py`의 최종 점수식 — 콘텐츠 기반 점수와 협업 필터링 예측 평점에 가중치를 주어 합산합니다.

```python
final_score = weighted_vote * 7 + pred_score * 3   # CBF 7 : CF 3
```

- **CBF**: 메뉴 문자열을 `CountVectorizer(ngram 1~2)`로 벡터화 → cosine 유사도 → 유사 카페 후보 중 `weighted_vote`(베이지안 평균) 순 정렬
- **CF**: 사용자 × 카페 rating 행렬을 MF(SGD, K=50, learning rate 0.01, L2 0.01)로 분해 → 아직 가지 않은 카페의 예측 평점 `pred_score` 순 정렬
- 감성 점수 입력값과 가장 가까운 rating 셀의 사용자를 찾아(`app_sent`) 그 사용자의 취향을 추천에 사용

## Results

프로젝트 포트폴리오 자료 기준:

- BERT 감성 분류 Test accuracy **89.7% · 93.25%** (실험 설정 두 가지)
- 인스타그램 리뷰 기반 감성 예측을 카카오 리뷰와 비교했을 때 맨해튼 유사도 **93.88%**, 인스타 데이터 예측 정확도 **81.79%**
- 학습 데이터: 카카오 음식점·카페 리뷰 약 15만 건(BERT 감성 분류 학습), 인스타그램 게시글 약 6만 건(서면 2번가 카페)

## Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` (CountVectorizer, cosine_similarity, mean_squared_error) · `Surprise` · `KoBERT` · `Selenium` · `BeautifulSoup` · `matplotlib` · `seaborn`

## Note

크롤링 원본 데이터(`rawdata.csv`, `df_contents.csv`, `df_ratings_senti.csv` 등)와 학습된 감성 분류 모델 가중치는 저장소에 포함하지 않았습니다. 노트북은 해당 파일이 준비된 환경에서 실행됩니다.

## Link

- [프로젝트 포트폴리오 (PDF)](https://github.com/yjyjyjcho/BIGDataCampus_project_Remotion-/files/5660502/_._._.pdf)
