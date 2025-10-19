# CTR 예측 대회 완전 가이드

## 📊 1. 데이터 이해 및 탐색(EDA)

CTR 예측 문제의 핵심: **대용량, 희소, 불균형 데이터**

### 기본 분포 확인

#### Target 분포 (`clicked`)

- 클릭 비율이 보통 **1~5% 수준**으로 매우 불균형
- 모델 학습 시 class imbalance 처리 필요

#### 범주형 피처 분포

- `gender`, `age_group`: 사용자 demographic feature
- `inventory_id`: 광고 지면(슬롯/채널) ID → 높은 cardinality 예상
- `l_feat_14`: Ads set, 광고를 구분하는 핵심 피처

#### 시간 피처

- `day_of_week`, `hour`, `seq`: 주기성 및 시간대별 클릭률 차이 확인

#### History 피처 (`history_a_*`)

- 과거 인기 지표
- **CTR 예측에서 가장 강력한 베이스라인 피처 후보**

### 데이터 스케일

- **Train**: 10,704,179 rows (약 1천만 건) → 메모리 관리 전략 필요
- **Test**: 1,527,298 rows → 평가 시 연산 최적화 필요
- **컬럼**: 약 118개 → 다양한 feature group 존재

---

## 🔧 2. 데이터 전처리 전략

### 범주형 인코딩

#### 고카디널리티 피처 (`inventory_id`, `l_feat_14` 등)

- Target encoding
- Frequency encoding
- Embedding 방식 검토

#### 저카디널리티 피처 (`gender`, `age_group`, `day_of_week`, `hour`)

- One-hot encoding
- Ordinal encoding

### 결측치 처리

- `feat_*`, `history_*` 계열 결측 확인
- 단순 대체 대신 **Indicator column 추가** 전략 고려

### Feature Engineering

#### 시간 기반

- `hour` → 출퇴근 시간대, 심야 여부, 주말 여부

#### Interaction Features

- `user demographic × ad set`
- `inventory_id × time`

#### Sequence Feature (`seq`)

- 최근 행동량 proxy → normalization 필요

#### History Features (`history_a_*`)

- CTR smoothing (Bayesian smoothing) 적용

---

## 🤖 3. 모델링 전략

### Baseline: 트리 기반 모델

**LightGBM / XGBoost / CatBoost**

- 대규모 CTR 예측 경진대회 표준
- 빠른 학습 및 Feature importance 해석 용이

### 고도화: Neural CTR Models

**모델 옵션**

- Wide & Deep
- DeepFM
- DCN (Deep & Cross Network)
- DIN (Deep Interest Network)
- Transformer 기반 모델

**장점**

- `seq`, `l_feat_14`, `history_a_*` 시퀀스/인기도 특성 효과적 반영
- Embedding으로 고카디널리티 피처 효율적 처리

---

## 📈 4. 학습 및 평가 전략

### Train/Validation Split

- **시간적 split** 권장 (마지막 1주 → Validation)
- Random split은 leakage 위험

### 평가 지표

- 제출 형식: **확률값 (0~1)**
- 평가 지표: **LogLoss / AUC**

### Class Imbalance 대응

- **Weighting**: Positive class 가중치 부여
- **Sampling**: Undersampling negative / Oversampling positive
- **Focal Loss** (딥러닝)

---

## ⚡ 5. 효율성 고려사항

### 메모리 관리

- **10M rows × 118 features** → 메모리 최적화 중요
- **Polars / Dask / PySpark** 활용

### 연산 최적화

- GPU 기반 모델링 (XGBoost GPU / PyTorch Lightning)
- Feature caching 전략
- MLflow로 reproducibility 확보

---

## 🗓️ 6. 프로젝트 로드맵

### 1주차: 데이터 탐색 (EDA)

- Target 분포, feature cardinality, null ratio 확인

### 2주차: Baseline 구축

- LightGBM/XGBoost 모델
- 기본 Feature Engineering (history CTR smoothing, 시간 feature)

### 3~4주차: Feature Engineering

- User-Ad interaction feature
- Embedding 적용 (고카디널리티 처리)
- Sequence feature 가공

### 5~6주차: 고도화 모델링

- DeepFM / DIN / Transformer 기반 CTR 모델
- PyTorch / TensorFlow 구현

### 7주차: 최적화 & 검증

- Hyperparameter tuning (Optuna)
- Time-based validation

### 8주차: 최종 제출

- Ensemble (LightGBM + Neural CTR)
- Calibration (Platt scaling / isotonic regression)

---

## 🔑 실전 접근 전략

### 1단계: 빠른 EDA (1~2일)

- **Target(`clicked`) 비율** 확인 → 불균형 정도 파악
- **고카디널리티 피처** (`inventory_id`, `l_feat_14`) cardinality 확인
- **결측치 분포**: `feat_*`, `history_a_*` 계열 체크
- **시간적 패턴**: `hour`, `day_of_week` 별 CTR 시각화

### 2단계: 빠른 Baseline (3~5일)

- **LightGBM / CatBoost**로 첫 제출
- Feature Engineering 최소화
- Public leaderboard 위치 확인

### 3단계: Feature Engineering (핵심)

#### 시간 기반 특징

- `hour` → Peak time vs. off-peak
- `day_of_week` → 주말/평일 플래그

#### History 인기도 Smoothing

- 카테고리별 CTR 계산
- Target leakage 방지: train fold 내에서만 계산

#### Interaction Features

- `user_demographic × ad_set`
- `inventory_id × hour`

#### 빈도 인코딩

- 고카디널리티 피처 적용

### 4단계: 모델 고도화

#### 앙상블 전략

- LightGBM + CatBoost + XGBoost stacking
- Averaging 또는 Logistic Regression meta-model

#### 딥러닝 CTR 모델 (선택적)

- Wide&Deep / DeepFM / DIN
- PyTorch Lightning + Embedding
- Sequence feature(`seq`) 활용

### 5단계: Validation 전략

- **시간 기반 validation** (마지막 N일 → 검증셋)
- TimeSeries split 활용
- Public LB와 local CV 격차 최소화

### 6단계: 점수 극대화

- **Hyperparameter Tuning**: Optuna / Hyperopt
- **앙상블**: 다양한 seed / 모델 평균
- **Calibrated probabilities**: LogLoss 개선

---

## 🚀 권장 실행 플랜

|주차|작업 내용|
|---|---|
|**1주차**|EDA + Baseline (LightGBM) + 첫 제출|
|**2~3주차**|Feature Engineering → Target Encoding / CTR history smoothing|
|**4주차**|앙상블 + 딥러닝 시도 → 최종 점수 극대화|

---

## 📌 핵심 성공 요인

1. **빠른 Baseline 구축** → 제출 감각 익히기
2. **Feature Engineering이 성패 좌우** (`history_a_*`, `time`, `ad set` 특히 중요)
3. **앙상블 전략**으로 안정성 확보
4. **트리 모델 + Feature Engineering** 조합이 데이콘 상위권 핵심 전략

> 💡 **데이콘 팁**: 복잡한 딥러닝보다는 트리 기반 모델 + 좋은 Feature Engineering이 실제 상위권에서 더 효과적!