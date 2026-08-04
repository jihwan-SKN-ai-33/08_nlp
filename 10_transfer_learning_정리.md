# 10. Transfer Learning 정리

> 대상 노트북: `01_bert_overview.ipynb`, `02_bert_transfer_learning.ipynb`, `03_pipeline_nlp_tasks.ipynb`, `04_elmo_contextual_embedding.ipynb`
>
> 한 문장 요약: **문장을 토큰으로 바꾸고, 사전학습 모델이 문맥 벡터를 만든 뒤, 목적에 맞는 head를 연결하여 추론하거나 downstream 데이터로 학습한다.**

---

## 전체 설명

이 단원의 중심은 **문맥 임베딩과 전이학습**이다.

Word2Vec처럼 단어마다 하나의 고정 벡터를 저장하면, 같은 철자이지만 뜻이 다른 단어를 구분하기 어렵다. ELMo와 BERT는 주변 문맥을 반영하여 같은 단어도 문장마다 다른 벡터로 만든다. 그중 BERT는 대규모 말뭉치에서 먼저 언어 표현을 학습한 뒤, 감성 분류 같은 작은 downstream task에 재사용할 수 있다.

전체 흐름은 다음과 같다.

```text
입력 문장
  ↓ 토큰화
input_ids + attention_mask (+ token_type_ids)
  ↓ 사전학습 Encoder
토큰별 문맥 벡터 (B, T, H)
  ↓ task 전용 head
로짓(logits)
  ↓ 필요할 때 softmax / argmax
예측 결과
```

학습에서는 이 흐름 뒤에 `loss → backward → optimizer.step()`이 추가된다. 추론에서는 가중치를 바꾸지 않고 현재 모델로 결과만 계산한다.

| 노트북 | 핵심 질문 | 결론 |
|---|---|---|
| 01 BERT overview | BERT는 문장을 어떤 벡터로 바꾸는가? | WordPiece 입력을 양방향 Self-Attention으로 문맥화한다. |
| 02 BERT transfer learning | 사전학습 BERT를 분류에 어떻게 재사용하는가? | `[CLS]` 표현 위에 분류 head를 붙이고 label loss로 학습한다. |
| 03 pipeline | 사전학습 모델을 간단히 어떻게 추론에 사용하는가? | task·model·tokenizer의 계약을 맞추면 전처리부터 후처리까지 자동 연결된다. |
| 04 ELMo | BERT 이전에는 문맥 임베딩을 어떻게 만들었는가? | 문자 CNN과 양방향 LSTM의 여러 층을 가중합한다. |

---

## 핵심 설명

### 1. BERT: 양방향 문맥을 만드는 Encoder

BERT는 Transformer의 **Encoder만 쌓은 사전학습 언어 모델**이다. 각 토큰이 Self-Attention으로 문장의 왼쪽과 오른쪽 토큰을 함께 참고하므로 같은 토큰도 문맥에 따라 다른 벡터가 된다.

예시에서 두 문장의 `사과`는 같은 WordPiece ID로 시작한다.

- `나는 사과를 먹었다.`: 과일
- `그는 자신의 실수를 사과했다.`: 행동

하지만 BERT의 Encoder를 통과한 뒤에는 주변 단어가 섞이므로 서로 다른 문맥 벡터가 된다. 저장된 실행 결과에서 두 `사과` 벡터의 cosine similarity는 `0.5000`이었다. 이 값 자체가 성능 기준인 것은 아니며, **같은 토큰 ID라도 최종 벡터가 달라진다**는 구조를 확인하는 예시다.

#### BERT 입력

| 입력 | 뜻 |
|---|---|
| `input_ids` | WordPiece 토큰을 vocabulary ID로 바꾼 값 |
| `attention_mask` | 실제 토큰은 1, padding은 0으로 표시하여 `[PAD]`를 문맥 근거로 사용하지 않게 함 |
| `token_type_ids` | 문장 A와 문장 B를 구분하는 segment ID |

BERT의 최초 입력 벡터는 다음 세 임베딩의 합이다.

```text
token embedding + position embedding + token type embedding
```

`attention_mask`는 이 합에 들어가는 임베딩이 아니라, Attention 점수를 제어하는 정보다.

#### BERT 출력 shape

```text
last_hidden_state: (B, T, H)
```

- `B`: batch의 문장 수
- `T`: padding을 포함한 토큰 길이
- `H`: hidden size

`klue/bert-base`의 `H`는 768이고 vocabulary 크기 `V`는 32,000이다. 예제의 최종 은닉 상태는 `(2, 12, 768)`, `[CLS]` 위치만 고른 벡터는 `(2, 768)`이었다.

#### `[CLS]`의 정확한 의미

입력 전의 `[CLS]`는 단지 첫 위치의 특수 토큰이다. Encoder의 여러 층을 지나면서 다른 토큰을 참고하여 문맥이 반영된다. 그러나 BERT Encoder 출력만으로 긍정·부정 점수가 자동으로 생기는 것은 아니다. 문장 분류에 사용하려면 `[CLS]` 표현 위에 분류 head를 붙이고 정답 label로 학습해야 한다.

토큰 분류에서는 `[CLS]` 하나가 아니라 전체 `(B, T, H)` 표현을 사용한다.

### 2. MLM: BERT가 양방향 문맥을 배우는 목표

MLM(Masked Language Modeling)은 입력 일부를 `[MASK]`로 가린 뒤 원래 토큰을 맞히는 사전학습 목표다.

```text
서울은 대한민국의 [MASK]이다.
                 ↓
          위치별 vocabulary 로짓
```

MLM의 전체 출력 shape은 `(B, T, V)`다. 예제에서는 `(1, 9, 32000)`이었고, `[MASK]` 위치에서만 `(V,)` 로짓을 선택한 뒤 softmax와 `topk(5)`를 적용했다.

중요한 점은 BERT가 왼쪽에서 오른쪽으로 다음 문장을 생성하는 자동회귀 모델이 아니라는 것이다. `[MASK]`의 양쪽 문맥을 함께 이용해 가려진 토큰을 복원한다.

### 3. 전이학습: 사전학습 지식을 새 과제에 재사용하기

전이학습은 대규모 데이터에서 학습된 Encoder를 작은 downstream 데이터에 재사용하는 방법이다.

```text
사전학습 BERT Encoder + 새 classification head
                         ↓
                 감성 분류 로짓 (B, 2)
```

이 노트북은 BERT Encoder를 고정하고 새 분류 head만 5 epoch 학습하는 **head-only 전이학습**을 사용한다.

- 전체 parameter: `110,618,882`
- 학습 가능한 parameter: `1,538`
- 계산: classifier weight `768 × 2` + bias `2` = `1,538`

따라서 이 실습에서 `optimizer.step()`이 실제로 바꾸는 것은 BERT 전체가 아니라 새 classifier의 weight와 bias뿐이다.

#### parameter가 갱신되기 위한 조건

parameter가 실제로 업데이트되려면 다음 조건이 모두 필요하다.

1. `requires_grad=True`여야 한다.
2. 해당 parameter가 loss 계산 경로에 연결되어 gradient가 생겨야 한다.
3. optimizer에 포함되어 있고 `optimizer.step()`이 호출되어야 한다.

즉, parameter 자체가 학습 방향인 것은 아니다. `loss.backward()`가 각 parameter의 gradient를 계산하고, optimizer가 그 gradient를 이용해 parameter 값을 바꾼다.

### 4. Train, Validation, Test의 경계

| 데이터 | 목적 | `backward()` / `step()` |
|---|---|---|
| Train | parameter 학습 | 사용함 |
| Validation | epoch·모델·설정 선택, 일반화 상태 확인 | 사용하지 않음 |
| Test | 선택이 모두 끝난 모델의 최종 평가 | 마지막에 한 번만 사용 |

Train과 Validation에 같은 문장이 들어가면 데이터 누수다. Validation loss로 `backward()`하거나 Validation 결과를 보며 계속 설정을 맞추면 평가 기준이 오염된다.

학습 배치의 기본 순서는 다음과 같다.

```python
model.train()
optimizer.zero_grad()
logits = model(...).logits
loss = criterion(logits, labels)
loss.backward()
clip_grad_norm_(trainable_parameters, 1.0)
optimizer.step()
```

검증의 기본 순서는 다음과 같다.

```python
model.eval()
with torch.no_grad():
    logits = model(...).logits
    loss = criterion(logits, labels)
    predictions = logits.argmax(dim=-1)
```

`requires_grad=False`는 parameter 업데이트를 막지만 dropout을 자동으로 끄지는 않는다. 그래서 예제는 `model.train()` 뒤 고정된 Encoder에 다시 `model.base_model.eval()`을 호출해 Encoder dropout도 끈다.

### 5. Hugging Face `pipeline`: 추론 절차를 묶은 API

`pipeline()`은 다음 과정을 하나로 묶는다.

```text
문자열 → tokenizer → tensor → model forward → task별 후처리 → 읽기 쉬운 결과
```

`pipeline()`을 호출한다고 모델이 학습되거나 parameter가 바뀌지는 않는다. 이미 학습된 모델로 **추론**만 수행한다.

가장 중요한 것은 **task–model–tokenizer 계약**이다.

| task | 필요한 head | 대표 출력 |
|---|---|---|
| `fill-mask` | Masked LM head | `token_str`, `score`, `sequence` |
| `text-classification` | sequence classification head | `label`, `score` |
| `token-classification` | token classification head | 토큰별 `entity`, `score` 등 |

같은 BERT 계열이라도 학습 목적과 head가 다르면 임의로 바꿔 쓸 수 없다. 모델과 tokenizer는 같은 checkpoint로 맞춰야 vocabulary ID의 뜻이 일치한다.

`fill-mask`의 `score`는 그 `[MASK]` 위치에서 후보끼리 비교한 상대적인 softmax 값이다. 문장의 사실성이나 전체 품질을 보장하지 않는다.

### 6. ELMo: 문자 CNN + 양방향 LSTM + 층 가중합

ELMo는 다음 순서로 문맥 임베딩을 만든다.

```text
문자 ID
  ↓ Character CNN
문자 조합 기반 단어 벡터
  ↓ Forward LM + Backward LM
층별 양방향 문맥 벡터
  ↓ downstream task가 학습한 weighted sum
최종 ELMo 벡터
```

정방향 LM은 왼쪽 문맥으로 다음 토큰을 예측하고, 역방향 LM은 오른쪽 문맥으로 이전 토큰을 예측한다. **하나의 LSTM이 미래 정답을 미리 보는 것이 아니다.** 서로 독립적인 두 방향 모델의 출력을 원래의 같은 토큰 위치에서 결합한다.

ELMo의 층 가중합은 다음처럼 표현할 수 있다.

```text
ELMo_k = gamma × Σ_j (s_j × h_k,j)
```

- `h_k,j`: 토큰 `k`의 `j`번째 층 표현
- `s_j = softmax(layer_logits)_j`: 합이 1인 층별 가중치
- `gamma`: 최종 벡터 전체 크기를 조절하는 학습 parameter

이 노트북의 각 층 shape은 `(2, 7, 32)`다. 문자층에서 같은 철자의 두 `은행`은 완전히 같은 벡터여서 cosine similarity가 `1.0000`이었다. 문맥층을 섞은 뒤에는 `0.9684`로 달라졌다. 두 문장뿐인 초소형 예제이므로 값의 크기를 모델 품질로 해석하면 안 된다.

BiLM 학습에는 `layer_logits`와 `gamma`를 사용하지 않았고 optimizer에서도 제외했다. 따라서 두 parameter의 gradient는 `None`, 층 가중치는 `[1/3, 1/3, 1/3]`, `gamma`는 `1.0`으로 유지됐다. 실제 ELMo에서는 사전학습 BiLM을 고정한 후 **downstream task loss**가 이 층 가중치와 `gamma`를 학습한다.

---

## 디테일 설명

### 1. 실제 BERT 토큰화 결과 읽기

첫 문장은 다음과 같이 WordPiece로 분리됐다.

```text
[CLS], 나, ##는, 사과, ##를, 먹, ##었, ##다, ., [SEP], [PAD], [PAD]
```

두 번째 문장은 길이가 12라 padding이 없고, 첫 번째 문장은 길이를 맞추기 위해 `[PAD]` 두 개가 추가됐다.

```text
attention_mask[0] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
attention_mask[1] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
```

`##`는 앞 토큰에 이어 붙는 subword라는 표시다. 문자열을 복원할 때는 tokenizer의 decode 기능을 사용하는 것이 안전하다.

### 2. 분류 Dataset과 shape

예제 설정은 다음과 같다.

- 모델: `klue/bert-base`
- Train 12문장, Validation 4문장
- label: 부정 `0`, 긍정 `1`
- `MAX_LENGTH=32`
- `BATCH_SIZE=4`

한 batch의 shape은 다음과 같다.

| 항목 | shape | 의미 |
|---|---:|---|
| `input_ids` | `(4, 32)` | 토큰 ID |
| `token_type_ids` | `(4, 32)` | 문장 segment 구분 |
| `attention_mask` | `(4, 32)` | 실제 토큰과 padding 구분 |
| `labels` | `(4,)` | 각 문장의 정수 class ID |
| `logits` | `(4, 2)` | 각 문장의 부정·긍정 원점수 |

`CrossEntropyLoss`에는 softmax를 거치지 않은 raw logits와 `(B,)` 모양의 정수 label을 전달한다. 이 loss가 내부적으로 log-softmax에 해당하는 계산을 포함하므로 학습 전에 별도로 softmax를 적용하지 않는다.

### 3. 저장된 학습 결과를 해석하는 법

저장된 실행에서는 Validation loss가 `0.7754 → 0.3353`, accuracy가 `0.25 → 1.00`으로 변했다. 하지만 Validation 예제가 4개뿐이므로 한 문장의 정답 여부가 accuracy `0.25`를 바꾼다. 따라서 이 숫자는 모델의 일반 성능 증거가 아니라 코드 경로가 연결되었는지 확인하는 관찰값이다.

새 문장에 대한 softmax 결과도 두 class 로짓의 상대값일 뿐이다. 특히 작은 데이터로 head만 학습한 모델에서는 이를 실제 신뢰도나 배포 기준으로 사용하면 안 된다.

### 4. Head-only 학습과 전체 fine-tuning 비교

| 구분 | Head-only | Full fine-tuning |
|---|---|---|
| 갱신 대상 | 새 task head만 | Encoder와 head 전체 |
| 속도·메모리 | 상대적으로 작음 | 상대적으로 큼 |
| 표현 변화 | 사전학습 표현 고정 | downstream task에 맞게 표현도 조정 |
| 작은 CPU 실습 | 적합 | 느릴 수 있음 |
| 일반적인 learning rate | head에는 비교적 크게 설정 가능 | Encoder에는 보통 더 작게 설정 |

Head-only는 넓은 의미의 전이학습이지만, BERT 전체를 미세조정하는 fine-tuning과는 구분해야 한다.

### 5. 모델 로딩 경고 읽기

`klue/bert-base`를 task 전용 클래스로 불러오면 다음 메시지가 나타날 수 있다.

- `UNEXPECTED`: 현재 task 클래스에서 사용하지 않는 기존 head가 제외됨
- `MISSING`: 현재 task에 필요한 새 head parameter가 checkpoint에 없어 새로 초기화됨

예를 들어 `AutoModelForSequenceClassification`의 `classifier.weight`, `classifier.bias`가 `MISSING`인 것은 새 분류 head를 지금부터 학습해야 한다는 뜻이다. 의도한 architecture가 다를 때는 정상일 수 있지만, 동일한 architecture를 완전히 복원하려던 상황이라면 checkpoint 불일치를 의심해야 한다.

### 6. ELMo의 target shift

정방향 마지막 state의 위치 `t`는 `t+1` 토큰을 맞힌다.

```text
forward state:  [0, 1, 2, 3, 4, 5]
target token:   [1, 2, 3, 4, 5, 6]
```

역방향 state의 위치 `t`는 `t-1` 토큰을 맞힌다.

```text
backward state: [1, 2, 3, 4, 5, 6]
target token:   [0, 1, 2, 3, 4, 5]
```

이 shift가 있어야 예측 대상 토큰을 입력 문맥으로 미리 보지 않는다. 예제 BiLM loss가 `4.4285 → 0.2626`으로 감소했지만, 두 문장을 반복 학습한 결과이므로 일반화 성능으로 보지 않는다.

### 7. Word2Vec, ELMo, BERT 비교

| 구분 | Word2Vec | ELMo | BERT |
|---|---|---|---|
| 기본 단위 | 단어 | 문자로 만든 단어 | WordPiece |
| 문맥별 벡터 변화 | 없음 | 있음 | 있음 |
| 문맥화 구조 | 없음 | 양방향 LSTM | 양방향 Transformer Encoder |
| 양방향 학습 | 해당 없음 | 정·역방향 LM을 별도 학습 | MLM으로 좌우 문맥을 함께 사용 |
| downstream 사용 | 정적 embedding 입력 | 보통 BiLM을 고정하고 층 혼합 학습 | Encoder 일부/전체와 head를 fine-tuning 가능 |
| 계산 특성 | 단순함 | 순차 처리라 병렬화가 어려움 | Self-Attention으로 병렬 처리에 유리 |

---

## 꼭 외워야 할 거

1. **BERT는 Transformer Encoder 기반의 양방향 문맥 모델이다.**
2. **같은 토큰 ID라도 문맥이 다르면 최종 hidden vector가 달라진다.**
3. BERT 입력의 핵심은 `input_ids`, `attention_mask`, 필요 시 `token_type_ids`다.
4. 모델과 tokenizer는 같은 checkpoint를 사용해야 한다.
5. 최종 token hidden state의 shape은 `(B, T, H)`다.
6. MLM 로짓의 shape은 `(B, T, V)`다.
7. `[CLS]`가 입력 순간부터 문장 의미를 완성해 가진 것은 아니다.
8. 분류하려면 Encoder 출력에 task head를 붙이고 label loss로 학습해야 한다.
9. `CrossEntropyLoss`에는 raw logits와 정수 label을 넣는다.
10. 학습 순서는 `zero_grad → forward → loss → backward → step`이다.
11. Validation에서는 `model.eval()`, `torch.no_grad()`를 사용하고 parameter를 갱신하지 않는다.
12. `requires_grad=False`와 `model.eval()`은 역할이 다르다. 전자는 gradient, 후자는 dropout·BatchNorm 동작을 제어한다.
13. `pipeline()`은 기본적으로 추론 도구이며 호출만으로 학습되지 않는다.
14. task에 맞는 model head가 필요하다.
15. ELMo는 문자 CNN, 정·역방향 LSTM, 층 가중합으로 문맥 벡터를 만든다.
16. parameter 업데이트에는 `requires_grad`, loss와의 연결, optimizer 포함이 모두 필요하다.

### 초압축 암기 문장

```text
BERT: WordPiece → 양방향 Encoder → 문맥 벡터 → task head
학습: zero_grad → forward → loss → backward → step
검증: eval → no_grad → metric, step 없음
ELMo: 문자 CNN → 정·역방향 LSTM → 층 가중합
pipeline: task와 head를 맞춘 간편 추론 API
```

---

## 외우면 좋을 거

- `[CLS]`: 첫 위치, 문장 단위 task에서 주로 사용
- `[SEP]`: 문장 경계
- `[PAD]`: batch 길이 정렬
- `[MASK]`: MLM의 가림 토큰
- `device=-1`: Hugging Face pipeline에서 CPU 사용
- `argmax`: 가장 큰 로짓의 class 선택
- `softmax`: 로짓을 합이 1인 상대값으로 변환
- cosine similarity: 두 벡터 방향의 유사도. 값 하나만으로 의미 품질을 단정할 수 없음
- `klue/bert-base` 실습값: hidden size 768, vocabulary 32,000
- 현재 분류 실습값: `MAX_LENGTH=32`, batch 4, class 2개
- `1,538 = 768×2+2`: 현재 이진 분류 head의 parameter 수
- ELMo의 `softmax(layer_logits)`: 층별 가중치의 합을 1로 만듦
- ELMo의 `gamma`: 최종 문맥 벡터의 전체 scale 조절
- 작은 데이터의 loss 감소는 코드 학습 여부는 보여 주지만 실제 일반화 성능을 보장하지 않음

위 숫자들은 모델과 실습 설정에 종속된다. 개념과 shape 규칙을 우선 외우고 숫자는 예제 확인용으로 기억한다.

---

## 읽어보면 좋을 거

### 1. Softmax 점수와 신뢰도는 다르다

softmax는 현재 후보 로짓을 정규화할 뿐, 모델이 현실에서 맞을 확률을 자동으로 보장하지 않는다. 실제 서비스에서는 별도 Test set, calibration, class별 precision·recall, threshold 검토가 필요하다.

### 2. Accuracy만으로 부족한 경우

class 불균형이 크면 모두 다수 class로 예측해도 accuracy가 높을 수 있다. 이때 precision, recall, F1-score와 confusion matrix를 함께 확인해야 한다.

### 3. Padding 전략

`padding="max_length"`는 항상 고정 길이 tensor를 만들어 이해하기 쉽지만 불필요한 계산이 늘 수 있다. 실제 학습에서는 batch 안의 최장 길이에 맞추는 dynamic padding과 `DataCollatorWithPadding`을 사용할 수 있다.

### 4. Fine-tuning 시 주의점

전체 Encoder를 학습할 때는 작은 learning rate, Validation 기반 early stopping, gradient clipping, seed 관리, 데이터 중복 검사가 중요하다. 데이터가 작으면 epoch를 무작정 늘릴수록 과적합될 수 있다.

### 5. ELMo와 BERT의 역사적 연결

두 모델 모두 정적 임베딩의 한계를 넘어 문맥별 벡터를 만든다. ELMo는 LSTM 두 방향을 따로 계산하고 층을 섞는 방식이고, BERT는 Transformer Encoder와 MLM으로 모든 위치의 문맥을 통합한다. 이 차이를 이해하면 문맥 임베딩 발전 흐름이 선명해진다.

---

## 공부 순서, 방법

### 1단계: 큰 흐름을 말로 설명하기

먼저 다음 문장을 보지 않고 말할 수 있게 한다.

> 문장을 tokenizer가 ID로 바꾸고, 사전학습 Encoder가 문맥 벡터를 만들며, task head가 목적에 맞는 로짓으로 바꾼다. 학습일 때만 loss와 gradient로 parameter를 갱신한다.

### 2단계: `01_bert_overview`로 shape 추적하기

코드를 실행하면서 각 지점의 shape을 직접 적는다.

```text
input_ids             (B, T)
last_hidden_state      (B, T, H)
CLS vector             (B, H)
MLM logits             (B, T, V)
MASK position logits   (V,)
```

그다음 두 `사과`가 같은 input ID인데 왜 final vector는 다른지 설명한다.

### 3단계: `02_bert_transfer_learning`에서 경계 표시하기

코드에 다음 세 구역을 눈으로 구분한다.

1. 데이터 준비와 Train/Validation 분리
2. 학습 가능한 parameter 선택
3. Train loop와 Validation loop

특히 `backward()`와 `optimizer.step()`이 어느 loop에만 있는지 확인한다. `classifier`를 고정해 보거나 Encoder를 풀어 보면서 `trainable parameters`가 어떻게 달라지는지 비교하면 parameter 개념이 확실해진다.

### 4단계: `03_pipeline_nlp_tasks`로 계약 연습하기

새 pipeline을 만들기 전에 다음 네 가지를 적는다.

```text
task / 필요한 head / 입력 형식 / 출력 key
```

그 후 모델 카드에서 언어와 fine-tuning 목적을 확인한다. pipeline 결과의 `score`를 사실성 점수라고 부르지 않는 연습도 중요하다.

### 5단계: `04_elmo_contextual_embedding`으로 발전 과정 비교하기

ELMo의 정방향 target과 역방향 target을 종이에 한 칸씩 shift해 본다. 이어서 `layer_logits`와 `gamma`가 왜 `grad=None`인지 parameter 업데이트의 세 조건으로 설명한다.

### 6단계: 스스로 답해 볼 확인 문제

1. `[CLS]` 벡터가 입력 직후부터 문장 요약 벡터라고 할 수 없는 이유는?
2. `attention_mask`와 token embedding의 역할 차이는?
3. head-only 학습에서 BERT Encoder parameter가 바뀌지 않는 이유는?
4. `requires_grad=False`인데도 `eval()`이 따로 필요한 이유는?
5. Validation loop에 `optimizer.step()`을 넣으면 안 되는 이유는?
6. `pipeline("fill-mask")`에 sequence classification 모델을 넣으면 안 되는 이유는?
7. ELMo에서 정방향과 역방향 target을 shift하는 이유는?
8. `layer_logits`가 optimizer에 들어 있어도 loss에 연결되지 않았다면 왜 학습되지 않는가?

### 7단계: 최종 복습

마지막에는 코드를 외우기보다 아래 세 가지를 빈 종이에 재현한다.

- BERT 입력부터 분류 결과까지의 흐름
- Train과 Validation의 차이
- Word2Vec, ELMo, BERT의 차이

이 세 가지를 shape과 함께 설명할 수 있으면 이 단원의 핵심을 이해한 것이다.
