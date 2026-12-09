# 3. 분류기에서 언어 모델로

iris 분류기와 언어 모델은 구조적으로 거의 같습니다. **"입력을 보고 K개 클래스 중 하나를 고르는 분류기"** 라는 점은 동일하고, 다음 세 가지만 다릅니다.

1. 클래스가 꽃 3종이 아니라 **어휘(vocabulary) V개**입니다.
2. 입력이 실수 벡터가 아니라 **이전 토큰들**이라서, 숫자로 바꾸는 **임베딩**이 필요합니다.
3. 정답 레이블을 사람이 붙이지 않습니다. **텍스트 자체가 정답**(다음 글자)입니다. 이를 자기지도학습이라고 합니다.

---

## 3.1 Softmax와 Cross-Entropy

출력층의 원시 점수(logit) $z \in \mathbb{R}^V$를 확률로 바꿉니다.

$$
p_i = \mathrm{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

정답 클래스 $y$의 음의 로그 확률이 손실입니다.

$$
L = -\log p_y
$$

**기울기 유도**: $\dfrac{\partial p_y}{\partial z_i} = p_y(\mathbb{1}[i=y] - p_i)$이므로

$$
\frac{\partial L}{\partial z_i} = -\frac{1}{p_y}\, p_y(\mathbb{1}[i=y]-p_i) = p_i - \mathbb{1}[i=y]
$$

즉 **"예측 확률 − 원-핫 정답"** 입니다. 시그모이드+MSE의 기울기 $(a-t)\,a(1-a)$는 출력이 0이나 1 근처에서 포화되면 $a(1-a)\to 0$이 되어 학습이 멈춥니다. Softmax-CE에는 이 곱이 없어서, 틀린 예측일수록 큰 기울기를 받습니다. 배치 평균을 쓰므로 구현은 $(p - \text{onehot})/N$입니다(`src/loss.cpp`).

수치 안정성을 위해 $\max_j z_j$를 빼고 지수를 계산합니다(`ops::softmax_row`).

**기준선**: 모델이 아무것도 모르면 모든 글자에 $1/V$를 줍니다. 이때 손실은 $\ln V$입니다(샘플 텍스트는 V=49 → 3.89). **손실이 $\ln V$보다 낮아진 만큼이 모델이 배운 것**입니다. 손실을 지수로 바꾼 $e^{L}$을 perplexity(혼란도)라고 하며, "평균적으로 몇 개의 글자 중에서 고민하는가"로 해석할 수 있습니다.

---

## 3.2 AdamW

언어 모델은 파라미터마다 기울기 크기가 크게 다릅니다(자주 나오는 글자의 임베딩과 드문 글자의 임베딩 등). Adam은 파라미터별로 기울기의 1차·2차 모멘트를 추적해 보폭을 자동으로 조절합니다.

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1) g_t \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2) g_t^2 \\
\hat m_t &= m_t/(1-\beta_1^t), \quad \hat v_t = v_t/(1-\beta_2^t) \\
\theta &\leftarrow \theta - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} + \lambda\,\theta\right)
\end{aligned}
$$

- 편향 보정($1-\beta^t$): 초기 $m, v$가 0이어서 생기는 과소추정을 보정합니다.
- **Decoupled weight decay**($\lambda\theta$ 항, AdamW): 기울기와 분리해 가중치를 0쪽으로 당깁니다. 행렬(2차원 이상)에만 적용하고 바이어스·LayerNorm 파라미터에는 적용하지 않습니다(`src/optim.cpp`).
- GPT 학습에서는 $\beta_2=0.95$, $\lambda=0.1$을 씁니다(GPT-2/3 관행).

### 학습률 스케줄과 기울기 클리핑
- **워밍업 + 코사인 감쇠** (`cosine_lr`): 처음 몇 % 스텝은 학습률을 0에서 최대값까지 선형으로 올립니다(초기에 Adam의 분산 추정이 불안정하기 때문). 이후 코사인 곡선으로 최대값의 10%까지 내립니다.
- **전역 노름 클리핑** (`clip_grad_norm`): 전체 기울기의 L2 노름이 1.0을 넘으면 비율을 유지한 채 줄입니다. 어텐션 학습 초기에 가끔 생기는 기울기 폭주를 막아 줍니다.

---

## 3.3 토큰화 (Tokenization)

`include/nn/data/tokenizer.h`의 `CharTokenizer`:

1. 파일을 UTF-8로 읽고 CRLF를 LF로, BOM을 제거로 정규화합니다(Windows와 Linux 체크아웃이 같은 토큰을 내도록).
2. UTF-8을 유니코드 코드포인트로 디코딩합니다. 그래서 **한글 한 글자도 토큰 하나**입니다.
3. 등장한 코드포인트를 정렬한 목록이 어휘이고, 그 인덱스가 토큰 ID입니다.

```
"The cat" → [T, h, e, ␠, c, a, t] → [id(T), id(h), id(e), id(␠), ...]
```
(ID는 정렬 순서로 정해집니다. 예를 들어 `\n`(U+000A)과 공백(U+0020)은 코드포인트가 작아서 앞쪽 ID를 받습니다.)

실제 LLM은 BPE(Byte Pair Encoding) 같은 하위 단어(subword) 토크나이저를 씁니다. 문자 단위보다 시퀀스가 3~4배 짧아져 같은 문맥 길이로 더 많은 내용을 봅니다. 문자 단위는 구현이 단순하고 어휘가 작아서 학습용으로 적합합니다.

---

## 3.4 임베딩 (Embedding)

토큰 ID는 범주형 값이라 크기에 의미가 없습니다(ID 2가 ID 1의 두 배라는 뜻이 아님). 원-핫 벡터 $e_{id}\in\{0,1\}^V$에 행렬 $E\in\mathbb{R}^{V\times D}$를 곱하면 $E$의 한 행이 선택됩니다.

$$
\mathrm{emb}(id) = e_{id}^\top E = E_{id,:}
$$

그래서 Embedding은 "곱셈 없는 Linear"입니다. 순전파는 행 조회이고, 역전파는 사용된 행에 기울기를 **누적**합니다. 같은 토큰이 배치에 여러 번 나오면 기울기를 더해야 하며, 기울기 검증 테스트가 이 경우(반복 ID)를 확인합니다.

$$
\frac{\partial L}{\partial E_{v,:}} = \sum_{k:\,id_k = v} \frac{\partial L}{\partial y_k}
$$

학습이 진행되면 비슷하게 쓰이는 글자(모음끼리, 숫자끼리)의 임베딩 벡터가 서로 가까워집니다.

---

## 3.5 다음 토큰 예측과 데이터 구성

텍스트 $t_1 t_2 \dots t_M$에서

- **창(window) 방식** (CharMLP): 입력 $t_{i..i+n-1}$, 정답 $t_{i+n}$ → `TextDataset::window_batch`
- **시퀀스 방식** (GPT): 입력 $t_{i..i+T-1}$, 정답 $t_{i+1..i+T}$. 한 시퀀스에서 $T$개 예측을 동시에 학습합니다 → `TextDataset::sequence_batch`

텍스트의 마지막 10%는 **검증용**으로 떼어 두고 학습에 쓰지 않습니다. 학습 손실만 보면 암기와 일반화를 구분할 수 없기 때문입니다.

---

## 3.6 문자 MLP 언어 모델 (Bengio et al., 2003)

`include/nn/models/char_mlp.h`

```
이전 n글자 ids ─ Embedding(V,D) ─▶ [B, n, D] ─ reshape ─▶ [B, n·D]
   ─ Linear(n·D, H) ─ tanh ─ Linear(H, V) ─▶ logits [B, V] ─ Softmax-CE
```

- 기본값: n=8, D=24, H=256 → 샘플 텍스트(V=49)에서 파라미터 63,177개
- 2장의 MLP와 다른 점은 **입력 쪽의 Embedding과 출력 쪽의 V-way softmax뿐**입니다.
- 출력층 가중치를 0.1배로 작게 초기화해서 첫 예측이 균등분포에 가깝게(손실 ≈ ln V) 시작합니다.

**한계**: 문맥 길이 $n$이 고정이고, 입력 위치마다 다른 가중치를 씁니다(`fc1`의 열 블록이 위치마다 따로 있음). 그래서 "3글자 전의 e"와 "5글자 전의 e"에서 배운 것이 공유되지 않고, $n$을 늘리면 파라미터가 선형으로 늘어납니다. 4장의 어텐션이 이 문제를 해결합니다.

---

## 3.7 텍스트 생성 (샘플링)

학습된 모델로 텍스트를 쓰는 방법(`generate()`, `src/models/language_model.cpp`):

```
prompt = encode("The ")
반복:
    logits = model.next_token_logits(prompt)     # 마지막 위치의 V개 점수
    p = softmax(logits / temperature)
    (top-k이면 상위 k개 외에는 확률 0)
    next ~ Categorical(p)                        # 확률에 비례해 무작위 선택
    prompt.append(next)
```

- **temperature** $\tau$: $\mathrm{softmax}(z/\tau)$. $\tau<1$이면 분포가 뾰족해져 안전하지만 반복적인 글이 되고, $\tau>1$이면 평평해져 창의적이지만 오류가 늘어납니다.
- **top-k**: 상위 k개 토큰 안에서만 고릅니다. 확률이 낮은 이상한 글자가 끼어드는 것을 막습니다. `top_k=1`은 항상 최댓값을 고르는 탐욕적(greedy) 디코딩입니다(테스트로 결정성을 확인).

---

## 3.8 과적합과 조기 종료

데이터가 작으면(샘플 텍스트는 약 9,300자) 모델이 텍스트를 **외웁니다**. 학습 손실은 계속 내려가지만 검증 손실은 어느 시점부터 올라갑니다(6장의 실제 곡선 참고). 대응 방법:

| 방법 | 이 프로젝트 |
|---|---|
| 조기 종료(검증 손실 최저 시점 저장) | ✅ `charlm_train`, `gpt_train`이 최저 val 체크포인트를 저장 |
| weight decay | ✅ AdamW |
| 더 많은 데이터 | 사용자가 `--text`로 큰 텍스트 지정(5장) |
| dropout | ❌ (향후 과제) |

---

## 3.9 체크포인트 형식

`include/nn/serialize.h`. 리틀엔디언 바이너리 형식이라 OS나 컴파일러가 달라도 같은 파일을 읽습니다.

```
"NNCK"  u32 version(=1)
string  model_type            ("char_mlp" | "gpt")
u32 n,  n × (string key, i32 value)     # 모델 설정 (vocab_size, n_layer, ...)
u32 V,  V × u32 codepoint                # 토크나이저 어휘
u32 P,  P × (string name, u32 ndim, ndim × i32, float32[])   # 파라미터
```

`lm_generate`는 `model_type`을 보고 알맞은 모델을 생성한 뒤 가중치를 불러옵니다. 파라미터 이름과 모양이 하나라도 다르면 오류를 냅니다.
