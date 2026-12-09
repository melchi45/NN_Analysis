# 4. Transformer와 Mini GPT

3장의 문자 MLP는 고정된 창만 보고, 위치마다 다른 가중치를 씁니다. **셀프 어텐션**은 문맥의 모든 이전 위치를 보면서, 어느 위치가 중요한지를 입력에 따라 동적으로 정합니다. 이 장은 `include/nn/layers/{layernorm,attention,transformer_block}.h`와 `include/nn/models/minigpt.h`의 수식과 역전파를 설명합니다.

---

## 4.1 전체 구조

```
ids [B,T]
  ├─ wte: Embedding(V, C)          토큰 임베딩
  └─ wpe: Embedding(block_size, C) 위치 임베딩 (0..T-1)
        x = tok + pos                                   [B,T,C]
  ┌──────────── TransformerBlock × n_layer ────────────┐
  │  x = x + Attention(LayerNorm₁(x))   ← 위치 간 정보 교환  │
  │  x = x + MLP(LayerNorm₂(x))         ← 위치별 계산       │
  │        MLP = Linear(C,4C) → GELU → Linear(4C,C)    │
  └────────────────────────────────────────────────────┘
  LayerNorm_f → lm_head: Linear(C, V)  → logits [B,T,V]
  → Softmax-CE (모든 위치에서 다음 토큰 예측)
```

블록 안의 MLP는 **2장의 MLP와 같은 구조**입니다. 활성화 함수만 GELU이고, 입력이 `[B·T, C]` 행렬인 점만 다릅니다. Transformer는 "위치 사이에 정보를 섞는 어텐션"과 "각 위치를 독립적으로 처리하는 MLP"를 번갈아 쌓은 것입니다.

---

## 4.2 Scaled Dot-Product Attention

각 위치 $t$의 입력 $x_t\in\mathbb{R}^C$에서 세 벡터를 만듭니다(`qkv`: Linear(C, 3C) 하나로 한 번에 계산).

$$
q_t = W_Q x_t,\quad k_t = W_K x_t,\quad v_t = W_V x_t
$$

- **query** $q_t$: "나는 어떤 정보를 찾는가"
- **key** $k_s$: "나는 어떤 정보를 갖고 있는가"
- **value** $v_s$: "내가 실제로 전달할 내용"

위치 $t$가 위치 $s$를 얼마나 참고할지:

$$
s_{t,s} = \frac{q_t \cdot k_s}{\sqrt{d_h}}, \qquad
\alpha_{t,s} = \mathrm{softmax}_s\!\left(s_{t,s} + M_{t,s}\right), \qquad
o_t = \sum_s \alpha_{t,s}\, v_s
$$

- $\sqrt{d_h}$로 나누는 이유: 차원 $d_h$가 크면 내적의 분산이 $d_h$에 비례해 커지고, softmax가 한 위치에 몰려(포화) 기울기가 사라집니다.
- **인과 마스크** $M_{t,s} = 0$ ($s\le t$), $-\infty$ ($s>t$): 미래 글자를 보지 못하게 합니다. 구현에서는 $s>t$ 항을 아예 계산하지 않고 0으로 둡니다(`attention.cpp`의 `t2 <= t` 루프).

인과 마스크 덕분에 길이 $T$ 시퀀스 하나로 **T개의 다음 토큰 예측을 동시에** 학습할 수 있습니다. 위치 $t$의 출력은 $x_1..x_t$에만 의존하기 때문입니다. `tests/test_lm.cpp`의 `TestCausality`가 이를 확인합니다. 5번 위치 토큰을 바꿔도 0~4번 위치의 출력은 비트 단위까지 같아야 합니다.

### 멀티헤드
$C$차원을 $H$개 헤드(각 $d_h = C/H$)로 나눠 독립적인 어텐션을 $H$번 계산하고, 결과를 이어 붙인 뒤 `proj`(Linear(C,C))로 섞습니다. 헤드마다 다른 관계(직전 글자, 마지막 공백, 단어 시작 등)를 학습할 수 있습니다.

---

## 4.3 어텐션의 역전파

출력 기울기 $\partial L/\partial o_t = g_t$에서 거꾸로 갑니다(`CausalSelfAttention::backward`).

1. **값(value) 쪽**: $o_t = \sum_s \alpha_{t,s} v_s$
$$
\frac{\partial L}{\partial \alpha_{t,s}} = g_t\cdot v_s, \qquad
\frac{\partial L}{\partial v_s} \mathrel{+}= \alpha_{t,s}\, g_t
$$
2. **softmax 역전파** (행 $t$ 안에서):
$$
\frac{\partial L}{\partial s_{t,s}} = \alpha_{t,s}\left(\frac{\partial L}{\partial \alpha_{t,s}} - \sum_{s'} \alpha_{t,s'} \frac{\partial L}{\partial \alpha_{t,s'}}\right)
$$
3. **점수 쪽**: $s_{t,s} = q_t\cdot k_s/\sqrt{d_h}$
$$
\frac{\partial L}{\partial q_t} \mathrel{+}= \frac{1}{\sqrt{d_h}}\sum_s \frac{\partial L}{\partial s_{t,s}} k_s, \qquad
\frac{\partial L}{\partial k_s} \mathrel{+}= \frac{1}{\sqrt{d_h}}\frac{\partial L}{\partial s_{t,s}} q_t
$$
4. $\partial L/\partial(q,k,v)$를 `[B,T,3C]`로 모아 `qkv.backward()`에 넘깁니다(2장의 Linear 역전파).

**병렬화**: 순전파는 $(b,t,h)$마다 독립이라 그 단위로 나눕니다. 역전파는 $dk_s, dv_s$가 여러 $t$에서 누적되므로 $(b,h)$ 단위로만 나눕니다. 서로 다른 $(b,h)$는 `dqkv`의 겹치지 않는 열에 쓰므로 경쟁 조건이 없습니다.

**비용**: 어텐션 점수는 $O(T^2 \cdot C)$입니다. 문맥 길이를 두 배로 늘리면 이 부분 계산량은 네 배가 됩니다.

---

## 4.4 LayerNorm

각 위치 벡터를 평균 0, 분산 1로 정규화한 뒤 학습 가능한 배율·이동을 적용합니다.

$$
\mu = \frac1C\sum_c x_c,\quad \sigma^2 = \frac1C\sum_c (x_c-\mu)^2,\quad
\hat x_c = \frac{x_c-\mu}{\sqrt{\sigma^2+\epsilon}},\quad y_c = \gamma_c \hat x_c + \beta_c
$$

**역전파** ($r = 1/\sqrt{\sigma^2+\epsilon}$, $\hat g_c = g_c\gamma_c$):

$$
\frac{\partial L}{\partial x_c} = r\left(\hat g_c - \overline{\hat g} - \hat x_c\,\overline{\hat g\,\hat x}\right),\qquad
\frac{\partial L}{\partial \gamma_c} = \sum_{rows} g_c \hat x_c,\qquad
\frac{\partial L}{\partial \beta_c} = \sum_{rows} g_c
$$

($\overline{\cdot}$는 $C$차원 평균입니다.) 평균과 분산이 모든 $x_c$에 의존하므로 두 개의 평균 보정 항이 생깁니다.

층을 깊이 쌓아도 활성값의 크기가 폭주하거나 소멸하지 않게 막아 줍니다. GPT-2처럼 각 서브레이어 **앞**에 두는 Pre-LN 방식을 씁니다. 잔차 경로가 정규화를 거치지 않아 깊은 망에서 학습이 안정적입니다.

---

## 4.5 잔차 연결 (Residual)

$$
x \leftarrow x + F(x) \quad\Longrightarrow\quad \frac{\partial L}{\partial x} = \frac{\partial L}{\partial x_{out}} + \frac{\partial L}{\partial F}\frac{\partial F}{\partial x}
$$

기울기가 $F$를 거치지 않고 그대로 아래층까지 흐르는 "고속도로"가 생깁니다. 그래서 층을 깊게 쌓아도 기울기가 사라지지 않습니다. 구현(`TransformerBlock::backward`)은 서브레이어의 역전파 결과에 위층 기울기를 `add_`로 더하는 것이 전부입니다.

---

## 4.6 GELU

$$
\mathrm{GELU}(x) \approx \tfrac12 x\left(1+\tanh\!\left(\sqrt{2/\pi}\,(x + 0.044715x^3)\right)\right)
$$

ReLU처럼 양수는 거의 통과시키고 음수는 0에 가깝게 만들지만, 0 근처가 매끄러워 기울기가 안정적입니다. GPT-2와 같은 tanh 근사식을 씁니다.

---

## 4.7 초기화 (GPT-2 방식)

| 파라미터 | 초기값 |
|---|---|
| wte, wpe, qkv, fc, lm_head 가중치 | $\mathcal N(0, 0.02^2)$ |
| attn.proj, fc_proj (잔차에 더해지는 출력) | $\mathcal N(0, (0.02/\sqrt{2L})^2)$ |
| 바이어스, LayerNorm β | 0 |
| LayerNorm γ | 1 |

잔차 스트림에는 블록마다 두 번씩($2L$번) 값이 더해집니다. 출력 투영을 $1/\sqrt{2L}$로 줄이면 초기 활성값의 분산이 층 수와 무관하게 유지됩니다.

---

## 4.8 파라미터 수

블록 하나당(바이어스 포함):

$$
\underbrace{3C^2+3C}_{qkv} + \underbrace{C^2+C}_{proj} + \underbrace{4C^2+4C}_{fc} + \underbrace{4C^2+C}_{fc\_proj} + \underbrace{4C}_{LN\times2} = 12C^2 + 13C
$$

전체: $VC + TC + L(12C^2+13C) + 2C + CV$ (lm_head는 바이어스 없음).

| 설정 | V | T | L | C | 파라미터 |
|---|---|---|---|---|---|
| `gpt_train` 기본 | 49 | 64 | 4 | 64 | 210,432 |
| `nn_bench` | 64 | 64 | 4 | 128 | 817,920 |
| GPT-2 small (참고) | 50,257 | 1,024 | 12 | 768 | 약 1.24억 (weight tying) |

(앞의 두 줄은 프로그램이 출력한 값이고, 위 식과 일치합니다.)

---

## 4.9 학습 루프 (`apps/gpt_train.cpp`)

```cpp
for step in 0..steps:
    lr = cosine_lr(step, warmup, steps, max_lr, 0.1*max_lr)
    x, y = dataset.sequence_batch(train, B, T)     // y = x를 한 칸 민 것
    opt.zero_grad()
    logits = model.forward(x, B, T)                // [B,T,V]
    loss   = ce.forward(logits, y)                 // B·T개 위치의 평균
    model.backward(ce.backward())
    clip_grad_norm(params, 1.0)
    opt.step()                                     // AdamW(β2=0.95, wd=0.1)
    if step % eval_every == 0: train/val 손실 측정, val 최저면 체크포인트 저장
```

1장의 classic 학습 루프(`Set_Value → Run → Set_Error → Learn`)와 구조가 같습니다. 바뀐 것은 데이터(텍스트), 모델(Transformer), 손실(CE), 옵티마이저(AdamW)뿐입니다.

---

## 4.10 생성 시 주의점

`MiniGPT::next_token_logits`는 매번 전체 문맥을 다시 계산합니다($O(T^2)$). 실제 LLM은 이전 위치의 $k, v$를 저장해 두는 **KV 캐시**로 토큰당 $O(T)$에 생성합니다. 문맥이 `block_size`보다 길어지면 앞부분을 잘라 마지막 `block_size` 글자만 봅니다. 위치 임베딩이 `block_size`개뿐이기 때문입니다.

---

## 4.11 이 구현과 실제 LLM의 차이

| 항목 | Mini GPT (이 저장소) | GPT-2/3 급 실제 LLM |
|---|---|---|
| 토크나이저 | 문자 단위 (V≈50) | BPE (V≈50k~200k) |
| 규모 | 10⁵~10⁶ 파라미터 | 10⁸~10¹² 파라미터 |
| 데이터 | 수 KB~수 MB | 수천억~수조 토큰 |
| 연산 | CPU, OpenMP | GPU/TPU 수천 개, 혼합 정밀도(bf16) |
| 정규화 기법 | weight decay, 조기 종료 | + dropout, 대규모 데이터 |
| 생성 | 전체 재계산 | KV 캐시 |
| 위치 정보 | 학습형 절대 위치 임베딩 | 절대(GPT-2) / RoPE 등 |
| 후처리 학습 | 없음 | 지시 따르기 미세조정, RLHF 등 |

**학습 원리(다음 토큰 예측 + Cross-Entropy + 역전파 + AdamW)는 같습니다.** 차이는 규모와 효율에 관한 것입니다.
