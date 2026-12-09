# 1. MLP와 역전파 — 기존 코드(classic)의 이론

이 장은 저장소의 출발점인 `classic/include/nn_classic/`(원래 MFC 앱의 신경망 코드)가 **무엇을 계산하는지**를 수식으로 정리합니다. 이후 장에서 LLM으로 확장할 때도 이 장의 식 세 개만 계속 바뀌어 쓰입니다. 순전파 식, 손실 식, 그리고 연쇄 법칙(역전파)입니다.

---

## 1.1 뉴런 하나: 가중합과 활성화

뉴런은 입력 벡터 $x \in \mathbb{R}^n$를 받아 다음을 계산합니다.

$$
z = \sum_{i=1}^{n} w_i x_i + b, \qquad a = f(z)
$$

- $w_i$: 가중치(weight), $b$: 편향(bias)
- $f$: 활성화(전달) 함수. classic 코드에서는 시그모이드입니다.

$$
\sigma(z) = \frac{1}{1+e^{-z}}, \qquad \sigma'(z) = \sigma(z)\,(1-\sigma(z))
$$

| 수식 | classic 코드 |
|---|---|
| $z=\sum w_i x_i$ | `Feed_Forward_Node::Run()`: 입력 링크를 돌며 `Weighted_In_Value()`를 더함 |
| $f(z)$ | `BP_Node::Transfer_Function()` = `1/(1+exp(-value))` |
| $w_i$ | `BP_Link`의 `value[WEIGHT]` |

> classic의 `BackProp_Network`에는 바이어스 노드가 없습니다(ADALINE에만 `Bias_Node` 존재). 그래서 경계면이 반드시 원점을 지나야 하는 제약이 있습니다. 텐서 버전 `Linear`는 바이어스를 기본으로 포함합니다.

### 뉴런 하나의 한계
뉴런 하나의 결정 경계 $w^\top x + b = 0$은 초평면(2차원에서는 직선)입니다. 그래서 `data/cross.dat`처럼 두 클래스가 X자로 섞인 데이터는 뉴런 하나로 분리할 수 없습니다. 이것이 은닉층이 필요한 이유입니다.

---

## 1.2 다층 퍼셉트론(MLP)

층 $l$의 출력을 $a^{(l)}$이라 하면(입력은 $a^{(0)}=x$),

$$
z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}, \qquad a^{(l)} = f\!\left(z^{(l)}\right)
$$

$W^{(l)}$은 (출력 수 × 입력 수) 행렬입니다. 예를 들어 iris 기본 설정 `4,5,3`은 다음 구조입니다.

```
입력 4 ──W1(5×4)──▶ 은닉 5 (sigmoid) ──W2(3×5)──▶ 출력 3 (sigmoid)
```

classic 코드는 이 행렬을 **원소 하나마다 `BP_Link` 객체 하나**, 뉴런 하나마다 `BP_Hidden_Node` / `BP_Output_Node` 객체 하나로 표현합니다. 이 객체들은 `LList` 연결 리스트로 이어집니다(`BackProp_Network::Create_Network()`).

---

## 1.3 손실 함수 (MSE)

목표 출력이 원-핫 벡터 $t$(예: iris의 `1 0 0`)일 때 classic의 오차는 제곱 오차입니다.

$$
L = \frac{1}{2}\sum_k \left(a_k - t_k\right)^2
$$

---

## 1.4 경사 하강법

손실을 줄이려면 각 가중치를 기울기의 반대 방향으로 조금씩 옮깁니다.

$$
w \leftarrow w - \eta \frac{\partial L}{\partial w}
$$

$\eta$는 학습률(learning rate)입니다(classic 다이얼로그 기본값 0.45).

---

## 1.5 역전파(Back-propagation) 유도

연쇄 법칙을 적용하기 위해 각 뉴런의 **오차 신호** $\delta = \partial L / \partial z$를 정의합니다.

**출력층** ($a_k = \sigma(z_k)$):

$$
\delta_k = \frac{\partial L}{\partial a_k}\frac{\partial a_k}{\partial z_k} = (a_k - t_k)\, a_k (1-a_k)
$$

**은닉층**: 은닉 뉴런 $j$는 다음 층의 모든 뉴런 $k$에 영향을 주므로,

$$
\delta_j = \Big(\sum_k w_{kj}\,\delta_k\Big)\, a_j (1-a_j)
$$

**가중치 기울기**:

$$
\frac{\partial L}{\partial w_{kj}} = \delta_k \, a_j
$$

| 수식 | classic 코드 |
|---|---|
| $\delta_k$ 출력층 | `BP_Output_Node::Compute_Error()`: `value*(1-value)*(target - value)` (부호를 바꿔 $-\delta$를 저장) |
| $\sum_k w_{kj}\delta_k$ | `BP_Hidden_Node::Compute_Error()`: 출력 링크를 돌며 `Weighted_Out_Error()`를 더함 |
| $\Delta w = \eta\,\delta\,a$ | `BP_Output_Node::Learn()`: `delta = LEARNING_RATE * error * In_Value()` |
| 역방향 순회 | `BackProp_Network::Learn()`: `for (i = num_nodes-1; i >= first_hidden_node; i--)` |

여기서 핵심은 **오차가 순전파 때 쓴 것과 같은 가중치를 타고 거꾸로 흐른다**는 점입니다. 이 성질은 Transformer까지 그대로 유지됩니다.

---

## 1.6 모멘텀

`BP_Link::Update_Weight()`는 이전 변화량을 기억합니다.

$$
\Delta w_t = -\eta\, g_t + \mu\, \Delta w_{t-1}, \qquad w \leftarrow w + \Delta w_t
$$

$\mu$는 모멘텀 계수(기본 0.9)이고, `value[DELTA]`가 $\Delta w_{t-1}$입니다. 좁고 긴 골짜기에서 진동을 줄이고 진행 속도를 높여 줍니다. 텐서 버전 `nn::SGD`가 정확히 같은 식을 씁니다(`src/optim.cpp`).

---

## 1.7 온라인 학습과 배치(Epoch) 학습

| 방식 | classic | 갱신 시점 | 텐서 버전 |
|---|---|---|---|
| 온라인 | `BP_Link` | 패턴 하나마다 | `mlp_train --batch 1` |
| 에폭(배치) | `Epoch_BP_Link` | 에폭 끝에 누적량/패턴 수 | `mlp_train --batch 0`(기본, 전체 배치) |
| 미니배치 | 없음 | B개마다 평균 기울기 | `mlp_train --batch 16` |

원래 MFC 앱(`OScopeThread::Run`)은 `Epoch_BP_Link`를 썼습니다. 그래서 `mlp_train`의 기본값도 전체 배치 + lr 0.45 + 모멘텀 0.9로 맞췄습니다. 같은 하이퍼파라미터에서 온라인 방식은 발산했습니다(6장 결과 참고). 미니배치 평균 기울기는 학습률의 의미를 배치 크기와 무관하게 유지해 주며, LLM 학습의 표준입니다.

---

## 1.8 classic 구조의 한계 (LLM으로 가기 위해 바꿔야 하는 이유)

| 항목 | classic | 문제 |
|---|---|---|
| 가중치 저장 | 링크마다 힙 객체(+연결 리스트 노드) | 가중치 1억 개면 객체 1억 개. 메모리가 수십 GB 필요하고 포인터를 따라가느라 캐시 효율이 나쁨 |
| 계산 단위 | 뉴런 하나씩 | SIMD, 멀티코어, GPU 같은 병렬화 불가 |
| 미분 | 노드 종류마다 손으로 작성 | 새 레이어(어텐션 등)를 추가하기 어려움 |
| 손실 | 시그모이드 + MSE 고정 | 어휘 수천 개 분류에는 Softmax-CE가 필요 |
| 데이터 | 실수 패턴 | 텍스트는 토큰화와 임베딩이 필요 |

다음 장에서는 같은 수식을 **행렬 단위**로 다시 씁니다.

### 1장에서 수정한 classic 버그
- `Base_Link::Save()`: 저장 직전에 값 배열을 `delete` 후 재할당해서 초기화되지 않은 메모리를 저장하던 문제
- `Pattern(int,int,int,double*,double*)`: 입력 배열을 두 번 할당해 메모리가 누수되던 문제
- `Pattern::Load()`: `'\n'`만 건너뛰어 CRLF 파일을 Linux/macOS에서 읽으면 마지막에 쓰레기 패턴이 생기던 문제
- `Base_Node` / `Base_Link`에 가상 소멸자가 없던 문제(파생 객체 삭제 시 UB)
- `Base.h`를 CP949에서 UTF-8로 변환하고, `#endif BASE`와 `std::` 누락 같은 이식성 문제 정리
