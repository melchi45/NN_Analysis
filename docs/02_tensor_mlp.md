# 2. 텐서 기반 구조 — 같은 수식을 행렬로

1장의 역전파 식을 **배치 전체에 대한 행렬 연산**으로 바꿔 쓰면, 노드·링크 객체 없이 연속 메모리 배열 몇 개로 같은 네트워크를 표현할 수 있습니다. 이 장은 `include/nn/`의 핵심 설계를 설명합니다.

---

## 2.1 Tensor

```cpp
class Tensor {            // include/nn/tensor.h
    std::vector<int>  shape_;   // 예: {B, T, C}
    std::vector<real> data_;    // row-major 연속 메모리
};
struct Parameter { std::string name; Tensor value; Tensor grad; };
```

- `real`은 기본이 `float`입니다. `NN_REAL_DOUBLE`을 정의하면 `double`이 되며, 기울기 검증 테스트가 이 모드(`nn_f64` 라이브러리)를 씁니다.
- 마지막 차원을 열(`cols()`), 나머지를 합친 것을 행(`rows()`)으로 보는 규칙을 씁니다. 그래서 `[B,T,C]` 텐서를 `B*T × C` 행렬로 다룰 수 있고, Linear·LayerNorm이 2D·3D 입력을 구분 없이 처리합니다.

| classic | 텐서 버전 |
|---|---|
| `BP_Link` × (in·out)개 | `Linear::weight` 텐서 하나 `[out, in]` |
| 링크의 `value[DELTA]` | `SGD`의 `delta_` 텐서 |
| `Base_Node::value` | 레이어 출력 텐서 |
| `Pattern` 하나 | 배치 텐서의 한 행 |

---

## 2.2 Linear 레이어의 순전파·역전파 (행렬 형태)

미니배치 $X \in \mathbb{R}^{N\times I}$, 가중치 $W \in \mathbb{R}^{O\times I}$, 바이어스 $b\in\mathbb{R}^{O}$에 대해:

$$
Y = X W^\top + \mathbf{1} b^\top \qquad (N \times O)
$$

출력 기울기 $G = \partial L/\partial Y$가 주어지면:

$$
\frac{\partial L}{\partial X} = G\,W \quad (N\times I),\qquad
\frac{\partial L}{\partial W} = G^\top X \quad (O\times I),\qquad
\frac{\partial L}{\partial b} = \sum_{n} G_{n,:}
$$

1장의 $\delta_k a_j$(가중치 기울기)를 모든 $k, j$와 모든 샘플에 대해 한꺼번에 모은 것이 $G^\top X$이고, $\sum_k w_{kj}\delta_k$(은닉층 오차)를 모은 것이 $GW$입니다. **식은 같고 계산 단위만 바뀌었습니다.**

구현: `src/ops.cpp`
- `linear_forward`: 행 $n$마다 독립적이라 OpenMP로 행 단위 병렬화합니다. 내적은 8개의 독립 누산기로 나눠 `-ffast-math` 없이도 컴파일러가 SIMD 벡터화하도록 했습니다.
- `linear_backward`: $dX$는 행 단위, $dW$는 출력 뉴런 $o$ 단위로 병렬화합니다. 각 스레드가 서로 다른 행에만 쓰므로 경쟁 조건이 없습니다.
- 작업량이 $N\cdot I\cdot O < 2^{15}$이면 병렬화하지 않습니다. 병렬 영역을 여는 비용이 계산보다 크기 때문입니다(iris 같은 작은 망).

---

## 2.3 Module / Layer 인터페이스

```cpp
class Module { virtual void collect_parameters(std::vector<Parameter*>&); ... };
class Layer : public Module {
    virtual Tensor forward(const Tensor& x)  = 0;  // 출력 계산 + 역전파용 캐시 저장
    virtual Tensor backward(const Tensor& dy) = 0; // dL/dx 반환, dL/dθ는 grad에 누적
};
```

| classic 메서드 | 새 구조 |
|---|---|
| `Run()` | `forward()` |
| `Learn()`의 오차 계산 | `backward()` |
| `Learn()`의 가중치 갱신 | `Optimizer::step()`으로 분리 |
| `Epoch()` | 학습 루프에서 `zero_grad()` → 누적 → `step()` |

**미분 계산과 가중치 갱신을 분리한 것**이 가장 중요한 설계 변화입니다. 그래서 같은 레이어를 SGD·AdamW 어느 쪽으로든 학습할 수 있고, 기울기를 수치 미분과 비교해 검증할 수도 있습니다.

구현된 레이어:

| 레이어 | 파일 | 순전파 | 역전파 |
|---|---|---|---|
| Linear | `layers/linear.h` | $XW^\top+b$ | 2.2절 |
| Sigmoid | `layers/activations.h` | $\sigma(x)$ | $dy\cdot y(1-y)$ |
| Tanh | 〃 | $\tanh x$ | $dy\cdot(1-y^2)$ |
| ReLU | 〃 | $\max(0,x)$ | $dy\cdot[x>0]$ |
| GELU | 〃 | $\tfrac12 x(1+\tanh(\sqrt{2/\pi}(x+0.044715x^3)))$ | 해석적 미분 |
| Sequential | `layers/sequential.h` | 순서대로 | 역순으로 |
| Embedding | `layers/embedding.h` | 행 조회 | 사용된 행에 누적 (3장) |
| LayerNorm | `layers/layernorm.h` | 4장 | 4장 |
| CausalSelfAttention | `layers/attention.h` | 4장 | 4장 |
| TransformerBlock | `layers/transformer_block.h` | 4장 | 4장 |

---

## 2.4 학습 루프

```cpp
// apps/mlp_train.cpp (요약)
auto net = make_mlp({4,5,3}, "sigmoid", "sigmoid", rng);    // Generic_BackProp<...>(..., {4,5,3})
SGD opt(net->parameters(), 0.45f, 0.9f);
for (epoch...) for (batch...) {
    opt.zero_grad();
    Tensor out = net->forward(xb);           // Run()
    loss = mse.forward(out, yb);             // 오차 계산
    net->backward(mse.backward());           // Learn() 의 δ 전파
    opt.step();                              // Update_Weight()
}
```

MSE 손실을 $L=\frac{1}{2N}\sum (a-t)^2$로 정의했으므로, 배치 크기가 1이면 기울기는 1장의 식과 정확히 같습니다. 전체 배치면 `Epoch_BP_Link`처럼 에폭 평균 기울기가 됩니다.

---

## 2.5 이식 가능한 난수

`std::normal_distribution` 같은 표준 분포는 구현마다 결과가 다릅니다. 같은 시드라도 MSVC와 libstdc++에서 초기 가중치가 달라집니다. `nn::Rng`(`include/nn/random.h`)는 표준이 비트 단위까지 규정한 `std::mt19937_64`의 출력만으로 균등분포·정규분포(Box–Muller)·셔플을 직접 만듭니다. 그래서 **같은 시드면 Windows(MSVC)와 Linux(g++)에서 같은 학습 곡선**이 나옵니다(6장: iris 손실 0.0214841이 두 컴파일러에서 동일).

---

## 2.6 기울기 검증 (Gradient Check)

역전파를 직접 구현하면 부호 하나만 틀려도 학습이 "조금 덜 되는" 식으로 조용히 실패합니다. `tests/test_gradcheck.cpp`는 모든 레이어에 대해 중앙 차분과 해석적 기울기를 원소 단위로 비교합니다.

$$
\frac{\partial L}{\partial \theta_i} \approx \frac{L(\theta_i + h) - L(\theta_i - h)}{2h}, \qquad h = 10^{-5}
$$

- float로는 반올림 오차 때문에 정밀한 비교가 어려워서, 같은 소스를 `double`로 빌드한 `nn_f64`를 씁니다.
- 허용 오차: $|g_{num} - g_{ana}| \le 10^{-6} + 10^{-4}\max(|g_{num}|,|g_{ana}|)$
- 레이어 검증에는 $L=\sum_i y_i w_i$($w$는 고정 난수)를 써서 $\partial L/\partial y = w$로 임의 방향의 기울기를 검사합니다.

검사 대상: Linear, Sigmoid, Tanh, ReLU, GELU, MLP, MSE, Softmax-CE, Embedding, CharMLP, LayerNorm, CausalSelfAttention, TransformerBlock, MiniGPT 전체입니다. 실제 결과는 6장에 있습니다.

---

## 2.7 OpenMP 병렬화

반복문 앞에 `#pragma omp parallel for`를 붙여 서로 독립인 반복을 여러 코어에 나눕니다.

- CMake 옵션 `NN_USE_OPENMP`(기본 ON)이고, 컴파일러가 OpenMP를 지원하지 않으면 자동으로 단일 스레드로 빌드됩니다.
- MSVC는 OpenMP 2.0만 지원합니다. 그래서 반복 변수는 부호 있는 `int`만 쓰고 `collapse`는 쓰지 않습니다.
- Cygwin의 libgomp는 병렬 영역마다 지연이 매우 커서, Cygwin에서는 기본값을 OFF로 둡니다.
- 스레드 수는 환경 변수 `OMP_NUM_THREADS`로 조절합니다.
