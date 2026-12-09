# 6. 실측 결과

모든 수치는 이 저장소의 프로그램을 실제로 실행해서 얻었습니다.

- **환경**: Windows 11, 논리 코어 20개. 컴파일러는 g++ 14.4(Cygwin, `-O3`, 단일 스레드)와 MSVC 2022(Visual Studio 17, `/O2`, OpenMP 2.0)입니다.
- 별도 표기가 없으면 g++ 단일 스레드 결과이며 `--seed 1`입니다.
- 같은 시드면 MSVC와 g++의 결과가 같습니다(2.5절 결정적 난수). 예: 2단계 iris 최종 손실 0.0214841이 두 컴파일러에서 동일합니다.

---

## 6.1 1~3단계: 패턴 분류

![iris 정확도](images/iris_accuracy.png)

| 단계 | 설정 | 데이터 | 결과 | 95% 도달 |
|---|---|---|---|---|
| 1 classic | 4-5-3 sigmoid, Epoch BP, lr 0.45, mom 0.9 | iris | **147/150 (98.0%)** @5000 에폭 | 295 에폭 |
| 1 classic | 같은 설정, `--algo online` | iris | 100/150 (최고 133) — 불안정 | 도달 못 함 |
| 1 classic | 2-10-2 | cross | 121/200 (최고 142) | 도달 못 함 |
| 1 classic | 4-5-2 | twoclass | 233/242 (96.3%) | — |
| 2 tensor MLP | 4-5-3 sigmoid+MSE, 전체 배치 SGD lr 0.45 mom 0.9 | iris | **147/150 (98.0%)** @300 에폭 | 34 에폭 |
| 2 tensor MLP | 같은 설정, `--batch 1` | iris | 50/150 (33%) — 발산 | 도달 못 함 |
| 2 tensor MLP | 2-10-2, 입력 원본 | cross | 84/200 (42%) | 도달 못 함 |
| 2 tensor MLP | 2-10-2, `--standardize` | cross | **199/200 (99.5%)** | — |
| 3 CE+AdamW | 4-16-3 ReLU, Softmax-CE, AdamW lr 0.01, batch 16, 표준화 | iris | **148/150 (98.7%)** @200 에폭 | 16 에폭 |
| 3 CE+AdamW | 2-16-16-2 tanh, 같은 방식 | cross | **199/200 (99.5%)** | — |
| 3 CE+AdamW | 4-16-2 ReLU | twoclass | **242/242 (100%)** | — |

(1단계 "95% 도달"은 허용오차 0.5 기준 `good`이 143 이상이 된 첫 에폭이고, 2·3단계는 argmax 정확도 기준입니다.)

### 관찰
1. **같은 수식이면 결과도 같습니다.** 2단계 텐서 MLP는 classic과 같은 하이퍼파라미터로 같은 정확도(98%)에 도달합니다. 차이는 바이어스 유무와 정확도 판정 방식에서 오는 수렴 속도 정도입니다.
2. **원래 하이퍼파라미터(lr 0.45 + 모멘텀 0.9)는 배치 학습용입니다.** 같은 값으로 샘플마다 갱신하면 두 구현 모두 불안정하거나 발산합니다. 원래 MFC 앱이 `Epoch_BP_Link`를 쓴 이유가 여기에 있습니다.
3. **입력 스케일이 중요합니다.** cross 데이터는 좌표가 약 12~66 범위라 시그모이드가 바로 포화됩니다. 표준화하지 않으면 42%, 하면 99.5%입니다. classic은 바이어스 노드도 없어서 이 데이터를 풀지 못합니다.
4. **Softmax-CE + AdamW는 더 빠르고 안정적입니다.** iris에서 95% 도달이 34 에폭에서 16 에폭으로 줄었습니다. 모든 데이터에서 가장 높은 정확도를 냈고, 이 조합이 4~5단계 언어 모델의 기본입니다.

---

## 6.2 기울기 검증

`test_gradcheck`(double 빌드)는 **78개 파라미터/입력 텐서**를 원소 단위로 수치 미분과 비교했고, 모두 통과했습니다. 최악의 경우도 허용 오차의 0.1% 수준이었습니다(`worst err/allowed 0.001`).

| 대상 | 검사 항목 |
|---|---|
| Linear(2D/3D, 바이어스 유무), Sigmoid, Tanh, ReLU, GELU | dx, weight, bias |
| MLP 4-6-5-3, MLP+Softmax-CE | 모든 층 파라미터 |
| MSE, Softmax-CE | logits 기울기, 확률 합 = 1 |
| Embedding(반복 ID 포함), CharMLP+CE | 임베딩 누적, 모든 파라미터 |
| LayerNorm, CausalSelfAttention, TransformerBlock | dx와 모든 파라미터 |
| MiniGPT(2층, 2헤드) + CE | wte, wpe, 블록 2개, ln_f, lm_head 전체 |

`test_lm`의 인과성 테스트도 통과했습니다. 8글자 시퀀스에서 5번 위치 토큰만 바꾸면 0~4번 위치의 로짓은 비트 단위로 같고, 5~7번 위치만 달라집니다.

---

## 6.3 4단계: 문자 MLP 언어 모델

`charlm_train` 기본 설정: 문맥 8, 임베딩 24, 은닉 256, 배치 64, 3000 스텝, AdamW lr 0.003(코사인), 파라미터 **63,177개**. 학습 텍스트는 `data/sample.txt`(9,295자, 어휘 49, 학습 8,366 / 검증 929)입니다.

![문자 MLP 손실](images/charlm_loss.png)

| step | train | val |
|---|---|---|
| 0 | 3.893 | 3.894 (= ln 49 = 3.892, 균등 추측) |
| 250 | 1.916 | 2.252 |
| 500 | 1.343 | 2.008 |
| **1250** | 0.513 | **1.898** ← 최저, 체크포인트 저장 |
| 2000 | 0.261 | 2.074 |
| 3000 | 0.196 | 2.130 |

g++ 단일 스레드에서 8.6초 걸렸습니다.

**과적합**: 1250 스텝 이후 학습 손실은 계속 내려가는데(0.51 → 0.20) 검증 손실은 올라갑니다(1.90 → 2.13). 6만 개 파라미터가 8천 자 텍스트를 외우기 시작한 것입니다. 그래서 `charlm_train`은 검증 손실이 가장 낮은 시점의 가중치를 저장합니다(3.8절 조기 종료).

검증 손실 1.898은 perplexity $e^{1.898}\approx 6.7$입니다. 균등 추측(49개 중 하나)에서 "평균 약 6.7개 후보 중 하나"로 줄었다는 뜻입니다.

### 생성 샘플과 temperature (`lm_generate --prompt "A neuron " --seed 3`)

| T | 생성 결과 (앞부분) |
|---|---|
| 0.3 | `A neuron is not twained.` / `Chapter Fixe.` / `Chapter Fixe. The Neuron` / `A neuron is not swalle. A weights. The forward. The size of the text is safe weight a little book.` |
| 0.8 | `A neuron is not nembotim mustile the wheradivis ssmemby.` / `Whight ond with weight a little book.` / `Charter Thinf donid. ...` |
| 1.3 | `A neuron in the middlen Aaxw neack is lane. The Nwuron smawis the linus calledsth. ...` |

- T=0.3: 원문의 구조("Chapter …", "A neuron is …")를 반복하는 안전한 글입니다.
- T=0.8: 단어 모양은 유지하지만 새로운 조합이 늘어납니다.
- T=1.3: 확률이 낮은 글자가 섞여 철자가 무너집니다.

문맥이 고정 8글자라서, 단어 단위의 모양은 배우지만 문장 단위의 일관성은 부족합니다.

---

## 6.4 5단계: Mini GPT

`gpt_train` 기본 설정: block 64, 4층, 4헤드, C=64, 배치 16(스텝당 1,024토큰), 2000 스텝, AdamW lr 1e-3(워밍업 100 + 코사인), wd 0.1, 클리핑 1.0. 파라미터 **210,432개**(4.8절 식과 일치). 같은 `data/sample.txt`로 학습했습니다.

![Mini GPT 손실](images/gpt_loss.png)

| step | train | val |
|---|---|---|
| 0 | 3.921 | 3.919 (≈ ln 49) |
| 300 | 2.161 | 2.274 |
| 600 | 1.842 | 2.071 |
| **900** | 1.403 | **1.927** ← 최저, 체크포인트 저장 |
| 1500 | 0.766 | 2.274 |
| 2000 | 0.517 | 2.625 |

| 빌드 | 스레드 | 학습 처리량 | 2000 스텝 시간 | 최적 val |
|---|---|---|---|---|
| g++ 14 `-O3` | 1 | 7,811 tok/s | 280초 | **1.9266 @ 900** |
| MSVC 2022 `/O2` + OpenMP | 20 | 15,516 tok/s | 139초 | **1.9266 @ 900** |

**두 컴파일러, 1스레드와 20스레드에서 최적 검증 손실과 시점이 완전히 같습니다.** 결정적 난수(2.5절)를 쓰고, 병렬 루프에서 각 출력 원소를 한 스레드만 계산하기 때문입니다.

### 작은 데이터에서 GPT vs 문자 MLP

| 모델 | 파라미터 | 최적 val loss | 시점 |
|---|---|---|---|
| 문자 MLP (문맥 8) | 63,177 | **1.898** | 1250 |
| Mini GPT 소형 (2층, C=48, 4헤드, wd 0.2, lr 2e-3) | 64,416 | 1.901 | 800 |
| Mini GPT 기본 (4층, C=64) | 210,432 | 1.927 | 900 |

**9KB 텍스트에서는 GPT가 문자 MLP보다 낫지 않습니다.** 이유는 다음과 같습니다.
- 데이터가 약 8천 자뿐이라 모델 용량보다 데이터가 병목입니다. 기본 GPT는 2000 스텝 동안 학습 데이터를 약 245번 반복해 보며(1,024토큰 × 2000 / 8,366자), 900 스텝 이후 과적합합니다(train 0.52 / val 2.63).
- 어텐션의 장점(64글자 문맥을 위치와 무관한 가중치로 활용)은 데이터가 충분할 때 드러납니다. 같은 크기에서는 소형 GPT가 MLP와 거의 같은 성능을 냅니다.
- 더 큰 텍스트(5.5절의 tiny-shakespeare 1.1MB 등)를 쓰면 과적합 시점이 크게 늦어지고 GPT의 이점이 커질 것으로 예상합니다. **이 저장소에서는 실행하지 않았으므로 미검증입니다.**

이 결과는 "LLM은 구조만으로 좋아지지 않고, **데이터 규모와 모델 규모를 함께 키워야** 한다"는 스케일링 관점과도 맞습니다.

### 생성 샘플 (`lm_generate --prompt "Attention " --top-k 10 --seed 7`)

| 모델 | T | 생성 결과 (앞부분) |
|---|---|---|
| GPT 기본 | 0.5 | `Attention so wad the text word a a linto a the lete maigh to. The te large it the ste a large it no. ... Each tokes some t` |
| GPT 기본 | 0.8 | `Attention sugh a the smal wright a leargh is to loof largalie. Then larne in it the is al of a t peroraction ...` |
| GPT 소형 | 0.8 | `Attention othe ast sure sius is a in mall itone.` / `he side chulfor as called ando the lid a small.` / `Baticts at a and at lay neuron larg ...` |

검증 손실 1.9 수준에서는 자주 나오는 단어(`the`, `large`, `layer`, `neuron`, `small`, `called`)와 문장 부호, 단락 구조를 배우지만 문법적인 문장은 아직 만들지 못합니다. 문자 단위 모델이 문법적인 글을 쓰려면 일반적으로 MB 단위 데이터와 검증 손실 1.3~1.5 이하가 필요합니다.

---

## 6.5 성능 벤치마크 (`nn_bench`)

`nn_bench` 전체 모드(항목마다 1초 이상 반복). GPT 항목은 L4, C128, T64, B8(파라미터 817,920개)입니다.

| 항목 | g++ 14, 1스레드 | MSVC, 1스레드 | MSVC + OpenMP, 20스레드 |
|---|---|---|---|
| Linear 256×256×256 forward | 16.6 GFLOP/s | 9.0 | 43.7 |
| Linear 1024×256×1024 forward | 16.1 | 9.0 | 52.7 |
| Linear 1024×512×512 forward | 17.3 | 9.2 | 54.6 |
| Linear 1024×512×512 backward | 14.2 | 4.6 | 26.6 |
| GPT 학습 1스텝 | 270 ms | 511 ms | **102 ms** |
| GPT 학습 처리량 | 1,898 tok/s | 1,003 tok/s | **5,000 tok/s** |
| 다음 토큰 1개 생성 | 9.7 ms | 13.9 ms | 4.0 ms |

### 해석
- **g++가 MSVC보다 단일 스레드에서 약 1.8~3배 빠릅니다.** 원인은 컴파일러별 자동 벡터화 차이로 추정합니다(g++ `-O3`는 8-누산기 내적을 SIMD로 벡터화하고, MSVC `/O2`는 기본 대상이 SSE2입니다). MSVC에서 `/arch:AVX2`를 켜면 개선될 수 있습니다(미측정).
- **20스레드 확장은 약 5배**에 그칩니다. 행렬이 작아(수백 차원) 스레드당 작업이 적고, 메모리 대역폭, OpenMP 동기화, 단일 스레드로 남은 부분(LayerNorm 파라미터 기울기, AdamW, 임베딩)이 병목입니다. 큰 모델일수록 확장성이 좋아집니다.
- 참고로 최신 CPU의 최적화된 BLAS(행렬 곱 라이브러리)는 코어당 수십~100 GFLOP/s 이상을 냅니다. 이 구현은 이해를 위한 단순 루프이며, 캐시 블로킹·BLAS 연동·GPU가 다음 단계의 성능 과제입니다.
- 5단계 학습 처리량은 벤치마크와 모델 크기가 달라서(C=64 vs 128) 수치가 다릅니다. 연산량은 대략 $6 \times$ 파라미터 수 $\times$ 토큰 수에 비례합니다.

---

## 6.6 테스트 실행 결과 (ctest)

두 툴체인에서 12개 테스트가 모두 통과했습니다.

| 테스트 | g++ 14 (Cygwin, 1스레드) | MSVC 2022 + OpenMP |
|---|---|---|
| test_core | ✅ | ✅ |
| test_gradcheck | ✅ | ✅ |
| classic_iris | ✅ | ✅ |
| mlp_iris_classic_settings | ✅ | ✅ |
| mlp_iris_ce_adamw | ✅ | ✅ |
| mlp_cross_ce_adamw | ✅ | ✅ |
| test_lm | ✅ | ✅ |
| charlm_sample_text | ✅ | ✅ |
| lm_generate_charlm | ✅ | ✅ |
| gpt_sample_text | ✅ | ✅ |
| lm_generate_gpt | ✅ | ✅ |
| bench_quick | ✅ | ✅ |
| 전체 시간 | 약 9초 | (Windows에서 새 실행 파일의 첫 실행 지연 제외 시 수 초) |

Windows에서 새로 빌드한 실행 파일은 처음 실행할 때 수십 초 지연될 수 있습니다(백신 검사로 추정). 같은 테스트를 다시 실행하면 1~2초 안에 끝납니다. Linux/macOS(GitHub Actions)의 실행 결과는 PR의 CI에서 확인할 수 있습니다.

---

## 6.7 요약

| 단계 | 핵심 변화 | 결과 |
|---|---|---|
| 1 | MFC 제거, CMake, classic 버그 수정 | iris 98% (원래 동작 보존) |
| 2 | 노드·링크 → 텐서/행렬 | 같은 설정에서 같은 정확도. 컴파일러가 달라도 같은 결과 |
| 3 | Softmax-CE, AdamW, 기울기 검증 | 수렴 2배 빠름, 78개 텐서 기울기 검증 통과 |
| 4 | 토큰화, 임베딩, 다음 글자 예측 | val loss 3.89 → 1.90 (perplexity 49 → 6.7) |
| 5 | 셀프 어텐션, Transformer, GPT | val loss 1.93. 작은 데이터에서는 과적합이 병목. 20스레드 5배 가속 |
