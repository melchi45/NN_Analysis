# NN_Analysis — 단순 MLP에서 LLM(GPT) 학습까지

[![CI](https://github.com/melchi45/NN_Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/melchi45/NN_Analysis/actions/workflows/ci.yml)
[![Coverity Scan](https://github.com/melchi45/NN_Analysis/actions/workflows/coverity.yml/badge.svg)](https://github.com/melchi45/NN_Analysis/actions/workflows/coverity.yml)

원래 이 저장소는 노드·링크 객체로 역전파 신경망을 구현한 Windows MFC 테스트 앱이었습니다. 이 버전은 MFC를 제거하고 **CMake 기반의 이식 가능한 C++17 프로젝트**로 바꿨습니다. 그리고 같은 역전파 원리를 **다섯 단계에 걸쳐 확장해 문자 단위 GPT 언어 모델을 학습**합니다. 외부 라이브러리는 쓰지 않습니다.

```
1단계 classic     노드·링크 객체 MLP (원래 코드, CLI로 구동)            iris 98%
2단계 tensor MLP  같은 수식을 행렬(텐서) 연산으로                       iris 98%, 같은 결과를 MSVC/GCC에서 재현
3단계 CE + AdamW  언어 모델에 필요한 손실·옵티마이저 + 기울기 검증        iris 98.7%, cross 99.5%
4단계 Char MLP LM 임베딩 + 다음 글자 예측 (Bengio 2003)                 val loss 1.90 (ln V = 3.89)
5단계 Mini GPT    셀프 어텐션 + Transformer 블록 (GPT-2 구조)            val loss 1.93, MSVC/GCC 동일 재현
```

## 빠른 시작

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure     # Windows(Visual Studio): -C Release 추가

./build/bin/classic_train                      # 1단계: 원래 신경망으로 iris 학습
./build/bin/mlp_train --loss ce --optim adamw --layers 4,16,3 --act relu --batch 16 --lr 0.01 --standardize
./build/bin/charlm_train                       # 4단계: 문자 MLP 언어 모델
./build/bin/gpt_train                          # 5단계: Mini GPT 학습 + 텍스트 생성
./build/bin/lm_generate --ckpt gpt.ckpt --prompt "Attention " --tokens 300
./build/bin/nn_bench                           # 성능 측정
```

Windows(Visual Studio 2022), Linux(GCC/Clang), macOS(AppleClang)에서 빌드됩니다. OpenMP가 있으면 자동으로 멀티코어를 사용합니다.

## 문서

| 문서 | 내용 |
|---|---|
| [docs/01_mlp_backprop.md](docs/01_mlp_backprop.md) | 뉴런, MLP, 손실, 경사 하강, **역전파 유도**, 모멘텀. classic 코드와의 대응. classic 구조의 한계와 수정한 버그 |
| [docs/02_tensor_mlp.md](docs/02_tensor_mlp.md) | 텐서 설계, Linear의 행렬 미분, Module/Layer, 결정적 난수, **기울기 검증**, OpenMP |
| [docs/03_language_model.md](docs/03_language_model.md) | Softmax-CE 유도, AdamW·스케줄·클리핑, 토큰화, **임베딩**, 다음 토큰 예측, 문자 MLP LM, 샘플링, 과적합, 체크포인트 |
| [docs/04_transformer_gpt.md](docs/04_transformer_gpt.md) | **셀프 어텐션과 역전파**, 인과 마스크, 멀티헤드, LayerNorm 미분, 잔차, GELU, 초기화, 파라미터 수, 실제 LLM과의 차이 |
| [docs/05_usage.md](docs/05_usage.md) | 빌드(OS별), 디렉터리 구조, 모든 프로그램의 옵션과 예제, 데이터 형식 |
| [docs/06_results.md](docs/06_results.md) | **실측 결과**: 정확도, 학습 곡선, 생성 샘플, 기울기 검증, 성능 벤치마크 |
| [docs/07_ci.md](docs/07_ci.md) | GitHub Actions(빌드 매트릭스, 학습, 벤치마크), **Coverity Scan 설정 방법** |

## 구조

```
classic/include/nn_classic/  1단계: 원래 노드·링크 신경망 (헤더 전용)
include/nn/, src/            2~5단계: 텐서 라이브러리 (tensor, layers, data, models, optim, loss)
apps/                        classic_train, mlp_train, charlm_train, gpt_train, lm_generate, nn_bench
tests/                       단위 테스트, 기울기 검증, 학습 회귀 테스트 (ctest)
data/                        iris.dat, twoclass.dat, cross.dat, sample.txt
.github/workflows/           ci.yml, coverity.yml
```

## 원래 버전

MFC 다이얼로그 버전은 이 브랜치 이전의 커밋(`17946a7`)에 그대로 남아 있습니다. 화면 예시: `ann.png`

![original MFC application](ann.png)

## 라이선스

[LICENSE](LICENSE) 참조.
