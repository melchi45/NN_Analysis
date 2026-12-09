# 5. 빌드와 사용 방법

## 5.1 요구 사항

| 항목 | 버전 |
|---|---|
| CMake | 3.16 이상 |
| C++ 컴파일러 | C++17 지원 (MSVC 2019+, GCC 8+, Clang 7+, AppleClang) |
| OpenMP | 선택 사항 (있으면 자동 사용) |
| 외부 라이브러리 | 없음 |

## 5.2 빌드

### Linux / macOS
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### Windows (Visual Studio 2022)
```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

실행 파일은 모두 `build/bin/`에 생성됩니다.

### CMake 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `NN_USE_OPENMP` | ON (Cygwin은 OFF) | OpenMP 병렬화 |
| `NN_BUILD_TESTS` | ON | 테스트와 `nn_f64`(double) 라이브러리 빌드 |
| `CMAKE_BUILD_TYPE` | Release | 단일 구성 생성기(Make/Ninja)용 |

macOS의 AppleClang은 기본 OpenMP가 없습니다. `brew install libomp`로 설치하면 CMake가 찾을 수도 있고, 없으면 단일 스레드로 빌드됩니다.

## 5.3 디렉터리 구조

```
CMakeLists.txt
classic/include/nn_classic/   1단계: 원래 노드·링크 신경망 (헤더 전용, 학습용으로 보존)
include/nn/                   2단계~: 텐서 기반 라이브러리 헤더
  tensor.h random.h ops.h module.h loss.h optim.h serialize.h args.h
  layers/   linear activations sequential embedding layernorm attention transformer_block
  data/     pattern_dataset tokenizer text_dataset
  models/   mlp char_mlp minigpt language_model
src/                          라이브러리 구현
apps/                         실행 프로그램 (아래 표)
tests/                        단위 테스트, 기울기 검증, 학습 회귀 테스트 (ctest)
data/                         iris.dat, twoclass.dat, cross.dat, sample.txt
examples/classic_nets/        원래 앱이 저장했던 .net 파일
docs/                         이 문서
.github/workflows/            CI, Coverity
```

## 5.4 실행 프로그램

모든 프로그램은 `--help`로 옵션을 볼 수 있고, 저장소 루트에서 실행한다고 가정합니다(기본 데이터 경로가 `data/...`).

| 프로그램 | 단계 | 역할 |
|---|---|---|
| `classic_train` | 1 | 원래 노드·링크 BP 네트워크로 패턴 파일 학습 |
| `mlp_train` | 2·3 | 텐서 MLP. MSE/SGD(원래 설정) 또는 CE/AdamW |
| `charlm_train` | 4 | 문자 MLP 언어 모델 학습 + 샘플 생성 |
| `gpt_train` | 5 | Mini GPT 학습 + 샘플 생성 |
| `lm_generate` | 4·5 | 저장된 체크포인트(char_mlp/gpt)로 텍스트 생성 |
| `nn_bench` | 5 | 행렬 곱 GFLOP/s와 GPT 학습 속도 측정, JSON 출력 |

### classic_train
```bash
./build/bin/classic_train --data data/iris.dat --layers 4,5,3 --lr 0.45 --momentum 0.9 \
    --tolerance 0.5 --algo epoch --target-acc 0.95 --seed 1
./build/bin/classic_train --data data/cross.dat --layers 2,10,2 --max-epochs 20000
```
- `--algo epoch`: `Epoch_BP_Link`(원래 앱의 기본), `--algo online`: `BP_Link`
- 출력: `--save`(가장 좋은 네트워크, 원래 `.net` 형식), `--log`(CSV: epoch,error,good)
- 원래 MFC 화면의 오실로스코프 그래프는 CSV 로그로 대신합니다.

### mlp_train
```bash
# 원래 설정 재현: sigmoid + MSE + 전체 배치 SGD(lr 0.45, momentum 0.9)
./build/bin/mlp_train --data data/iris.dat --layers 4,5,3 --epochs 300

# 현대적 설정: ReLU + Softmax-CE + AdamW + 미니배치 + 입력 표준화
./build/bin/mlp_train --layers 4,16,3 --act relu --loss ce --optim adamw --lr 0.01 \
    --batch 16 --epochs 200 --standardize

# 비선형 분리 문제 (X자 데이터)
./build/bin/mlp_train --data data/cross.dat --layers 2,16,16,2 --act tanh --loss ce \
    --optim adamw --lr 0.01 --batch 20 --epochs 400 --standardize
```

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--layers` | 4,5,3 | 입력…출력 층 크기. 마지막 값이 출력(클래스) 수 |
| `--act` | sigmoid | 은닉층 활성화: sigmoid, tanh, relu, gelu |
| `--loss` | mse | mse(시그모이드 출력) / ce(softmax) |
| `--optim` | sgd | sgd / adamw |
| `--lr` | 0.45 (sgd) / 0.01 (adamw) | 학습률 |
| `--batch` | 0 | 0이면 전체 배치 |
| `--standardize` | 꺼짐 | 입력 z-score 정규화 |
| `--target-acc` | 0 | 최종 정확도가 이 값보다 낮으면 종료 코드 1 (CI용) |

### charlm_train
```bash
./build/bin/charlm_train --text data/sample.txt --context 8 --embd 24 --hidden 256 \
    --steps 3000 --lr 0.003 --save charlm.ckpt --prompt "The " --temperature 0.8
```

### gpt_train
```bash
./build/bin/gpt_train --text data/sample.txt --block 64 --layers 4 --heads 4 --embd 64 \
    --batch 16 --steps 2000 --lr 0.001 --save gpt.ckpt --log gpt_log.csv
```

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--block` | 64 | 문맥 길이 T (최대 위치 수) |
| `--layers` / `--heads` / `--embd` | 4 / 4 / 64 | 블록 수 L, 헤드 수 H, 임베딩 C (C는 H로 나누어떨어져야 함) |
| `--batch` | 16 | 스텝당 시퀀스 수 B (스텝당 토큰 B·T개) |
| `--lr` / `--warmup` | 0.001 / 100 | 최대 학습률, 워밍업 스텝 |
| `--weight-decay` / `--grad-clip` | 0.1 / 1.0 | AdamW 감쇠, 기울기 노름 상한 |
| `--eval-every` / `--eval-batches` | 100 / 8 | 평가 주기, 평가 배치 수 |
| `--save` | gpt.ckpt | **검증 손실이 가장 낮았던** 가중치 저장 |
| `--log` | gpt_log.csv | step,lr,train_loss,val_loss,tokens_per_s |
| `--top-k` / `--temperature` | 0 / 0.8 | 학습 후 샘플 생성 설정 |
| `--target-val-loss` | (없음) | 최적 검증 손실이 이보다 크면 종료 코드 1 |

스레드 수는 `OMP_NUM_THREADS` 환경 변수로 조절합니다.

### lm_generate
```bash
./build/bin/lm_generate --ckpt gpt.ckpt --prompt "Attention " --tokens 400 --temperature 0.8 --top-k 10
```
`--prompt`에 어휘에 없는 문자가 있으면 그 문자는 건너뜁니다.

### nn_bench
```bash
./build/bin/nn_bench --json bench.json          # 전체 (각 항목 1초 이상 반복)
./build/bin/nn_bench --quick --json bench.json  # 빠른 측정 (CI 스모크 테스트)
```

## 5.5 데이터 형식

### 패턴 파일 (`data/*.dat`) — classic과 동일
```
<id> <입력1> ... <입력n> <출력1> ... <출력m>
1	5.1 	3.5 	1.4 	0.2 	1	0	0
```
CRLF와 LF 모두 읽을 수 있습니다. 출력은 원-핫이며, 가장 큰 값의 위치를 클래스로 씁니다.

| 파일 | 패턴 | 입력 | 출력 | 권장 `--layers` |
|---|---|---|---|---|
| iris.dat | 150 | 4 | 3 | 4,5,3 |
| twoclass.dat | 242 | 4 | 2 | 4,5,2 |
| cross.dat | 200 | 2 | 2 | 2,10,2 / 2,16,16,2 |

### 텍스트 파일
UTF-8 텍스트면 무엇이든 됩니다(한글 포함). 마지막 10%는 검증용으로 씁니다. 더 큰 공개 텍스트로 학습해 보려면, 예를 들어 tiny-shakespeare(약 1.1MB, 공개 도메인)를 내려받아 지정합니다.

```bash
curl -L -o data/tinyshakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
./build/bin/gpt_train --text data/tinyshakespeare.txt --block 128 --layers 4 --heads 4 --embd 128 \
    --batch 32 --steps 5000 --eval-every 250
```
(이 데이터는 저장소에 포함하지 않았습니다. 큰 데이터일수록 과적합이 줄고 생성 품질이 좋아집니다.)
