# 직접 확인이 필요한 테스트

자동 검사(CI)와 클라우드 PC에서는 할 수 없어서 남아 있는 테스트입니다. 그래픽카드(CUDA), Windows 화면, 실제 카메라가 필요합니다. 끝난 항목은 `[x]`로 바꾸고 결과를 적습니다.

마지막 정리: 2027-01-02

| 번호 | 테스트 | 필요한 것 | 걸리는 시간 | 중요도 |
|---|---|---|---|---|
| [G1](#g1) | CUDA 빌드와 전체 테스트 | NVIDIA 그래픽카드 | 빌드 + 몇 분 | **먼저** |
| [G2](#g2) | GPT-2·KoGPT2가 도구를 잘 고르는지 | NVIDIA 그래픽카드 | 모델당 약 40분(예상) | **높음** |
| [G3](#g3) | 사진 속 사람 찾기를 CUDA로 | 그래픽카드, cuDNN 9 | 약 30분 | 보통 |
| [G4](#g4) | 계산기 답이 예전과 같은지 | 6.40·6.41절의 체크포인트 | 약 20분 | 보통 |
| [W1](#w1) | Windows 브라우저의 질문 창 | Windows PC, 카메라 1대 | 약 10분 | **높음** |
| [W2](#w2) | 브라우저 영상 분석을 그래픽카드로 | 그래픽카드, 카메라 1대 | 약 5분 | 보통 |
| [C1](#c1) | 실제 카메라로 확장 프로그램 기능 | 카메라 1~2대, 녹화기 | 항목마다 다름 | 보통 |

G는 그래픽카드, W는 Windows 화면, C는 카메라가 필요한 테스트입니다. 명령은 모두 이 저장소 폴더의 PowerShell에서 실행합니다.

## 준비

```powershell
git checkout master
git pull
$env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
```

## G1
**CUDA 빌드와 전체 테스트.** 마지막으로 그래픽카드에서 확인한 뒤 바뀐 코드가 많습니다. CI는 CUDA 빌드까지만 하고, 그래픽카드가 없어 실제로 돌려 보지는 못합니다.

```powershell
cmake -S . -B build-cuda -DNN_USE_CUDA=ON
cmake --build build-cuda --config Release --parallel
ctest --test-dir build-cuda -C Release --output-on-failure | Tee-Object g1.txt
```

- [ ] 모든 테스트가 통과한다.
- [ ] `test_cuda`와 `test_cuda_f64`가 **Passed**이다. `Skipped`이면 그래픽카드를 쓰지 못한 것입니다.
- [ ] 그래픽카드에서 처음 도는 테스트도 통과한다: `test_threads`, `test_onnx_export`, `mlp_train_onnx`, `train_tools_smoke`

**알려 주실 것:** 실패가 있으면 `g1.txt`

결과:

## G2
**GPT-2와 KoGPT2가 규칙보다 도구를 잘 고르는지** ([11.8절](docs/11_tools.md)). 지금은 규칙이 90개 중 68개(75.6 %)를 맞히고, 필요 없는데 도구를 부르는 경우가 6.7 %입니다. 목표는 95 % 이상, 2 % 이하입니다.

```powershell
py -3 -m pip install torch safetensors                # KoGPT2 변환에 한 번만 필요
py -3 tools/train_tools.py --smoke                    # 작은 모형으로 전체 점검, 약 10초
py -3 tools/train_tools.py gpt2 kogpt2 --download     # 진짜 모델
```

- [ ] `--smoke`가 `The whole way works`로 끝난다.
- [ ] GPT-2 학습과 측정이 끝난다.
- [ ] KoGPT2 학습과 측정이 끝난다.

모두 합쳐 약 1.1 GB를 내려받고, 디스크는 모델당 약 4 GB가 필요합니다. 중간에 꺼도 같은 명령으로 이어집니다. 메모리가 부족하다는 오류가 나면 `--batch 4`를 붙입니다. KoGPT2와 그 결과는 비상업용입니다.

**알려 주실 것:** `out/train_tools/report.md`. 가능하면 `out/train_tools/gpt2`와 `kogpt2` 폴더의 `eval_ko.txt`, `eval_en.txt`도

결과:

## G3
**사진 속 사람 찾기를 CUDA로** ([10.6절](docs/10_video_analyst.md)). 코드는 있지만 그래픽카드에서 한 번도 돌리지 않았습니다. ONNX Runtime 1.26의 GPU 판에는 CUDA 12와 [cuDNN 9](https://developer.nvidia.com/cudnn)가 필요합니다. cuDNN의 `bin` 폴더도 `PATH`에 넣습니다.

```powershell
mkdir out -Force
curl.exe -L -o out/ort.zip https://github.com/microsoft/onnxruntime/releases/download/v1.26.0/onnxruntime-win-x64-gpu-1.26.0.zip
Expand-Archive out/ort.zip out/ort
curl.exe -L -o out/yolox_nano.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx
curl.exe -L -o out/person.jpg https://raw.githubusercontent.com/pjreddie/darknet/master/data/person.jpg

cmake -S . -B build-onnx -DNN_USE_ONNX=ON -DONNXRUNTIME_ROOT="$PWD/out/ort/onnxruntime-win-x64-gpu-1.26.0"
cmake --build build-onnx --config Release --parallel --target tool_run nn_mcp
copy out/ort/onnxruntime-win-x64-gpu-1.26.0/lib/*.dll build-onnx/bin/

build-onnx/bin/tool_run --tool detect --image out/person.jpg --detector out/yolox_nano.onnx --device cpu
build-onnx/bin/tool_run --tool detect --image out/person.jpg --detector out/yolox_nano.onnx --device cuda
'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"status"}}' | build-onnx/bin/nn_mcp --detector out/yolox_nano.onnx --device auto
```

- [ ] `--device cuda`가 오류 없이 끝나고 `--device cpu`와 같은 답(`1 person`)을 낸다.
- [ ] 마지막 명령의 답에 `"device":"cuda"`가 있다. `"cpu"`이면 CUDA나 cuDNN을 찾지 못한 것입니다.

**알려 주실 것:** 세 명령의 출력 전체

결과:

## G4
**계산기 답이 예전과 같은지.** 계산기를 일반 도구 방식으로 바꾼 뒤(PR #58), 작은 모델로만 비교했습니다. 6.40절(GPT-2)과 6.41절(KoGPT2)의 체크포인트가 PC에 남아 있을 때만 할 수 있습니다. 없으면 건너뛰어도 됩니다.

```powershell
$en = "6.40절 체크포인트 경로.ckpt"
$ko = "6.41절 체크포인트 경로.ckpt"

git worktree add ../nn_before 89996ef                 # 바꾸기 직전의 코드
cmake -S ../nn_before -B ../nn_before/build -DNN_USE_CUDA=ON
cmake --build ../nn_before/build --config Release --parallel --target lm_chat

foreach ($p in @("../nn_before/build/bin", "build-cuda/bin")) {
  $n = if ($p -like "*before*") { "before" } else { "after" }
  & "$p/lm_chat" --ckpt $en --eval-set eval/requests_en.jsonl --max-tokens 128 --calculator --answers-out "out/en_$n.jsonl"
  & "$p/lm_chat" --ckpt $ko --eval-set eval/requests_ko.jsonl --max-tokens 128 --calculator --answers-out "out/ko_$n.jsonl"
}
fc.exe out\en_before.jsonl out\en_after.jsonl
fc.exe out\ko_before.jsonl out\ko_after.jsonl
git worktree remove --force ../nn_before
```

- [ ] `fc.exe`가 두 번 모두 차이가 없다고 한다.

**알려 주실 것:** 차이가 있으면 `out`의 네 파일

결과:

## W1
**Windows 브라우저의 질문 창** ([wisenet-camera-discovery](https://github.com/melchi45/wisenet-camera-discovery)). 프로그램끼리의 연결은 CI가 Windows에서 확인했지만, 브라우저 화면은 Linux에서만 시험했습니다.

1. [확장 프로그램 v1.5.24](https://github.com/melchi45/wisenet-camera-discovery/releases/tag/v1.5.24) 이상을 설치하고 `install-host`를 다시 실행합니다.
2. [nn_mcp v0.1.1](https://github.com/melchi45/NN_Analysis/releases/tag/v0.1.1)의 Windows용 압축 파일을 풀어 `%LOCALAPPDATA%\WisenetIPInstaller\nn-analysis`에 모두 넣습니다.
3. 확장 프로그램 창을 다시 열고 카메라 영상을 재생합니다.

- [ ] 오른쪽에 **카메라에 대해 물어보기** 창이 보인다.
- [ ] "사람이 있는 카메라를 알려줘": 실제 화면과 맞는 답이 나온다.
- [ ] "8 나누기 5은?": `8/5 = 1.6`이 나온다.
- [ ] "1분 이상 머무는 사람이 있으면 알려줘": 1분 넘게 서 있으면 알려 준다. **중지**로 멈춘다.
- [ ] 카메라 2대에 같은 사람이 지나갈 때 "같은 사람이 다른 카메라에도 있어?"의 답이 맞다.
- [ ] 창을 닫으면 작업 관리자에서 `nn_mcp.exe`가 사라진다.

**알려 주실 것:** 틀린 답은 질문과 답, 화면 사진

결과:

## W2
**브라우저 영상 분석을 그래픽카드로** (확장 프로그램 로드맵 F59, WebGPU). CUDA 설치와는 상관없습니다.

- [ ] 영상 분석을 켜고 설정에서 처리 장치를 **그래픽카드**로 바꾸면 영상 분석에 그래픽카드를 쓴다고 나온다.
- [ ] **프로세서**와 **그래픽카드**에서 사진 한 장에 걸리는 시간을 각각 적는다.

결과:

## C1
**실제 카메라로 확장 프로그램 기능.** 대부분 모의 카메라로만 시험했습니다. 한 번에 다 하실 필요는 없습니다.

- [ ] **호환성 점검부터**(F43): **호환성…** 버튼을 카메라마다 누르고 파일을 저장합니다. 읽기만 하므로 설정은 바뀌지 않습니다. 이 파일이 있으면 아래 기능 중 고칠 것을 미리 찾을 수 있습니다.
- [ ] 여러 카메라 화면: 2×2, 1+3, 1+5에서 영상이 모두 나온다.
- [ ] 이벤트 알림: 창을 닫은 상태에서 카메라 이벤트가 알림으로 온다(F12).
- [ ] 녹화와 증거 파일: 녹화, **증거 파일 확인**, 저장된 구간 재생(F31, F46, F7)
- [ ] 녹화 검색과 사람 가리기: 실제 녹화에서 놓치는 사람이 얼마나 되는지(F49, F50)
- [ ] 화면 이상 찾기: 낮과 밤에 잘못된 경고가 나오는지(F45)
- [ ] 평소와 다른 시간(F63, v1.5.25부터): **검색용으로 남기기**와 **평소 시간대… → 평소와 다른 시간이면 알림**을 켜고, 영상 분석을 며칠 켜 둡니다. 같은 종류의 날(평일 또는 주말)이 4일 쌓인 시간부터 평소 값이 나옵니다. 잘못된 알림이 일주일에 몇 번인지 봅니다.
- [ ] 두 카메라의 같은 사람 제안이 맞는지(F60)
- [ ] 녹화기의 채널이 목록에 나오고 재생된다(F16).
- [ ] **시험용 카메라에서만:** 시간, 영상 설정, 백업과 복원(F14, F23, F18, F44). 카메라 설정이 바뀝니다.

**알려 주실 것:** 호환성 점검 파일과 안 되는 기능의 이름. 호환성 점검 파일에는 주소, 계정, 사진이 들어 있지 않고, 저장 전에 내용이 화면에 나옵니다.

결과:
