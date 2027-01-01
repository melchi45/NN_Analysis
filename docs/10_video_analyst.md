# 10. Video analysis on request (MCP)

> **Status (2027-01-01):** steps 1–3 of milestone M8 ([ROADMAP.md](../ROADMAP.md)) work: requests are read by a language model trained here, or by keywords without one, and pictures are looked at with ONNX Runtime when the program is built with it. CUDA is written but was not run on a graphics card.

A person types "tell me if somebody loiters for more than 5 minutes". A small language model trained here understands the request, a program decides it from the pictures and data of the cameras, and the answer goes back to the program that asked. The first such program is the browser extension [wisenet-camera-discovery](https://github.com/melchi45/wisenet-camera-discovery).

## 10.1 Who does what

```mermaid
sequenceDiagram
    participant U as User
    participant W as wisenet-camera-discovery (MCP client)
    participant N as nn_mcp (MCP server)
    participant L as language model
    participant O as ONNX Runtime
    U->>W: request in the prompt panel
    W->>N: tools/call analyze {request, cameras: [picture, objects]}
    N->>L: request, with names and times replaced
    L-->>N: loiter person $1
    N->>O: pictures without objects
    O-->>N: people and vehicles
    N-->>W: {understood, results}
    W-->>U: answer, boxes, events
    loop while the request goes on
        W->>N: analyze {session, cameras}
        N-->>W: results
    end
```

**How to read it.** The request starts at the camera program, so that one is the MCP *client* and `nn_mcp` is the *server*. Claude Desktop and other MCP clients can use the same server.

- The **language model only chooses**: what to look for, of which objects, on which cameras, for how long. It never counts and never sees a picture (chapters 6.38–6.42 say why).
- **Code decides**: counts, times and likeness are computed from the objects.
- **ONNX models see**: they turn a picture into objects. A client that already has objects (the extension does) sends them and no model is needed.

## 10.2 Requests

| Kind | Example | Answer |
|---|---|---|
| `find` | "영상에 사람이 있는 영상을 분석해줘", "which cameras show a car" | the cameras with such objects |
| `count` | "how many people are there" | a number per camera |
| `loiter` | "특정 사람이 5분 이상 배회하는지 확인해줘" | those who stay that long; goes on until stopped |
| `same` | "카메라 A의 사람이 다른 카메라에도 있는지 확인해줘" | who looks alike elsewhere, with a likeness; goes on until stopped |
| `none` | anything else | "not understood", never a guess |

`same` compares vectors of clothes and shape that the client sends. It suggests; it does not identify anybody, and no names or faces are used.

Requests are read by the language model of section 10.5, or without one by keywords (`choose_by_keywords`, `src/analyst/request.cpp`). Before that, `prepare_request` replaces the names of cameras by `@1` and times by `$1`; after it, `read_choice` puts them back. "Camera A" and "카메라 1" mean the first camera of the list when no name fits. A choice that is not one of the known forms is never acted on.

## 10.3 Protocol

`nn_mcp` is an MCP server over stdin and stdout: one JSON-RPC message per line. Tools:

| Tool | Arguments | Result (`structuredContent`) |
|---|---|---|
| `analyze` | `request` or `session`; `cameras`: `id`, `name`, `time` (ms), `picture` (`mimeType` `image/jpeg`, `data` in base64; looked at when there are no `objects`), `objects` with `type`, `confidence`, `x`, `y`, `width`, `height` (parts of the picture), `track`, `vector` | `understood` (`kind`, `object`, `camera`, `seconds`), `continues`, `session`, `needsVectors`, `cameras` with `count` and `matches` (the object, `id`, `seconds`, `new`, `likeness`, `like`) |
| `stop` | `session` | `stopped` |
| `status` | – | `version`, what it understands with, whether it can read pictures |

```bash
printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"analyze","arguments":{"request":"how many people","cameras":[{"id":"gate","objects":[{"type":"person","x":0.1,"y":0.1,"width":0.1,"height":0.3}]}]}}}' | ./build/bin/nn_mcp
```

| Option | Meaning |
|---|---|
| `--model models/requests.ckpt` | read requests with the language model (section 10.5) |
| `--detector yolox_nano.onnx` | look at pictures (section 10.6) |
| `--device auto`, `cpu`, `cuda` | where the detector runs |

A model or detector that can't be used is reported on stderr, and the server goes on without it; `status` tells what it has. For Claude Desktop and other MCP clients: a server with the command `nn_mcp` and these options.

## 10.4 Following people

A session (`src/analyst/analyst.cpp`) keeps who it saw. An object continues the one with the same `track` of the client; without one, the nearest within one height of the box. Someone not seen for 10 seconds has left, and the time starts again. `same` keeps vectors for an hour and adds up those of one person. At most 16 sessions; one that is not used for 10 minutes ends. Everything is in memory.

Limits: 64 cameras, 300 objects a camera, 64 MB a message.

## 10.5 The model that reads requests

`models/requests.ckpt` (1.6 MB) is a GPT of chapter 4 with 3 layers, 4 heads, 96 dimensions and a character tokenizer: 409,440 parameters. It reads the prepared request and writes the choice, such as `loiter person @1 $1`, one character at a time and always the likeliest. `complete_choice` only accepts one of the known forms; anything else counts as "no answer", and the keywords are asked.

It was trained on 60,000 synthetic requests, half Korean and half English (`tools/request_tasks.py`), which put together kinds, objects, places, times and ways of asking, with spelling mistakes and sentences about other things (`none`).

```bash
python3 tools/request_tasks.py requests --train 60000 --val 1000
./build/bin/gpt_train --chat requests_train.jsonl --chat-val requests_val.jsonl --block 112 \
    --layers 3 --heads 4 --embd 96 --batch 64 --steps 3000 --lr 2e-3 --dropout 0.1 --save requests.ckpt
./build/bin/request_eval --set eval/camera_requests.jsonl --model requests.ckpt --show
```

Measured on the 101 requests of `eval/camera_requests.jsonl`, written by hand and left out of the training data:

| Reader | Right | Time each |
|---|---|---|
| keywords | 79 (78.2 %) | – |
| model | 96 (95.0 %) | 1.7 ms |

Validation loss on held-out synthetic requests: 0.0027, 497 of 500 answers exactly right. Training took about 22 minutes on 4 CPU cores.

- **The model is the default** when its file is given, because it reads more of them. `ctest` (`request_model`) fails below 90 %.
- The same hand wrote the generator and the 101 requests, and one keyword was corrected after looking at them. What real people type will be read less well than this. Add requests that went wrong to the set.
- A misread request does no harm: nothing is changed anywhere, and the answer says what was understood ("Watching: person that stays for more than 5 min").

## 10.6 Pictures

With `-DNN_USE_ONNX=ON`, `src/analyst/detector.cpp` finds people and vehicles in a picture with a YOLOX model in the ONNX format and [ONNX Runtime](https://onnxruntime.ai/) 1.26. The normal build has no such dependency.

```bash
# unpack a release of ONNX Runtime for your system first
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNN_USE_ONNX=ON -DONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-1.26.0
cmake --build build --parallel
./build/bin/nn_mcp --model models/requests.ckpt --detector yolox_nano.onnx
```

- **Only when needed**: the request is read first. Pictures are not looked at when it is not understood, and when it names a camera only that camera's picture is (`same` compares, so it needs all).
- **JPEG**: `src/analyst/picture.cpp` reads baseline JPEG, which cameras and browsers write; progressive ones are refused. Sizes are checked before memory is taken.
- **Shrinking**: the mean over the covered area. Bilinear shrinking found 21 of 27 people in a large street picture, the area mean 27 of 27, as the Python reference did.
- **CUDA**: `--device cuda` needs the GPU package of ONNX Runtime with CUDA and cuDNN. `auto` takes the processor when that does not start. Not run on a graphics card yet.

Packages for Windows and Linux with the program, the model and ONNX Runtime are built by `.github/workflows/nn-mcp.yml` and attached to releases. For the extension they belong into the folder `nn-analysis` of its data folder; the README.txt of the package names it.
