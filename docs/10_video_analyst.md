# 10. Video analysis on request (MCP)

> **Status (2027-01-01):** requests by keywords on objects sent as JSON work (step 1). The language model and pictures (steps 2 and 3 of milestone M8, [ROADMAP.md](../ROADMAP.md)) are next.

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

Requests are read by keywords (`choose_by_keywords`, `src/analyst/request.cpp`). Before that, `prepare_request` replaces the names of cameras by `@1` and times by `$1`; after it, `read_choice` puts them back. "Camera A" and "카메라 1" mean the first camera of the list when no name fits. A choice that is not one of the known forms is never acted on.

## 10.3 Protocol

`nn_mcp` is an MCP server over stdin and stdout: one JSON-RPC message per line. Tools:

| Tool | Arguments | Result (`structuredContent`) |
|---|---|---|
| `analyze` | `request` or `session`; `cameras`: `id`, `name`, `time` (ms), `objects` with `type`, `confidence`, `x`, `y`, `width`, `height` (parts of the picture), `track`, `vector` | `understood` (`kind`, `object`, `camera`, `seconds`), `continues`, `session`, `needsVectors`, `cameras` with `count` and `matches` (the object, `id`, `seconds`, `new`, `likeness`, `like`) |
| `stop` | `session` | `stopped` |
| `status` | – | `version`, what it understands with, whether it can read pictures |

```bash
printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"analyze","arguments":{"request":"how many people","cameras":[{"id":"gate","objects":[{"type":"person","x":0.1,"y":0.1,"width":0.1,"height":0.3}]}]}}}' | ./build/bin/nn_mcp
```

For Claude Desktop and other MCP clients: a server with the command `nn_mcp` and no arguments.

## 10.4 Following people

A session (`src/analyst/analyst.cpp`) keeps who it saw. An object continues the one with the same `track` of the client; without one, the nearest within one height of the box. Someone not seen for 10 seconds has left, and the time starts again. `same` keeps vectors for an hour and adds up those of one person. At most 16 sessions; one that is not used for 10 minutes ends. Everything is in memory.

Limits: 64 cameras, 300 objects a camera, 64 MB a message.
