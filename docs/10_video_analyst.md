# 10. Video analysis on request (MCP)

> **Status: design (2027-01-01).** Each section says what is built; the steps are milestone M8 of [ROADMAP.md](../ROADMAP.md).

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

## 10.3 Protocol

MCP over stdin and stdout: one JSON-RPC message per line. Tools: `analyze`, `stop`, `status`. Pictures and objects are used for the answer and then dropped; a session keeps only positions, times and vectors, in memory.
