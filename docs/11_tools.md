# 11. Tools a language model may call

> **Status (2027-01-01):** the registry, two tools and `tool_run` work (milestone M7 step 2, [ROADMAP.md](../ROADMAP.md)). The language model does not call them yet, except for the calculator of chapter 6.40; that is step 3.

A small language model is bad at arithmetic and cannot see. A program is good at both. So the model should only *choose* a tool and put its result into a sentence, while the tool does the work. This chapter describes the list of tools and how to try one alone.

## 11.1 Who does what

```mermaid
flowchart TD
    A["1 - You start tool_run with the name of a tool<br/>and a text or a picture"] --> B{"2 - Is the tool<br/>in the registry?"}
    B -->|"no"| X["Stop with a message"]
    B -->|"yes"| C{"3 - Are the inputs<br/>of the right type?"}
    C -->|"no"| X
    C -->|"yes"| D["4 - The tool works"]
    D --> E["calc<br/>computes an expression"]
    D --> F["detect<br/>finds people and vehicles<br/>with an ONNX model"]
    E --> G{"5 - Is the result<br/>one short line of text?"}
    F --> G
    G -->|"no"| X
    G -->|"yes"| H["6 - The result<br/>391, or: 3 persons, 1 bus"]
```

**How to read it.** Start at the top. A diamond is a question; the answer decides where to go. Everything that goes wrong ends in the same box: a message and no result.

- **The registry (2)** is a list of permitted tools, like the list of services at a counter. What is not on it cannot be ordered. This matters because later a language model places the orders, and a model can write anything.
- **The types (3).** A tool says what it takes: a *text* or an *image*. A calculator never gets a picture.
- **The work (4)** is ordinary code. `calc` uses the calculator of chapter 6.40. `detect` uses the detector of chapter 10.6.
- **The result (5, 6)** must fit into a sentence: one line, at most 200 bytes, without `<<` and `>>`. These marks will show where a call begins and ends in the model's text, so a result must not contain them.

## 11.2 Trying a tool

```bash
./build/bin/tool_run --list
./build/bin/tool_run --tool calc --text "17*23"          # 391

# with ONNX Runtime (build as in chapter 10.6)
./build/bin/tool_run --tool detect --image street.jpg --detector yolox_nano.onnx    # 3 persons, 1 bus
```

| Option | Meaning |
|---|---|
| `--list` | the tools, their inputs and what they do |
| `--tool NAME` | the tool to run |
| `--text TEXT`, `--image FILE` | its input; images are baseline JPEG, at most 64 MB |
| `--detector FILE` | a YOLOX model; adds the tool `detect` |
| `--device auto`, `cpu`, `cuda` | where the detector runs |

The result is one line on stdout. Errors go to stderr with exit code 1. `detect` names the types always in the same order (person, bicycle, car, motorcycle, bus, truck) and says `nothing` when none is there.

## 11.3 In code

```cpp
ToolRegistry registry;                                   // nn/tools/registry.h
registry.add(calculator_tool());
registry.add(detect_tool(std::make_shared<Detector>("yolox_nano.onnx", "auto")));   // nn/tools/detect.h
std::string answer = registry.run("calc", {ToolValue::of(std::string("17*23"))});   // "391"
```

A tool of your own is a `Tool` with a name, a description, its inputs and a function. `detect_tool` is in the library `nn_detector`, so that `nn` itself has no dependency.

## 11.4 Measured

`tool_run --tool detect` against `tools/detect_reference.py`, which was written separately with onnxruntime, libjpeg and Pillow. YOLOX-nano, ONNX Runtime 1.26, processor only. The pictures are examples of other projects and are not part of this repository.

| Picture | `tool_run` | Reference |
|---|---|---|
| YOLOX `dog.jpg` | 1 bicycle, 1 car | the same |
| Darknet `person.jpg` | 1 person | the same |
| Darknet `horses.jpg` | nothing | the same |
| Ultralytics `bus.jpg` | 3 persons, 1 bus | the same |
| Ultralytics `zidane.jpg` | 2 persons | the same |
| OpenCV `basketball1.png` (as JPEG) | 2 persons | the same |
| MMDetection `large_image.jpg` | 4 cars, 1 bus | the same |
| MMDetection `demo.jpg` | **10 cars** | **9 cars** |

- **The numbers of people are equal on all eight pictures**, which was the exit criterion. Vehicles are equal on seven.
- **The difference is one car at the limit.** Only objects with a confidence of at least 0.4 count. That small, distant car has 0.415 here and just under 0.4 in the reference, because the two programs shrink the picture with slightly different rounding. With a limit of 0.35 both count 10.
- **The model misses things.** These tables compare two programs with the same model, not the program with the truth. YOLOX-nano is the smallest of its family: a count is a good hint and no proof.

`ctest` checks the registry and the wording (`test_tools`) and runs the program (`tool_run_calc`, `tool_run_unknown`). `.github/workflows/nn-mcp.yml` runs `detect` on a real picture on Windows and Linux.
