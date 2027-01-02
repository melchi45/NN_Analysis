# 11. Tools a language model may call

> **Status (2027-01-01):** the registry, two tools, `tool_run` and calls from `lm_chat` work (milestone M7 steps 2 to 4, [ROADMAP.md](../ROADMAP.md)). Rules choose the tool and a small model words the answer, because the model alone is not reliable enough yet (section 11.7).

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

`ctest` checks the registry, the wording and the calls (`test_tools`: among others, models that answer with random characters, with three tokenizers, must only ever write calls that exist) and runs the program (`tool_run_calc`, `tool_run_unknown`). `.github/workflows/nn-mcp.yml` runs `detect` on a real picture on Windows and Linux.

## 11.5 Where ONNX runs, and how it is related to this program

"ONNX" is two things. A `.onnx` **file** is a trained network in a common format, here YOLOX-nano, which was trained elsewhere. **ONNX Runtime** is a library that calculates such a file. The question is how much of that is part of this C++ program.

```mermaid
flowchart LR
    subgraph P["One process: tool_run, nn_mcp or lm_chat"]
        direction TB
        subgraph OWN["Code of this project (C++)"]
            J["decode_jpeg, resize<br/>picture to numbers"]
            L["MiniGPT<br/>the language model"]
            R["read_yolox<br/>numbers to boxes"]
            D["describe_objects<br/>3 persons, 1 bus"]
        end
        subgraph ORT["ONNX Runtime, a library"]
            S["Session::Run<br/>calculates YOLOX"]
        end
    end
    F[("yolox_nano.onnx<br/>a file from elsewhere")] --> S
    J --> S
    S --> R
    R --> D
    L ~~~ J
```

**How to read it.** The outer frame is one running program. The inner frames say who wrote the code. The arrows are the way of a picture.

- **ONNX really runs inside the C++ program.** There is no Python, no second program and no network. `Detector::find` calls `Session::Run` like any other function.
- **The connection is narrow.** Only one file, `src/analyst/detector.cpp`, uses ONNX Runtime. It is compiled in with `-DNN_USE_ONNX=ON`; the normal build does not contain it.
- **The language model has nothing to do with ONNX.** It is calculated by this project's own code (chapters 2 to 4), also when both are in the same program.

Checked on a Linux build, processor only, 2 cores, median of 15 runs, YOLOX-nano (416 × 416 pixels):

| What | Result |
|---|---|
| Programs linked with ONNX Runtime | with the option: `tool_run`, `nn_mcp`, `lm_chat`; without it: none |
| Start: reading the model file | 45 ms, once |
| A picture of 810 × 1080: decode the JPEG | 23 ms, own code |
| shrink it and read the boxes | 6 ms, own code |
| calculate the network | **18 ms, ONNX Runtime** |

So ONNX Runtime does the seeing, and takes about 40 % of the time of one picture. The rest is own code around it.

## 11.6 Connecting the language model and ONNX

There are several ways to let a language model and an ONNX model work together:

| Way | How | For | Against | Decision |
|---|---|---|---|---|
| A. Code in between | the language model only chooses a task; a program runs ONNX and writes the answer in a fixed form | nothing can be invented; easy to test | only tasks that were foreseen | **in use**: `nn_mcp` (chapter 10) |
| B. Tool call | while writing, the model calls `detect`; the program runs ONNX and puts the result into the text | free questions and sentences; a new ONNX model is one more tool | the model must learn when to call, and could still miscopy the result | **in use**: `lm_chat` (this section) |
| C. Picture as input | an ONNX model turns the picture into numbers that go straight into the GPT | questions that nobody foresaw ("what is the man holding?") | needs many pictures with texts for training, and a larger model | later, if A and B are not enough |
| D. The GPT as an ONNX file too | ONNX Runtime calculates both | one engine | gives up the own engine, which this project is about; does not connect anything by itself | no |

**A for watching cameras, B for conversations.** Both use the same `Detector`, so they see the same things. C can be added later without changing A or B.

### One answer, step by step

```mermaid
sequenceDiagram
    autonumber
    actor You
    participant App as lm_chat<br/>(the program)
    participant GPT as MiniGPT<br/>(the language model)
    participant Calls as ToolCalls<br/>(the referee)
    participant Tool as detect<br/>(ONNX Runtime)

    You->>App: "How many people?" + street.jpg
    App->>GPT: [@1 image] How many people?
    Note over GPT: knows only that there is<br/>a picture with the name @1
    GPT->>Calls: I see <<
    Note over Calls: from here on only the letters of<br/>calls that exist are allowed
    GPT->>Calls: detect(@1)=
    Calls->>Tool: picture 1
    Tool-->>Calls: 3 persons, 1 bus
    Calls-->>GPT: 3 persons, 1 bus>>
    Note over GPT: reads the result and goes on writing
    GPT-->>App: 3 people.
    App-->>You: I see 3 people.<br/>[detect(@1): 3 persons, 1 bus]
```

**How to read it.** Time runs from top to bottom. What the model writes in the end is `I see <<detect(@1)=3 persons, 1 bus>>3 people.` You see it without the part between the marks.

- **Names instead of files (2).** The model never sees the picture or its file name. The program calls it `@1`. Small models copy badly (chapter 6.42), and two characters are hard to get wrong.
- **The referee (3, 4).** After `<<` the program removes every next character that does not lead to a call that exists. Whatever the model "wants", it cannot call an unknown tool or a picture that is not there. This needs no training.
- **Only now ONNX runs (5, 6).** A question that needs no picture costs no time for one. The result of a picture is kept, so a second call is free.
- **The result comes from the tool (7).** If the tool fails, the program writes `error`, so that the model does not fill in a number of its own.
- **You can check (9).** The tool's own words are shown below the answer, because the model might still copy them wrongly into its sentence.

```bash
# with ONNX Runtime (chapter 10.6)
./build/bin/lm_chat --ckpt models/tools.ckpt --detector yolox_nano.onnx --image street.jpg --ask "How many people are in the picture?"
```

`--image a.jpg,b.jpg` gives two pictures, `@1` and `@2`. `--show-calls` prints the answer with its calls. The calculator works beside it (`--calculator`) and keeps its form `<<7+5=`. In code: `ToolCalls` (`nn/tools/calls.h`), given to `chat_reply` or `generate_chat_answers`. The checkpoint's tokenizer must know the characters of the calls; otherwise the program says so and stops.

### The calculator gives the same answers as before

The exit criterion of step 3 was that the results of chapters 6.40 and 6.41 do not change. Their checkpoints (GPT-2 and KoGPT2, about 500 MB each) are not in this repository, so the program before and after the change was compared on a small model: 364,320 parameters, trained for 2,500 steps on the arithmetic of `tools/skill_tasks.py --calculator` mixed with questions about pictures.

| Run, 212 held-out arithmetic requests | Right | Before and after |
|---|---|---|
| without the calculator | 39 | identical files |
| `--calculator` | 161 (206 calls) | identical files |
| `--calculator --check-calls` | 164 (17 calls repaired) | identical files |
| `--calculator --no-repeat-ngram 4` | 161 | identical files |
| both request sets of `eval/`, `--calculator` | – | identical files |

Without tools the new code is not entered, so the same is expected of the large models. Running them again is left to whoever has the checkpoints.

### Does it work with a real ONNX model?

The same small model had seen 3,000 made-up questions of the form `[@1 image] How many cars are there?` with made-up results, and never a picture. With `--detector` it answered two questions (people, cars) about each of four of the pictures of section 11.4. All eight answers state what the detector found, for example `I see 3 people.` with `[detect(@1): 3 persons, 1 bus]` below. Without `--detector`, the same model invents a result: `<<detect(@1)=11 bicycles, 11 buses, 11 trucks>>`. This is why the program and not the model must write it.

Eight questions in the wording of the training data are a check that the parts fit together. They do not measure how well a model decides; that is step 4.

### Found on the way

- **`nn_mcp` looked too early (fixed).** It used to calculate all pictures before it read the request. Now it reads first and looks only at the pictures it needs. With 8 cameras (2 cores, the whole program from start to end, median of 7 runs): a request that it does not understand takes 96 ms instead of 450 ms, one that names a camera 136 ms instead of 441 ms. A request about all cameras takes as long as before (about 0.4 s).

The picture above shows the way in which the model itself calls (`--choose model`). By default rules choose the call before the model writes; why is the subject of the next section.

## 11.7 Who should choose the tool?

Calling a tool takes a decision first: does this request need one, and which? "How many cars are there?" needs the detector, "How many wheels does a car have?" does not. Two ways were compared:

- **Rules**: known words. `choose_tools_by_keywords` uses the word lists that `nn_mcp` already had, and a few signs of arithmetic.
- **A model**: a GPT with 772,736 parameters and a character tokenizer, trained on 200,000 synthetic conversations in Korean and English (`tools/tool_tasks.py`).

Two sets of requests were written by hand, half Korean and half English, half needing a tool. `eval/tool_requests.jsonl` (120) was written before the rules were put together and before any training data. The data were then revised once after looking at errors on it, so `eval/tool_requests_2.jsonl` (60) was written after that and before the model was measured. `tool_eval` runs them without ONNX: the sets say what the detector would answer.

| | Right tool, set 1 | set 2 | both | Called without need, both |
|---|---|---|---|---|
| Goal of step 4 | | | ≥ 95 % | ≤ 2 % |
| Rules | 43 of 60 | 25 of 30 | 68 of 90 (75.6 %) | **6 of 90 (6.7 %)** |
| Model | 47 of 60 | 21 of 30 | 68 of 90 (75.6 %) | 9 of 90 (10.0 %) |

**The goal is not reached by either.** The model finds as many as the rules and calls more often without need. The plan said that the rules are the default if they are as good, so they are: the program makes the call, puts the result at the beginning of the answer, and the model goes on from there. `--choose model` lets the model decide.

What the three trainings showed:

- **Made-up requests are easy, real ones are not.** On 600 held-out requests of the generator the last model picks the right tool in 349 of 350 cases. On requests written by a person it is about three of four. It has learned the sentences of the generator and not what the words mean. A model that small, trained from nothing, has never read any other text.
- **Do not train on what the program writes.** In `<<detect(@1)=3 persons, 1 car>>` the result is random for the model. Learning to guess it wastes most of the effort. `gpt_train --skip-results` leaves the results out of the loss.
- **The same sentence with another noun teaches the noun.** "How many cats do you see?" has to be in the data as often as "How many cars do you see?". Otherwise the model answers to "How many ... do you see?".

Next, if this is to become better: a model that has read much text before (GPT-2 or KoGPT2, chapters 6.18 and 6.25) trained on the same file (section 11.8 does that with one command), and requests that people really typed.

### A sentence that contradicts the tool is not shown

The small model sometimes says "Yes, I see 10 buses" although the tool said `10 cars`. `agrees_with_results` compares the numbers and the "no ..." of the sentence with the result, in both languages. If they do not fit, `lm_chat` shows only the tool's result. With real pictures and the real detector (6 questions about each of the 8 pictures of section 11.4): 40 right sentences, 7 times only the result, once a sentence that is true but answers something else ("Yes, I see 1 bicycle." to "Is there a bus?"), and no wrong number.

The same is done for the calculator in `nn_mcp` (`holds_number`): asked "100 나누기 7은?", the model called `100/7`, got `14.285714`, and wrote "1485입니다". It copies whole numbers well and fractions badly. The sentence has to hold the result, as it is or rounded; otherwise the answer is `100/7 = 14.285714`. `lm_chat` shows the sentence as it is. Of 200 made-up sums with numbers up to 300, in both languages, the calculation was right in all, and the sentence of the model wrong in 56: mostly fractions.

A program that asks `analyze` first has to get "not understood" for a sum. The small model of chapter 10 has not learned any and read 15 of these 200 as a search or as watching; `is_sum` now decides that before the model. The choice for the 101 requests of `eval/camera_requests.jsonl` stays the same.

### Doing it again

```bash
python3 tools/tool_tasks.py tools --train 200000 --val 600
./build/bin/gpt_train --chat tools_train.jsonl --chat-val tools_val.jsonl --skip-results --block 160 --layers 3 --heads 4 --embd 128 \
    --batch 32 --steps 7500 --eval-every 250 --eval-answers 1 --lr 2e-3 --dropout 0.05 --save tools.ckpt      # 45 minutes on 2 cores
./build/bin/tool_eval --set eval/tool_requests_2.jsonl --ckpt tools.ckpt --show
```

`models/tools.ckpt` (3.1 MB) is the result of these commands. Its answer to anything that needs no tool is that it can count people and vehicles and calculate; it is no general chat model.

## 11.8 The same with GPT-2 and KoGPT2

> **Status (2027-01-02):** the script is tested with tiny made-up models. It has not run with the real ones yet: they need a graphics card. There are no results here until then.

The model of section 11.7 has read nothing but made-up sentences. GPT-2 (English) and KoGPT2 (Korean) have read much real text before. Whether that helps them to understand requests in words they were not trained on is the open question. One command answers it for both:

```powershell
py -3 tools/train_tools.py --smoke                    # first: everything with tiny models, about 10 seconds, no download
py -3 tools/train_tools.py gpt2 kogpt2 --download     # then the real ones
```

```mermaid
flowchart TD
    A["1 - Fetch the weights<br/>into external/"] --> B["2 - Convert them into<br/>a checkpoint"]
    B --> C["3 - Make up 60,000<br/>conversations"]
    C --> D["4 - Train, 4,000 steps"]
    D --> S{"Stopped<br/>on the way?"}
    S -->|"yes: start the same<br/>command again"| D
    S -->|"no"| E["5 - Ask the 180<br/>hand-written requests"]
    E --> F["6 - report.md:<br/>model against rules"]
```

**How to read it.** From top to bottom; a step that is done is not repeated.

- **Steps 1 and 2** bring a model that somebody else trained into the format of this program. Without `--download` nothing is fetched; files already in `external/gpt2` and `external/kogpt2` are used. KoGPT2 needs the Python packages `torch` and `safetensors` once, for the conversion.
- **Step 3** uses the same generator as section 11.7. The requests of step 5 are left out of it.
- **Step 4** is the long one. By the speed measured in chapter 6.40 (about 4,000 tokens/s on an RTX 2000 Ada) it should take about 40 minutes a model. Every 250 steps the whole state is saved, so the computer may be switched off in between.
- **Step 5** is the measurement of section 11.7, for Korean and English apart, as GPT-2 knows hardly any Korean and KoGPT2 little English.
- **Step 6** names the winner. Only a model that is right more often *and* calls without need no more often than the rules counts as better; the goal stays 95 % and 2 %.

Everything is written to `out/train_tools`: `report.md`, and for each model its checkpoint `tools.ckpt`, the training log and every wrong answer. It needs about 4 GB of disk space a model. `--init-from FILE` starts from another checkpoint, for example the chat models of chapters 6.23 and 6.25; `--help` lists the rest.

**Licence.** KoGPT2 is CC BY-NC-SA 4.0. A model trained from it may not be used commercially and must not be put into `models/` or into the packages of `nn_mcp` (chapter 9.3).

**Checked with the tiny models** (one layer, 132,160 and 156,928 parameters, the file formats and tokenizers of the real ones): a run that was stopped and went on gives the same checkpoint, byte for byte, as one without a stop. Trained longer (2,500 steps), both begin to call tools: 55 and 60 of 90 right, from 0. `ctest` runs `--smoke` on all systems that have Python (`train_tools_smoke`).
