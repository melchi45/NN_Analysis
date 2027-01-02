function(nn_add_test name lib)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE ${lib})
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  if(MSVC)
    target_compile_options(${name} PRIVATE /W4 /utf-8)
  endif()
  add_test(NAME ${name} COMMAND ${name})
endfunction()

# Unit tests
nn_add_test(test_core nn)
nn_add_test(test_gradcheck nn_f64)   # double precision for finite differences
nn_add_test(test_threads nn)         # every parallel loop, on several threads

# ThreadSanitizer (chapter 7.1): does it see a race of OpenMP threads, and none in correct loops?
if(NN_SANITIZE_THREAD)
  add_executable(race_check race_check.cpp)
  target_link_libraries(race_check PRIVATE OpenMP::OpenMP_CXX)
  add_test(NAME threads_no_false_report COMMAND race_check ok)
  set_tests_properties(threads_no_false_report PROPERTIES ENVIRONMENT "ARCHER_OPTIONS=verbose=1"
    PASS_REGULAR_EXPRESSION "Archer detected OpenMP application with TSan" FAIL_REGULAR_EXPRESSION "WARNING: ThreadSanitizer")
  add_test(NAME threads_race_reported COMMAND race_check race)
  set_tests_properties(threads_race_reported PROPERTIES PASS_REGULAR_EXPRESSION "WARNING: ThreadSanitizer: data race")
endif()

# CUDA backend: cuBLAS vs CPU loops, in float and double (exit code 77 = no GPU).
if(NN_USE_CUDA)
  nn_add_test(test_cuda nn)
  target_include_directories(test_cuda PRIVATE ${PROJECT_SOURCE_DIR}/src)  # device_ops.h
  add_executable(test_cuda_f64 test_cuda.cpp)
  target_link_libraries(test_cuda_f64 PRIVATE nn_f64)
  target_include_directories(test_cuda_f64 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src)
  if(MSVC)
    target_compile_options(test_cuda_f64 PRIVATE /W4 /utf-8)
  endif()
  add_test(NAME test_cuda_f64 COMMAND test_cuda_f64)
  set_tests_properties(test_cuda test_cuda_f64 PROPERTIES SKIP_RETURN_CODE 77)
endif()

# Stage 1: the classic node/link network must still learn iris (>= 95%).
add_test(NAME classic_iris
  COMMAND classic_train --data ${PROJECT_SOURCE_DIR}/data/iris.dat
          --layers 4,5,3 --seed 1 --max-epochs 5000 --target-acc 0.95 --print-every 0
          --save ${CMAKE_CURRENT_BINARY_DIR}/classic_iris.net
          --log ${CMAKE_CURRENT_BINARY_DIR}/classic_iris.csv)

# Stage 2: the tensor MLP with the classic settings must reach 95% on iris.
add_test(NAME mlp_iris_classic_settings
  COMMAND mlp_train --data ${PROJECT_SOURCE_DIR}/data/iris.dat --layers 4,5,3
          --epochs 300 --target-acc 0.95 --seed 1
          --log ${CMAKE_CURRENT_BINARY_DIR}/mlp_iris.csv)

# Stage 3: modern settings (ReLU, softmax cross-entropy, AdamW, mini-batches).
add_test(NAME mlp_iris_ce_adamw
  COMMAND mlp_train --data ${PROJECT_SOURCE_DIR}/data/iris.dat --layers 4,16,3
          --act relu --loss ce --optim adamw --lr 0.01 --batch 16 --epochs 200
          --standardize --target-acc 0.95 --seed 1
          --log ${CMAKE_CURRENT_BINARY_DIR}/mlp_iris_ce.csv)
add_test(NAME mlp_cross_ce_adamw
  COMMAND mlp_train --data ${PROJECT_SOURCE_DIR}/data/cross.dat --layers 2,16,16,2
          --act tanh --loss ce --optim adamw --lr 0.01 --batch 20 --epochs 400
          --standardize --target-acc 0.95 --seed 1
          --log ${CMAKE_CURRENT_BINARY_DIR}/mlp_cross_ce.csv)

# Stage 4: tokenizer / batching / checkpoint unit tests
nn_add_test(test_lm nn)
set_tests_properties(test_lm PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

# Stage 4: the character MLP must learn the sample text well below the
# uniform-guess loss ln(V) (~3.8 for this text).
add_test(NAME charlm_sample_text
  COMMAND charlm_train --text ${PROJECT_SOURCE_DIR}/data/sample.txt --steps 1500
          --eval-every 500 --target-val-loss 2.3 --sample-tokens 100 --seed 1
          --save ${CMAKE_CURRENT_BINARY_DIR}/charlm.ckpt
          --log ${CMAKE_CURRENT_BINARY_DIR}/charlm.csv)
add_test(NAME lm_generate_charlm
  COMMAND lm_generate --ckpt ${CMAKE_CURRENT_BINARY_DIR}/charlm.ckpt --tokens 50)
set_tests_properties(lm_generate_charlm PROPERTIES DEPENDS charlm_sample_text)

# Stage 5: a tiny GPT must learn the sample text (ln V = 3.89).
add_test(NAME gpt_sample_text
  COMMAND gpt_train --text ${PROJECT_SOURCE_DIR}/data/sample.txt
          --block 32 --layers 2 --heads 2 --embd 32 --batch 8 --steps 300
          --lr 0.003 --warmup 30 --eval-every 100 --eval-batches 4
          --sample-tokens 80 --target-val-loss 2.6 --seed 1
          --save ${CMAKE_CURRENT_BINARY_DIR}/gpt.ckpt
          --log ${CMAKE_CURRENT_BINARY_DIR}/gpt.csv)
add_test(NAME lm_generate_gpt
  COMMAND lm_generate --ckpt ${CMAKE_CURRENT_BINARY_DIR}/gpt.ckpt --tokens 50 --top-k 5)
set_tests_properties(lm_generate_gpt PROPERTIES DEPENDS gpt_sample_text)

# Mixed precision: the same model with bf16 and fp16 products must learn as well.
foreach(prec bf16 fp16)
  add_test(NAME gpt_sample_text_${prec}
    COMMAND gpt_train --text ${PROJECT_SOURCE_DIR}/data/sample.txt
            --block 32 --layers 2 --heads 2 --embd 32 --batch 8 --steps 300
            --lr 0.003 --warmup 30 --eval-every 100 --eval-batches 4
            --sample-tokens 80 --target-val-loss 2.6 --seed 1 --precision ${prec}
            --save ${CMAKE_CURRENT_BINARY_DIR}/gpt_${prec}.ckpt
            --log ${CMAKE_CURRENT_BINARY_DIR}/gpt_${prec}.csv)
endforeach()

# A separate validation file (--val-text) with the byte-level BPE.
add_test(NAME gpt_val_text_bytebpe
  COMMAND gpt_train --text ${PROJECT_SOURCE_DIR}/data/sample.txt
          --val-text ${PROJECT_SOURCE_DIR}/data/sample.txt --tokenizer bytebpe --vocab 320
          --block 32 --layers 2 --heads 2 --embd 32 --batch 8 --steps 100 --warmup 10
          --eval-every 50 --eval-batches 2 --sample-tokens 20 --seed 1
          --save ${CMAKE_CURRENT_BINARY_DIR}/gpt_valtext.ckpt
          --log ${CMAKE_CURRENT_BINARY_DIR}/gpt_valtext.csv)
set_tests_properties(gpt_val_text_bytebpe PROPERTIES
  PASS_REGULAR_EXPRESSION "tokenizer bytebpe, vocabulary 320, [0-9.]+ characters/token; tokens train [0-9]+ / val [0-9]+")

# lm_eval: exact held-out loss of both checkpoints on the training split.
add_test(NAME lm_eval_gpt
  COMMAND lm_eval --ckpt ${CMAKE_CURRENT_BINARY_DIR}/gpt.ckpt
          --text ${PROJECT_SOURCE_DIR}/data/sample.txt --val-fraction 0.1 --stride 16)
set_tests_properties(lm_eval_gpt PROPERTIES DEPENDS gpt_sample_text
  PASS_REGULAR_EXPRESSION "bits per char")
add_test(NAME lm_eval_charlm
  COMMAND lm_eval --ckpt ${CMAKE_CURRENT_BINARY_DIR}/charlm.ckpt
          --text ${PROJECT_SOURCE_DIR}/data/sample.txt --val-fraction 0.1)
set_tests_properties(lm_eval_charlm PROPERTIES DEPENDS charlm_sample_text
  PASS_REGULAR_EXPRESSION "bits per char")

# M6 phase 1: chat fine-tuning. Two synthetic tasks, a tiny GPT trained on
# the answer tokens only must answer most unseen validation requests exactly.
# Learning rate 0.002 and 3000 steps: at 0.003 some seeds (and some
# compilers' rounding) stall at a validation loss near 0.2 and stay below 0.9
# (66-100 % over six seeds). After 2000 steps at 0.002 the upper-case task is
# not always learned yet (86-100 % over six seeds with GCC and with MSVC);
# after 3000 steps all six seeds reach 95-100 % with both compilers.
add_test(NAME chat_tasks_generate
  COMMAND chat_tasks --out ${CMAKE_CURRENT_BINARY_DIR}/ctasks --tasks upper,reverse
          --train 3000 --val 100 --test 100 --min-len 3 --max-len 5 --seed 1)
add_test(NAME gpt_chat_sft
  COMMAND gpt_train --chat ${CMAKE_CURRENT_BINARY_DIR}/ctasks_train.jsonl
          --chat-val ${CMAKE_CURRENT_BINARY_DIR}/ctasks_val.jsonl
          --block 24 --layers 2 --heads 2 --embd 64 --batch 32 --steps 3000
          --lr 0.002 --warmup 50 --eval-every 500 --eval-batches 2 --eval-answers 100
          --target-exact 0.9 --seed 1
          --save ${CMAKE_CURRENT_BINARY_DIR}/chat.ckpt
          --log ${CMAKE_CURRENT_BINARY_DIR}/chat.csv)
set_tests_properties(gpt_chat_sft PROPERTIES DEPENDS chat_tasks_generate)
add_test(NAME lm_chat_eval
  COMMAND lm_chat --ckpt ${CMAKE_CURRENT_BINARY_DIR}/chat.ckpt
          --eval ${CMAKE_CURRENT_BINARY_DIR}/ctasks_test.jsonl --show 3)
add_test(NAME lm_chat_ask
  COMMAND lm_chat --ckpt ${CMAKE_CURRENT_BINARY_DIR}/chat.ckpt --ask "upper: abc")
set_tests_properties(lm_chat_eval lm_chat_ask PROPERTIES DEPENDS gpt_chat_sft)
# M6 phase 5: the fixed request sets. Every reference passes its own checks,
# and a model (here the tiny one above, which knows none of the answers) can
# be scored on them with a JSON report.
foreach(lang en ko)
  add_test(NAME request_set_${lang}
    COMMAND lm_chat --eval-set ${PROJECT_SOURCE_DIR}/eval/requests_${lang}.jsonl --check-set)
  set_tests_properties(request_set_${lang} PROPERTIES
    PASS_REGULAR_EXPRESSION "100 requests, 6 categories, 83 checked, 17 open; 0 references fail")
endforeach()
add_test(NAME lm_chat_eval_set
  COMMAND lm_chat --ckpt ${CMAKE_CURRENT_BINARY_DIR}/chat.ckpt
          --eval-set ${PROJECT_SOURCE_DIR}/eval/requests_en.jsonl --max-tokens 8 --show 0
          --report-out ${CMAKE_CURRENT_BINARY_DIR}/eval_report.json
          --answers-out ${CMAKE_CURRENT_BINARY_DIR}/eval_answers.jsonl)
set_tests_properties(lm_chat_eval_set PROPERTIES DEPENDS gpt_chat_sft
  PASS_REGULAR_EXPRESSION "all +100 ")
# The calculator loop on a model that writes no calls (calculator.h).
add_test(NAME lm_chat_calculator
  COMMAND lm_chat --ckpt ${CMAKE_CURRENT_BINARY_DIR}/chat.ckpt
          --eval-set ${PROJECT_SOURCE_DIR}/eval/requests_en.jsonl --max-tokens 8 --show 0 --calculator)
set_tests_properties(lm_chat_calculator PROPERTIES DEPENDS gpt_chat_sft
  PASS_REGULAR_EXPRESSION "calculator: [0-9]+ results appended")
# Fine-tuning a plain-text checkpoint: the chat tokens are added to its vocabulary.
add_test(NAME gpt_chat_init_from
  COMMAND gpt_train --init-from ${CMAKE_CURRENT_BINARY_DIR}/gpt.ckpt
          --chat ${CMAKE_CURRENT_BINARY_DIR}/ctasks_train.jsonl --batch 8 --steps 20
          --eval-every 10 --eval-batches 2 --eval-answers 10 --seed 1
          --save ${CMAKE_CURRENT_BINARY_DIR}/chat_init.ckpt
          --log ${CMAKE_CURRENT_BINARY_DIR}/chat_init.csv)
set_tests_properties(gpt_chat_init_from PROPERTIES DEPENDS "gpt_sample_text;chat_tasks_generate")
# M6 phase 2: DPO pairs from the mistakes of the barely trained chat_init.ckpt
# (a well-trained model may make none), then a few DPO steps on them.
add_test(NAME lm_chat_pairs
  COMMAND lm_chat --ckpt ${CMAKE_CURRENT_BINARY_DIR}/chat_init.ckpt
          --eval ${CMAKE_CURRENT_BINARY_DIR}/ctasks_train.jsonl --limit 200 --max-tokens 16 --show 0
          --pairs-out ${CMAKE_CURRENT_BINARY_DIR}/cpairs.jsonl)
set_tests_properties(lm_chat_pairs PROPERTIES DEPENDS gpt_chat_init_from
  PASS_REGULAR_EXPRESSION "wrote [0-9][0-9]+ preference pairs")
add_test(NAME dpo_train_steps
  COMMAND dpo_train --ckpt ${CMAKE_CURRENT_BINARY_DIR}/chat_init.ckpt
          --pairs ${CMAKE_CURRENT_BINARY_DIR}/cpairs.jsonl --batch 4 --steps 20 --eval-every 10
          --beta 0.5 --lr 1e-4 --sft-weight 1
          --save ${CMAKE_CURRENT_BINARY_DIR}/dpo.ckpt --log ${CMAKE_CURRENT_BINARY_DIR}/dpo.csv)
set_tests_properties(dpo_train_steps PROPERTIES DEPENDS lm_chat_pairs
  PASS_REGULAR_EXPRESSION "best val loss [0-9.]+ at step")
# Continued pre-training on plain text with a training window shorter than the
# checkpoint's block size (how GPT-2 is fine-tuned in chapter 6.21).
add_test(NAME gpt_init_from_short_window
  COMMAND gpt_train --init-from ${CMAKE_CURRENT_BINARY_DIR}/gpt.ckpt
          --text ${PROJECT_SOURCE_DIR}/data/sample.txt --block 16 --batch 4 --steps 10
          --eval-every 5 --eval-batches 2 --sample-tokens 20 --seed 1
          --save ${CMAKE_CURRENT_BINARY_DIR}/gpt_short.ckpt
          --log ${CMAKE_CURRENT_BINARY_DIR}/gpt_short.csv)
set_tests_properties(gpt_init_from_short_window PROPERTIES DEPENDS gpt_sample_text
  PASS_REGULAR_EXPRESSION "\\(64 tokens\\) per optimizer step \\(training window shorter than the block size\\)")

# Performance smoke test (the full benchmark is run separately in CI)
add_test(NAME bench_quick COMMAND nn_bench --quick --json ${CMAKE_CURRENT_BINARY_DIR}/bench.json)

# Resume: interrupted + resumed training == uninterrupted training (bit for bit).
# gpt: with --grad-accum 2 --tie-weights --dropout 0.1 --rope (dropout masks
# come from the saved RNG); charlm: BPE tokenizer + accumulation; mlp: epochs.
add_test(NAME gpt_resume_bit_identical
  COMMAND ${CMAKE_COMMAND} -DEXE=$<TARGET_FILE:gpt_train> -DNAME=gpt -DSTOP=60 -DSAVE=1
          "-DARGS=--text|${PROJECT_SOURCE_DIR}/data/sample.txt|--block|16|--layers|1|--heads|2|--embd|16|--batch|4|--steps|120|--warmup|10|--eval-every|20|--eval-batches|2|--grad-accum|2|--tie-weights|--dropout|0.1|--rope|--sample-tokens|0|--seed|3"
          "-DFINAL=best val loss [0-9.]+ at step [0-9]+"
          -DWORK=${CMAKE_CURRENT_BINARY_DIR}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/resume_check.cmake)
# fp16 with a loss scale far too large: the first steps overflow and are
# skipped; the scaler's state must survive the interruption.
add_test(NAME gpt_resume_fp16_bit_identical
  COMMAND ${CMAKE_COMMAND} -DEXE=$<TARGET_FILE:gpt_train> -DNAME=gpt_fp16 -DSTOP=60 -DSAVE=1
          "-DARGS=--text|${PROJECT_SOURCE_DIR}/data/sample.txt|--block|16|--layers|1|--heads|2|--embd|16|--batch|4|--steps|120|--warmup|10|--eval-every|20|--eval-batches|2|--precision|fp16|--loss-scale|1e12|--sample-tokens|0|--seed|3"
          "-DFINAL=best val loss [0-9.]+ at step [0-9]+"
          -DWORK=${CMAKE_CURRENT_BINARY_DIR}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/resume_check.cmake)
add_test(NAME charlm_resume_bit_identical
  COMMAND ${CMAKE_COMMAND} -DEXE=$<TARGET_FILE:charlm_train> -DNAME=charlm -DSTOP=100 -DSAVE=1
          "-DARGS=--text|${PROJECT_SOURCE_DIR}/data/sample.txt|--tokenizer|bpe|--vocab|96|--hidden|64|--batch|16|--steps|200|--eval-every|50|--eval-batches|2|--grad-accum|2|--sample-tokens|0|--seed|4"
          "-DFINAL=best val loss [0-9.]+ at step [0-9]+"
          -DWORK=${CMAKE_CURRENT_BINARY_DIR}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/resume_check.cmake)
add_test(NAME mlp_resume_bit_identical
  COMMAND ${CMAKE_COMMAND} -DEXE=$<TARGET_FILE:mlp_train> -DNAME=mlp -DSTOP=40
          "-DARGS=--data|${PROJECT_SOURCE_DIR}/data/iris.dat|--layers|4,16,3|--act|relu|--loss|ce|--optim|adamw|--lr|0.01|--batch|16|--grad-accum|2|--epochs|80|--standardize|--seed|5"
          "-DFINAL=final accuracy [0-9.]+ .[0-9]+/[0-9]+."
          -DWORK=${CMAKE_CURRENT_BINARY_DIR}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/resume_check.cmake)

# Stage 6 additions: a tiny GPT with RoPE + dropout + BPE must still learn.
add_test(NAME gpt_rope_dropout_bpe
  COMMAND gpt_train --text ${PROJECT_SOURCE_DIR}/data/sample.txt --tokenizer bpe --vocab 128
          --block 32 --layers 2 --heads 2 --embd 32 --batch 8 --steps 300 --lr 0.003
          --warmup 30 --eval-every 100 --eval-batches 4 --rope --dropout 0.1
          --sample-tokens 40 --seed 1
          --save ${CMAKE_CURRENT_BINARY_DIR}/gpt_bpe.ckpt
          --log ${CMAKE_CURRENT_BINARY_DIR}/gpt_bpe.csv)
add_test(NAME lm_generate_batch
  COMMAND lm_generate --ckpt ${CMAKE_CURRENT_BINARY_DIR}/gpt_bpe.ckpt
          --prompts "The |A neuron |Attention " --tokens 30 --top-k 5)
set_tests_properties(lm_generate_batch PROPERTIES DEPENDS gpt_rope_dropout_bpe)

# Byte-level BPE (GPT-2 pre-splitting): a tiny GPT learns, and lm_eval
# scores it per character although tokens may end inside a character.
add_test(NAME gpt_bytebpe
  COMMAND gpt_train --text ${PROJECT_SOURCE_DIR}/data/sample.txt --tokenizer bytebpe --vocab 384
          --block 32 --layers 2 --heads 2 --embd 32 --batch 8 --steps 300 --lr 0.003
          --warmup 30 --eval-every 100 --eval-batches 4 --sample-tokens 40 --seed 1
          --save ${CMAKE_CURRENT_BINARY_DIR}/gpt_bytebpe.ckpt
          --log ${CMAKE_CURRENT_BINARY_DIR}/gpt_bytebpe.csv)
add_test(NAME lm_eval_bytebpe
  COMMAND lm_eval --ckpt ${CMAKE_CURRENT_BINARY_DIR}/gpt_bytebpe.ckpt
          --text ${PROJECT_SOURCE_DIR}/data/sample.txt --val-fraction 0.1)
set_tests_properties(lm_eval_bytebpe PROPERTIES DEPENDS gpt_bytebpe
  PASS_REGULAR_EXPRESSION "bits per char")

# Classic adaptive-steepness network (Steepness.h, ported from VC6)
add_test(NAME classic_steepness_iris
  COMMAND classic_train --algo steepness --data ${PROJECT_SOURCE_DIR}/data/iris.dat
          --layers 4,5,3 --seed 1 --max-epochs 5000 --target-acc 0.95 --print-every 0
          --save ${CMAKE_CURRENT_BINARY_DIR}/classic_steep.net
          --log ${CMAKE_CURRENT_BINARY_DIR}/classic_steep.csv)

# The CUDA DLLs (cudart, cuBLAS) are not copied next to the executables
# (cublasLt alone is over 600 MB); tests find them through PATH instead.
if(NN_USE_CUDA AND WIN32)
  if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.22)
    get_property(_nn_tests DIRECTORY PROPERTY TESTS)
    set_tests_properties(${_nn_tests} PROPERTIES
      ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${CUDAToolkit_BIN_DIR}")
  else()
    message(WARNING "CMake < 3.22: add ${CUDAToolkit_BIN_DIR} to PATH before running ctest")
  endif()
endif()

# Chapter 10: video analysis on request
nn_add_test(test_analyst nn_detector)
add_test(NAME nn_mcp_session
  COMMAND ${CMAKE_COMMAND} -DEXE=$<TARGET_FILE:nn_mcp> -DIN=${CMAKE_CURRENT_SOURCE_DIR}/mcp_session.jsonl
          -P ${CMAKE_CURRENT_SOURCE_DIR}/mcp_check.cmake)
# The checkpoint of chapter 10.5 reads at least as many requests as it did when it was added, minus a few.
add_test(NAME request_model
  COMMAND request_eval --set ${CMAKE_SOURCE_DIR}/eval/camera_requests.jsonl --model ${CMAKE_SOURCE_DIR}/models/requests.ckpt --target 0.9)

# Chapter 11: tools a language model may call
nn_add_test(test_tools nn_detector)
add_test(NAME tool_run_calc COMMAND tool_run --tool calc --text "17*23")
set_tests_properties(tool_run_calc PROPERTIES PASS_REGULAR_EXPRESSION "^391[\r\n]+$")
add_test(NAME tool_run_unknown COMMAND tool_run --tool rm --text "x")
set_tests_properties(tool_run_unknown PROPERTIES PASS_REGULAR_EXPRESSION "no such tool: rm")
# The checkpoint of chapter 11.7 chooses about as well as when it was added (47 of 60, 3 of 60).
add_test(NAME tool_requests
  COMMAND tool_eval --set ${CMAKE_SOURCE_DIR}/eval/tool_requests.jsonl --ckpt ${CMAKE_SOURCE_DIR}/models/tools.ckpt --target 0.7 --max-needless 0.1)
# Chapter 10.7: one question, one sentence
add_test(NAME nn_mcp_ask
  COMMAND ${CMAKE_COMMAND} -DEXE=$<TARGET_FILE:nn_mcp> -DCHAT=${CMAKE_SOURCE_DIR}/models/tools.ckpt -DIN=${CMAKE_CURRENT_SOURCE_DIR}/mcp_ask.jsonl
          -P ${CMAKE_CURRENT_SOURCE_DIR}/mcp_ask_check.cmake)

# Chapter 5.4: an MLP as an ONNX file. ONNX Runtime, where it is built in, must
# give the same numbers, and the file of mlp_train must work on the raw inputs.
nn_add_test(test_onnx_export nn)
add_test(NAME mlp_train_onnx
  COMMAND mlp_train --data ${PROJECT_SOURCE_DIR}/data/iris.dat --layers 4,16,3
          --act gelu --loss ce --optim adamw --batch 16 --epochs 100 --standardize --target-acc 0.95
          --log ${CMAKE_CURRENT_BINARY_DIR}/mlp_onnx.csv --onnx ${CMAKE_CURRENT_BINARY_DIR}/iris.onnx)
if(NN_USE_ONNX)
  target_include_directories(test_onnx_export SYSTEM PRIVATE ${ONNXRUNTIME_INCLUDE})
  target_compile_definitions(test_onnx_export PRIVATE NN_USE_ONNX)
  target_link_libraries(test_onnx_export PRIVATE ${ONNXRUNTIME_LIBRARY})
  add_test(NAME onnx_export_iris
    COMMAND test_onnx_export ${CMAKE_CURRENT_BINARY_DIR}/iris.onnx ${PROJECT_SOURCE_DIR}/data/iris.dat 0.95)
  set_tests_properties(onnx_export_iris PROPERTIES DEPENDS mlp_train_onnx)
endif()

# Chapter 11.8: from downloaded weights to the report, with tiny made-up models
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  add_test(NAME train_tools_smoke
    COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/train_tools.py --smoke --again
            --build $<TARGET_FILE_DIR:gpt_train> --out ${CMAKE_CURRENT_BINARY_DIR}/train_tools)
  set_tests_properties(train_tools_smoke PROPERTIES PASS_REGULAR_EXPRESSION "The whole way works")
endif()
