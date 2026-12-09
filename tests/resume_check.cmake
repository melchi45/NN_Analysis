# Resume test: an interrupted and resumed gpt_train run must end with exactly
# the same weights (checksum) and best validation loss as an uninterrupted run.
#   cmake -DEXE=<gpt_train> -DTEXT=<sample.txt> -DWORK=<dir> -P resume_check.cmake
set(COMMON --text ${TEXT} --block 16 --layers 1 --heads 2 --embd 16 --batch 4
           --steps 120 --warmup 10 --eval-every 20 --eval-batches 2
           --grad-accum 2 --tie-weights --sample-tokens 0 --seed 3)

function(run_gpt out_var)
  execute_process(COMMAND ${EXE} ${COMMON} ${ARGN}
                  RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "gpt_train ${ARGN} failed (${rc}):\n${out}\n${err}")
  endif()
  set(${out_var} "${out}" PARENT_SCOPE)
endfunction()

function(extract out_var text pattern)
  string(REGEX MATCHALL "${pattern}" all "${text}")
  list(GET all -1 last)
  set(${out_var} "${last}" PARENT_SCOPE)
endfunction()

run_gpt(full --save ${WORK}/r_full.ckpt --log ${WORK}/r_full.csv)
run_gpt(part1 --save ${WORK}/r_res.ckpt --log ${WORK}/r_res.csv
        --state ${WORK}/r_state.bin --stop-after 60)
run_gpt(part2 --save ${WORK}/r_res.ckpt --log ${WORK}/r_res.csv
        --state ${WORK}/r_state.bin --resume)

extract(sum_full "${full}" "weights checksum [0-9a-f]+")
extract(sum_res "${part2}" "weights checksum [0-9a-f]+")
extract(best_full "${full}" "best val loss [0-9.]+ at step [0-9]+")
extract(best_res "${part2}" "best val loss [0-9.]+ at step [0-9]+")
message(STATUS "uninterrupted: ${sum_full}, ${best_full}")
message(STATUS "resumed:       ${sum_res}, ${best_res}")
if(NOT part1 MATCHES "stopping after step 60")
  message(FATAL_ERROR "first part did not stop at step 60:\n${part1}")
endif()
if(NOT part2 MATCHES "resumed from")
  message(FATAL_ERROR "second part did not resume:\n${part2}")
endif()
if(NOT sum_full STREQUAL sum_res OR NOT best_full STREQUAL best_res)
  message(FATAL_ERROR "resumed run differs from the uninterrupted run")
endif()
