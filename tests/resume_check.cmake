# Resume test: an interrupted and resumed training run must end with exactly
# the same weights (checksum) and final result as an uninterrupted run.
#
#   cmake -DEXE=<trainer> -DARGS="a|b|c" -DSTOP=<step or epoch> -DNAME=<prefix>
#         -DWORK=<dir> -DFINAL=<regex of the final result line> [-DSAVE=1]
#         -P resume_check.cmake
#
# ARGS uses '|' as separator (a ';' list cannot pass through add_test).
string(REPLACE "|" ";" COMMON "${ARGS}")

function(run_trainer out_var tag)
  set(extra --log ${WORK}/${NAME}_${tag}.csv)
  if(SAVE)
    list(APPEND extra --save ${WORK}/${NAME}_${tag}.ckpt)
  endif()
  execute_process(COMMAND ${EXE} ${COMMON} ${extra} ${ARGN}
                  RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "${EXE} ${ARGN} failed (${rc}):\n${out}\n${err}")
  endif()
  set(${out_var} "${out}" PARENT_SCOPE)
endfunction()

function(last_match out_var text pattern)
  string(REGEX MATCHALL "${pattern}" all "${text}")
  if(NOT all)
    message(FATAL_ERROR "pattern '${pattern}' not found in:\n${text}")
  endif()
  list(GET all -1 last)
  set(${out_var} "${last}" PARENT_SCOPE)
endfunction()

run_trainer(full full)
run_trainer(part1 res --state ${WORK}/${NAME}_state.bin --stop-after ${STOP})
run_trainer(part2 res --state ${WORK}/${NAME}_state.bin --resume)

last_match(sum_full "${full}" "weights checksum [0-9a-f]+")
last_match(sum_res "${part2}" "weights checksum [0-9a-f]+")
last_match(fin_full "${full}" "${FINAL}")
last_match(fin_res "${part2}" "${FINAL}")
message(STATUS "uninterrupted: ${sum_full}, ${fin_full}")
message(STATUS "resumed:       ${sum_res}, ${fin_res}")
if(NOT part1 MATCHES "stopping after")
  message(FATAL_ERROR "the first part did not stop:\n${part1}")
endif()
if(NOT part2 MATCHES "resumed from")
  message(FATAL_ERROR "the second part did not resume:\n${part2}")
endif()
if(NOT sum_full STREQUAL sum_res OR NOT fin_full STREQUAL fin_res)
  message(FATAL_ERROR "resumed run differs from the uninterrupted run")
endif()
