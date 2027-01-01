function(nn_add_app name)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE nn)
  if(MSVC)
    target_compile_options(${name} PRIVATE /W4 /utf-8)
    target_sources(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/utf8.manifest)  # Windows 10 1903+: argv and file names in UTF-8
  else()
    target_compile_options(${name} PRIVATE -Wall -Wextra)
  endif()
endfunction()

# Stage 1: classic node/link network
add_executable(classic_train classic_train.cpp)
target_link_libraries(classic_train PRIVATE nn_classic)

# Stage 2+: tensor library
nn_add_app(mlp_train)
nn_add_app(charlm_train)
nn_add_app(lm_generate)
nn_add_app(gpt_train)
nn_add_app(nn_bench)
nn_add_app(lm_chat)
nn_add_app(dpo_train)
nn_add_app(chat_tasks)
nn_add_app(lm_eval)
nn_add_app(gpt2_import)

# Chapter 10: video analysis on request, an MCP server
nn_add_app(nn_mcp)
target_link_libraries(nn_mcp PRIVATE nn_detector)
nn_add_app(request_eval)

# Chapter 11: one tool of the registry, without a language model
nn_add_app(tool_run)
nn_add_app(tool_eval)
target_link_libraries(tool_run PRIVATE nn_detector)
target_link_libraries(lm_chat PRIVATE nn_detector)  # chapter 11.6: the model calls it
