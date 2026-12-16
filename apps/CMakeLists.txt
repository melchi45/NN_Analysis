function(nn_add_app name)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE nn)
  if(MSVC)
    target_compile_options(${name} PRIVATE /W4 /utf-8)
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
nn_add_app(chat_tasks)
nn_add_app(lm_eval)
nn_add_app(gpt2_import)
