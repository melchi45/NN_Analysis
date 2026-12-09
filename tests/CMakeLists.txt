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
