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
