#!/bin/bash

set -e

EXEC=./kmeans
PARTITION=class3
TIME=00:01:00
GPU=1
REPEAT=10

RESULT_DIR=results
mkdir -p ${RESULT_DIR}

OUT=${RESULT_DIR}/kmeans_summary.csv
echo "impl,N,K,repeat,avg_time_ms" > ${OUT}

run_test () {
  IMPL=$1
  N=$2
  K=$3

  LOG=${RESULT_DIR}/${IMPL}.txt

  echo "Running impl=${IMPL}, N=${N}, K=${K}"

  srun \
    -p ${PARTITION} \
    --gres=gpu:${GPU} \
    --time=${TIME} \
    ${EXEC} \
      --impl ${IMPL} \
      --N ${N} \
      --K ${K} \
      --repeat ${REPEAT} \
    | tee -a ${LOG} \
    | grep "Average Time:" \
    | awk -v impl=${IMPL} -v n=${N} -v k=${K} -v r=${REPEAT} \
        '{print impl "," n "," k "," r "," $NF}' \
        >> ${OUT}
}

#############################
# Benchmark parameter sets
#############################

Ns=(100000 300000 500000 800000 1000000 1500000 2000000)
Ks=(4 8 16)

#############################
# 1. CPU Baseline
#############################
for N in "${Ns[@]}"; do
  for K in "${Ks[@]}"; do
    run_test cpu $N $K
  done
done

#############################
# 2. Naive GPU (AoS baseline)
#############################
for N in "${Ns[@]}"; do
  for K in "${Ks[@]}"; do
    run_test naive_aos $N $K
  done
done

#############################
# 3. Naive GPU (SoA)
#############################
for N in "${Ns[@]}"; do
  for K in "${Ks[@]}"; do
    run_test soa_naive $N $K
  done
done

#############################
# 4. Shared Memory Optimization
#############################
for N in "${Ns[@]}"; do
  for K in "${Ks[@]}"; do
    run_test shared $N $K
  done
done

#############################
# 5. Two-Stage Reduction
#############################
for N in "${Ns[@]}"; do
  for K in "${Ks[@]}"; do
    run_test reduce $N $K
  done
done

#############################
# 6. Warp-level Reduction
#############################
for N in "${Ns[@]}"; do
  for K in "${Ks[@]}"; do
    run_test warp $N $K
  done
done

echo "-----------------------------------------------"
echo "All tests finished."
echo "Results saved in ${RESULT_DIR}/kmeans_summary.csv"
echo "-----------------------------------------------"