#!/bin/bash

set -e

RESULT_DIR=results
SUMMARY=${RESULT_DIR}/kmeans_summary.csv

mkdir -p ${RESULT_DIR}

echo "N,K,AoS,SoA,Shared,Reduce,WarpAsn,WarpRed" > ${SUMMARY}

echo "🔍 Parsing all K-means result txt files in: ${RESULT_DIR}"

for file in ${RESULT_DIR}/*.txt; do
    echo "Processing: ${file}"

    awk '
        /^[0-9]/ {
            N=$1; K=$2;
            AoS=$3; SoA=$4; Shared=$5;
            Reduce=$6; WarpAsn=$7; WarpRed=$8;
            printf("%s,%s,%s,%s,%s,%s,%s,%s\n",
                   N,K,AoS,SoA,Shared,Reduce,WarpAsn,WarpRed);
        }
    ' "$file" >> ${SUMMARY}
done

echo "Parsing finished!"
echo "Final combined CSV saved to: ${SUMMARY}"