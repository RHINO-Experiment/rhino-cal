#!/usr/bin/env bash

CASE1_CSV="case1_job.csv"
CASE2_CSV="case2_job.csv"
CASE3_CSV="case3_job.csv"

# split into parrelel sessions

./paper_job_serial.sh $CASE1_CSV &
./paper_job_serial.sh $CASE2_CSV &
./paper_job_serial.sh $CASE3_CSV &

wait

echo "All done"
