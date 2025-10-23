#!/bin/bash
#PBS -q tqueue
#PBS -l nodes=1:ppn=1
#PBS -l walltime=02:00:00
#PBS -j oe
#PBS -o /mnt/jet12/nakamura/search/3track_data/script/statistics/Both/log_10_15.txt

set -euo pipefail

cd /mnt/jet12/nakamura/search/3track_data/script/statistics/Both

python3 analyze_by_pressure2.py

