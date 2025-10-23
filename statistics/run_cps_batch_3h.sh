#!/bin/bash
#PBS -N cps_batch
#PBS -j oe
#PBS -l nodes=1:ppn=1,mem=1gb,walltime=24:00:00
#PBS -V                  
#PBS -S /bin/bash        


cd /mnt/jet12/nakamura/search/3track_data/script/statistics/RRJ-Conv/every3h


python3 run_cps_batch_3h.py \
  --summary-csv  /mnt/jet12/nakamura/search/3track_data/output/csv/cps_summary_all3.csv \
  --track-dir   /mnt/jet12/nakamura/search/3track_data/output/txt \
  --out-csv     /mnt/jet12/nakamura/search/3track_data/output/csv/cps_RRA5km_z_smooth50_3h.csv \
  --data        RRA5km \
  --grib-root   /mnt/hail1/regional_RA/GRIB2/prs \
  --repair-missing --repair-window 1
