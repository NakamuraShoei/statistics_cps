#!/bin/bash
#PBS -N cps_batch
#PBS -j oe
#PBS -l nodes=1:ppn=1,mem=1gb,walltime=24:00:00
#PBS -V                  
#PBS -S /bin/bash        


cd /mnt/jet12/nakamura/search/3track_data/script/statistics/Composit


python3 composit_prepare.py \
    --in-csv /mnt/jet12/nakamura/search/3track_data/output/csv/cps_RRA5km_z_smooth50_3h.csv \
    --out-events /mnt/jet12/nakamura/search/3track_data/output/csv/onset_events.csv \
    --out-extract /mnt/jet12/nakamura/search/3track_data/output/csv/onset_rows.csv \
    --mode onset \
    --lead-hours 0 -24 -48 \
    --cadence-hour 3
