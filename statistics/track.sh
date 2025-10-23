#!/bin/bash
#PBS -N track_batch
#PBS -j oe
#PBS -l nodes=1:ppn=1,mem=1gb,walltime=20:00:00
#PBS -V                  
#PBS -S /bin/bash            

cd /mnt/jet12/nakamura/search/3track_data/script/statistics/RRJ-Conv/every3h

python3 batch_make_txt_track_3h.py >& log.txt

