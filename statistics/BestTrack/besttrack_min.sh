#!/bin/sh

PBS -q tqueue            
PBS -N scale-neutral     
PBS -l nodes=1:ppn=1    

cd /mnt/jet12/nakamura/search/3track_data/script/statistics/BestTrack   


python3 make_besttrack_csv.py >& log.txt
