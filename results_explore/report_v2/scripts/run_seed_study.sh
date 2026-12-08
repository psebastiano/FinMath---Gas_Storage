#!/bin/bash
# Runs the 16 seed-study trainings, 4 in parallel. From the FinMath root: bash results_explore/report_v2/scripts/run_seed_study.sh
mkdir -p results_explore/report_v2/logs
for st in B C; do for a in 0.1 0.5; do for s in 1 2 3 4; do echo "$st $a $s"; done; done; done |
  xargs -P 4 -L 1 bash -c 'PYTHONPATH=src .venv/Scripts/python -u results_explore/report_v2/scripts/seed_study.py $0 $1 $2 > results_explore/report_v2/logs/seed_$0_a$1_s$2.log 2>&1'
grep -h SUMMARY results_explore/report_v2/logs/seed_*.log
