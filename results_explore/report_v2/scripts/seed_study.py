"""Seed study for the report (pi = 1.5, per-trade cap, final setup: 10 000 paths, standardised inputs).

    B (data only):    weights/batch seed fixed at 0, data seed s  -> new simulated paths and split
    C (weights only): data seed fixed at 0, weights/batch seed s

Run from the FinMath root:  PYTHONPATH=src .venv/Scripts/python -u <this script> <B|C> <alpha> <seed>
Seed 0 in both studies is the final run (results/14, results/15). Outputs: results_explore/report_v2/seeds/<B|C>_a<alpha>_s<seed>/
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd()))
import main as M                                     # noqa: E402
from gas_storage.experiments import EXPERIMENTS      # noqa: E402

torch.set_num_threads(2)
study, alpha, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
base = EXPERIMENTS[f"sfmod_a{alpha:g}_prem1.5"]
if study == "B":
    exp = replace(base, data=replace(base.data, seed=seed))
elif study == "C":
    exp = replace(base, train=replace(base.train, seed=seed))
else:
    raise ValueError(study)

M.RESULTS = Path("results_explore/report_v2/seeds")
name = f"{study}_a{alpha:g}_s{seed}"
mkt = M.prepare_market(exp.market, exp.data)
policy, history, res = M.run_model(name, name, exp, mkt)
stats = M.save_results(name, name, exp, mkt, policy, history, res)
out = {"study": study, "alpha": alpha, "seed": seed,          # M EUR, CE at r = 10 (as in stats.json)
       "test": stats["test"][name], "test_LSMC": stats["test"]["LSMC"],
       "train": stats["train"][name], "train_LSMC": stats["train"]["LSMC"]}
(M.RESULTS / name / "seed_summary.json").write_text(json.dumps(out, indent=2))
print("SUMMARY", json.dumps(out), flush=True)
