"""Writes config/user/single_user_n{K}.yaml using the first K training sessions.
Usage (from repo root): python scripts/make_data_fraction_configs.py 4 8 12"""
import sys, yaml
cfg = yaml.safe_load(open("config/user/single_user.yaml").read().replace("# @package _global_", ""))
for k in map(int, sys.argv[1:]):
    out = {"user": f"single_user_n{k}", "dataset": {**cfg["dataset"], "train": cfg["dataset"]["train"][:k]}}
    with open(f"config/user/single_user_n{k}.yaml", "w") as f:
        f.write("# @package _global_\n" + yaml.safe_dump(out, sort_keys=False))
    print("wrote", k)
