"""Run from the project root. The external flag downloads public data if absent."""

import argparse, subprocess, sys, os
from prepare import ROOT, OUT, HERE

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ["rl", "external", "language", "all"]:
        parser.add_argument("--" + k, action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    OUT.mkdir(exist_ok=True)
    steps = ["verify", "prepare", "benchmark", "comparisons"]
    if args.rl or args.all:
        steps.append("intervention")
    if args.language or args.all:
        steps.append("generators")
    if args.external or args.all:
        steps.append("external")
    steps.append("analysis")
    if args.all:
        steps += ["stopping", "stress", "figures"]
    for stage in steps:
        print("Running", stage, flush=True)
        subprocess.run([sys.executable, "-u", str(HERE / (stage + ".py"))], check=True)
    print("Results", OUT)
