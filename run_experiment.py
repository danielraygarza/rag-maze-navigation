"""Run the Stage 3 comparison and write results/summary.md and results/results.csv.

python run_experiment.py                      # full run: 20x20, 150 train / 200 test
python run_experiment.py --size 10 --train 30 --test 40   # quick check
"""

import argparse

from helpers.experiment import run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=20)
    parser.add_argument("--braid", type=float, default=0.1)
    parser.add_argument("--train", type=int, default=150)
    parser.add_argument("--test", type=int, default=200)
    parser.add_argument("--intervals", type=int, nargs="+", default=[1, 3])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    run_experiment(args.size, args.braid, args.train, args.test, tuple(args.intervals),
                   args.seed, args.out)


if __name__ == "__main__":
    main()
