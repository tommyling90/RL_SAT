#!/usr/bin/env python3

import argparse
import hashlib
import random
from pathlib import Path


def generate_instance(rng, n_vars, ratio):
    n_clauses = round(n_vars * ratio)
    clauses = set()

    while len(clauses) < n_clauses:
        variables = rng.sample(range(1, n_vars + 1), 3)
        clause = tuple(sorted(
            (v if rng.getrandbits(1) else -v for v in variables),
            key=abs,
        ))
        clauses.add(clause)

    # Sort before shuffling so output is reproducible.
    clauses = sorted(clauses)
    fingerprint = hashlib.sha256(
        repr((n_vars, clauses)).encode("utf-8")
    ).hexdigest()

    rng.shuffle(clauses)
    return clauses, fingerprint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("benchmarks"))
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--val", type=int, default=50)
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--variables", type=int, nargs="+",
                        default=[50, 75, 100])
    parser.add_argument("--ratio", type=float, default=4.3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if min(args.train, args.val, args.test) < 0:
        parser.error("Split sizes must be nonnegative.")
    if any(n < 3 for n in args.variables):
        parser.error("Each variable count must be at least 3.")
    if not (args.ratio > 0 and args.ratio < float("inf")):
        parser.error("--ratio must be positive and finite.")

    for n in args.variables:
        max_clauses = 8 * (n * (n - 1) * (n - 2) // 6)
        if not 1 <= round(n * args.ratio) <= max_clauses:
            parser.error(f"Invalid clause count for {n} variables.")

    splits = [
        ("train", args.train),
        ("val", args.val),
        ("test", args.test),
    ]

    # Refuse to overwrite an existing dataset.
    for split, _ in splits:
        folder = args.out / split
        if folder.exists() and any(folder.iterdir()):
            parser.error(f"{folder} is not empty; use a new --out path.")

    rng = random.Random(args.seed)
    seen = set()

    for split, count in splits:
        folder = args.out / split
        folder.mkdir(parents=True, exist_ok=True)

        for i in range(count):
            # Approximately balance variable counts within each split.
            n_vars = args.variables[i % len(args.variables)]

            for _ in range(10000):
                clauses, fingerprint = generate_instance(
                    rng, n_vars, args.ratio
                )
                if fingerprint not in seen:
                    seen.add(fingerprint)
                    break
            else:
                raise RuntimeError("Could not generate a unique instance.")

            path = folder / f"random3sat_n{n_vars}_{i:04d}.cnf"

            with path.open("x", encoding="utf-8") as file:
                file.write(
                    f"c random 3-SAT seed={args.seed} "
                    f"split={split} index={i}\n"
                )
                file.write(f"p cnf {n_vars} {len(clauses)}\n")
                for clause in clauses:
                    file.write(" ".join(map(str, clause)) + " 0\n")

        print(f"{split}: {count} instances -> {folder}")


if __name__ == "__main__":
    main()