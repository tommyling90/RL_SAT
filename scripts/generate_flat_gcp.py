#!/usr/bin/env python3
"""Generate "flat" graph colouring instances in the style of SATLIB's flat200-479.

A graph with N vertices is split into K hidden colour classes of equal size and
M edges are added only between different classes, so every instance is
K-colourable (SAT). Edges are spread "flatly": each new edge joins, in two
random different classes, a vertex of minimal current degree in each class
(close to Culberson's flat graphs with flatness 0). SATLIB uses M/N ~ 2.4 for
K = 3 (hardest region), e.g. flat200-479.

CNF encoding (same as SATLIB): variable (v, c) = vertex v has colour c;
per vertex one at-least-one clause and K(K-1)/2 at-most-one clauses; per edge
and colour one clause forbidding both ends to have that colour.
"""
import argparse
import random
from pathlib import Path


def flat_graph(rng, n, k, m):
    classes = [list(range(c, n, k)) for c in range(k)]
    degree = [0] * n
    edges = set()
    attempts = 0
    while len(edges) < m:
        attempts += 1
        if attempts > 100 * m:
            raise RuntimeError('could not place all edges; lower --ratio')
        a, b = rng.sample(range(k), 2)
        u = min(classes[a], key=lambda v: (degree[v], rng.random()))
        candidates = [v for v in classes[b] if (min(u, v), max(u, v)) not in edges]
        if not candidates:
            continue
        v = min(candidates, key=lambda v: (degree[v], rng.random()))
        edges.add((min(u, v), max(u, v)))
        degree[u] += 1
        degree[v] += 1
    return sorted(edges)


def encode(n, k, edges):
    var = lambda v, c: v * k + c + 1
    clauses = []
    for v in range(n):
        for c1 in range(k):
            for c2 in range(c1 + 1, k):
                clauses.append((-var(v, c1), -var(v, c2)))
        clauses.append(tuple(var(v, c) for c in range(k)))
    for u, v in edges:
        for c in range(k):
            clauses.append((-var(u, c), -var(v, c)))
    return clauses


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--train', type=int, default=210)
    p.add_argument('--val', type=int, default=60)
    p.add_argument('--test', type=int, default=120)
    p.add_argument('--vertices', type=int, nargs='+', default=[200])
    p.add_argument('--colors', type=int, default=3)
    p.add_argument('--ratio', type=float, default=2.395, help='edges / vertices')
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    for split in ('train', 'val', 'test'):
        folder = a.out / split
        if folder.exists() and any(folder.iterdir()):
            p.error(f'{folder} is not empty; use a new --out path.')
    rng = random.Random(a.seed)
    seen = set()
    for split, count in (('train', a.train), ('val', a.val), ('test', a.test)):
        folder = a.out / split
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            n = a.vertices[i % len(a.vertices)]
            n -= n % a.colors  # equal class sizes
            m = round(n * a.ratio)
            while True:
                edges = flat_graph(rng, n, a.colors, m)
                if tuple(edges) not in seen:  # no duplicate graph across splits
                    seen.add(tuple(edges))
                    break
            clauses = encode(n, a.colors, edges)
            lines = [f'c flat graph colouring: n={n} m={m} k={a.colors} seed={a.seed}',
                     f'p cnf {n * a.colors} {len(clauses)}']
            lines += [' '.join(map(str, c)) + ' 0' for c in clauses]
            (folder / f'flat{n}_{m}_k{a.colors}_{i:04d}.cnf').write_text('\n'.join(lines) + '\n')
        print(f'{split}: {count} instances -> {folder}')


if __name__ == '__main__':
    main()
