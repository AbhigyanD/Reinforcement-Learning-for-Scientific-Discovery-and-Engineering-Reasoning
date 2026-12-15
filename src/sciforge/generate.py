"""Deterministic JSONL generation: python -m sciforge.generate --count 100."""
import argparse
import json
from pathlib import Path

import numpy as np

from .environment import HeatInverseTask
from .physics import HeatProblem


def generate(count: int, seed: int = 42) -> list[dict]:
    if count < 1:
        raise ValueError("count must be positive")
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(count):
        k = float(rng.uniform(0.5, 10.0))
        heat = float(rng.uniform(2.0, 40.0))
        left = float(rng.uniform(5.0, 40.0))
        right = float(rng.uniform(5.0, 40.0))
        probe = float(rng.choice([0.25, 0.5, 0.75]))
        task = HeatInverseTask.from_problem(
            HeatProblem(k, heat_source=heat, left_temp=left, right_temp=right),
            probe_fraction=probe,
        )
        rows.append({"id": index, "task": task.public_prompt(),
                     "reference_conductivity": k})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data/generated/heat_inverse.jsonl"))
    args = parser.parse_args()
    rows = generate(args.count, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, allow_nan=False) + "\n")
    print(f"Wrote {len(rows)} tasks to {args.output}")


if __name__ == "__main__":
    main()
