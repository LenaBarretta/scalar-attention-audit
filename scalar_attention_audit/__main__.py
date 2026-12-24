"""Audit one input's attention tables against scalar replacement budgets."""
import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from . import _SCOPE, audit


def load_input(path):
    raw = np.load(path, allow_pickle=False)
    if isinstance(raw, np.ndarray):
        return {"P": raw}
    with raw as z:
        if "P" not in z:
            raise ValueError("Missing array P in NPZ file.")
        return {k: z[k] for k in ("P", "V", "D") if k in z}


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=_SCOPE)
    parser.add_argument("file", type=Path, help=".npy with P or .npz with P and optional V, D")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--head", type=int, help="one-based head number")
    group.add_argument("--all-heads", action="store_true", help="test each head separately (default)")
    parser.add_argument("--tv", type=float, default=0.05, help="mean row TV budget (default 0.05)")
    parser.add_argument("--relative", type=float, default=0.1, help="relative output budget (default 0.10)")
    parser.add_argument("--json", action="store_true", help="emit JSON records")
    args = parser.parse_args()
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            report = audit(**load_input(args.file), head=args.head, tv=args.tv, relative=args.relative)
    except (OSError, ValueError, BadZipFile, EOFError, FloatingPointError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    print(_SCOPE)
    warnings = {}
    for record in report:
        for message in record["warnings"]:
            warnings.setdefault(message, []).append(str(record["head"]))
    for message, heads in warnings.items():
        label = "head" if len(heads) == 1 else "heads"
        print(f"Warning for {label} {', '.join(heads)}. {message}")
    print("Head  Objective        Lower bound   Uniform error    Budget  Decision")
    for record in report:
        for key in ("mean_tv", "single", "compensated"):
            if key in record:
                t = record[key]
                print(f"{record['head']:>4}  {key:<14}  {t['lower']:>10.2%}   "
                      f"{t['uniform_error']:>13.2%}  {t['budget']:>8.2%}  {t['status']}")
    print("Numerical screen. Each candidate is tested separately. Unresolved means no decision.")


if __name__ == "__main__":
    main()
