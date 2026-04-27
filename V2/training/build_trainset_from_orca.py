#!/usr/bin/env python3
"""Parse ORCA output tree into a torch trainset file."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from orca_parsers import parse_orca_tree


def add_relative_energies(items):
    groups = {}
    for item in items:
        key = (item.get("element"), item.get("n"), item.get("charge"))
        groups.setdefault(key, []).append(item)
    for group_items in groups.values():
        e0 = min(float(x["E_kcal"]) for x in group_items)
        for item in group_items:
            item["dE_family_kcal"] = float(item["E_kcal"] - e0)
    return items


def tensorize(item):
    out = dict(item)
    out["R"] = torch.tensor(item["R"], dtype=torch.float32)
    out["F_kcal_A"] = torch.tensor(item["F_kcal_A"], dtype=torch.float32)
    out["E_kcal"] = torch.tensor(float(item["E_kcal"]), dtype=torch.float32)
    out["dE_family_kcal"] = torch.tensor(float(item.get("dE_family_kcal", 0.0)), dtype=torch.float32)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--orca-root", default="data/orca/orca_auag_dataset")
    parser.add_argument("--out", default="training/trainset/auag_orca_trainset.pt")
    args = parser.parse_args()

    items = parse_orca_tree(Path(args.orca_root))
    items = add_relative_energies(items)
    tensor_items = [tensorize(x) for x in items]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor_items, args.out)
    print(f"wrote {len(tensor_items)} items to {args.out}")


if __name__ == "__main__":
    main()
