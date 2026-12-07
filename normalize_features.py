"""Combine feature TSVs from several systems and z-score features within residue classes.

Residue class = residue name (HSD/HSE/HSP stay distinct), with N- and C-terminal
residues as separate classes. Each feature gets a <name>_z column computed across all
input files; classes with fewer than --min-count residues get NaN.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ID_COLUMNS = ["segid", "resid", "resname", "terminus"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("inputs", type=Path, nargs="+", help="<system>.features.tsv files")
    p.add_argument("--min-count", type=int, default=10)
    args = p.parse_args(argv)

    frames = []
    for path in args.inputs:
        df = pd.read_csv(path, sep="\t", keep_default_na=False, na_values=["nan"])
        df.insert(0, "system", path.name.split(".")[0])
        df.insert(1, "source", str(path))
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["terminus"] = df["terminus"].fillna("").astype(str)
    df["res_class"] = df["resname"] + np.where(df["terminus"] != "", "-" + df["terminus"] + "TER", "")

    features = [c for c in df.columns if c not in ID_COLUMNS + ["system", "source", "res_class"]
                and pd.api.types.is_numeric_dtype(df[c])]
    groups = df.groupby("res_class")
    counts = groups["resid"].transform("size")
    for c in features:
        z = (df[c] - groups[c].transform("mean")) / groups[c].transform("std")
        df[c + "_z"] = z.where(counts >= args.min_count)
    small = df.loc[counts < args.min_count, "res_class"].unique()
    if len(small):
        print(f"Classes with < {args.min_count} residues (z = NaN): {', '.join(sorted(small))}")
    df.to_csv(args.output, sep="\t", index=False, na_rep="nan")
    print(f"Wrote {len(df)} residues from {len(args.inputs)} files, "
          f"{len(features)} features to {args.output}")


if __name__ == "__main__":
    main()
