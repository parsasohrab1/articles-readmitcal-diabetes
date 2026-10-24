import argparse
import json
import pathlib

from . import pipeline, synthetic


def main(argv=None):
    ap = argparse.ArgumentParser(prog="readmitcal")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the calibration benchmark")
    r.add_argument("--data", help="UCI diabetic_data.csv (default: synthetic cohort)")
    r.add_argument("--n", type=int, default=20000, help="synthetic cohort size")
    r.add_argument("--group", default="insurance", choices=["insurance", "age_group"])
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    d = synthetic.load_uci_diabetes(a.data) if a.data else synthetic.generate(a.n, seed=42 + a.seed)
    table, groups = pipeline.run(d, a.group, a.seed)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "summary.csv", index=False)
    (out / "groups.json").write_text(json.dumps(groups, indent=1))
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
