"""Pick the six bundled demo images from the WB2 test decisions (implementation.md §3 B2).

    python -m app.assets.examples.select_examples --images-dir data/raw/images

Each example is the FIRST test image, by sorted image_id, that meets its
criterion in `results/wb2/calibrated/decisions/decisions_test.csv.gz`
(risk_aware_adaptive rows). The rule is fixed, so the picks are reproducible
rather than hand-chosen. The script writes `examples.csv` next to itself and,
when `--images-dir` is given, copies `<image_id>.jpg` from it (images come from
`python -m src.wb2.sampling.fetch_images --splits test`).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from src.data.eda import CLASS_ORDER

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DECISIONS = ROOT / "results" / "wb2" / "calibrated" / "decisions" / "decisions_test.csv.gz"
SUSPICIOUS = {"mel", "bcc"}

# (true class, why_chosen, filter over the decisions frame)
CRITERIA = [
    ("nv", "nv, TRUSTED RESULT at 10 passes (earliest possible stop)",
     lambda d: (d.true_class == "nv") & ~d.review & (d.passes == 10)),
    ("nv", "nv, NEEDS REVIEW: benign answer with suspicious mass >= tau_s (critical tier)",
     lambda d: (d.true_class == "nv") & d.review & (d.tier == "critical")),
    ("mel", "mel correctly flagged: predicted mel, NEEDS REVIEW",
     lambda d: (d.true_class == "mel") & (d.pred_dx == "mel") & d.review),
    ("mel", "mel MISSED (honest failure): predicted benign group and TRUSTED",
     lambda d: (d.true_class == "mel") & ~d.pred_dx.isin(SUSPICIOUS) & ~d.review),
    ("bcc", "bcc predicted bcc, TRUSTED with clinical attention",
     lambda d: (d.true_class == "bcc") & (d.pred_dx == "bcc") & ~d.review),
    ("akiec", "akiec predicted akiec, TRUSTED",
     lambda d: (d.true_class == "akiec") & (d.pred_dx == "akiec") & ~d.review),
]


def select() -> pd.DataFrame:
    d = pd.read_csv(DECISIONS)
    d = d[d.method == "risk_aware_adaptive"].copy()
    d["true_class"] = [CLASS_ORDER[i] for i in d.y_true]
    d = d.sort_values("image_id").reset_index(drop=True)
    rows = []
    for true_class, why, keep in CRITERIA:
        hit = d[keep(d)].iloc[0]
        rows.append({
            "image_id": hit.image_id,
            "true_class": true_class,
            "why_chosen": f"{why}; saved WB2: {hit.decision}, pred {hit.pred_dx}, "
                          f"{int(hit.passes)} passes, tier {hit.tier}",
        })
    return pd.DataFrame(rows, columns=["image_id", "true_class", "why_chosen"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images-dir", type=Path, help="flat folder of HAM10000 <image_id>.jpg files")
    args = parser.parse_args()

    examples = select()
    examples.to_csv(HERE / "examples.csv", index=False)
    print(examples.to_string(index=False))
    if args.images_dir is None:
        return
    for image_id in examples.image_id:
        src = args.images_dir / f"{image_id}.jpg"
        if not src.is_file():
            raise SystemExit(f"missing {src}; fetch the test split first")
        shutil.copy2(src, HERE / src.name)
    print(f"copied {len(examples)} images into {HERE}")


if __name__ == "__main__":
    main()
