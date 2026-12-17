"""Step 2: check whether LCC / RCC images need flipping to a common orientation.

For every image in the manifest it finds which side of the image the breast
(chest wall) is on, by comparing bright tissue in the left and right halves.

Report (always written):  <manifest folder>/orientation_report.csv
  sample_id, view, breast_side, confidence, needs_flip

Standard display puts the RCC chest wall on the right and the LCC chest wall on
the left, so the two views are mirror images. Feeding both views to one model
is usually easier if they all face the same way. This script tells you:
  * whether each view is consistent (all RCC on one side, all LCC on the other),
  * which images break the rule (low confidence or opposite side): look at them.

With --apply it writes flipped copies into --out so that every breast sits on
--target-side, and writes a new manifest.csv there for training.

Examples
  python check_orientation.py --manifest /path/work_cpr/manifest.csv
  python check_orientation.py --manifest /path/work_cpr/manifest.csv --apply \
      --out /path/work_cpr_flipped --target-side left
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import breast_side, load_gray, read_raw, save_image


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--target-side", default="left", choices=["left", "right"],
                    help="side the breast should be on after flipping (default left)")
    ap.add_argument("--background-thresh", type=float, default=0.1,
                    help="pixels above this (0..1 after scaling) count as tissue")
    ap.add_argument("--low-confidence", type=float, default=0.15,
                    help="confidence below this is flagged for a manual look")
    ap.add_argument("--apply", action="store_true", help="write flipped copies to --out")
    ap.add_argument("--out", type=Path, help="output folder for --apply")
    ap.add_argument("--save-format", default="tiff", choices=["tiff", "png"],
                    help="format of the written images (default tiff, bit depth kept)")
    args = ap.parse_args(argv)

    man = pd.read_csv(args.manifest)
    rows = []
    for r in man.itertuples():
        arr = load_gray(r.path)
        side, conf = breast_side(arr, args.background_thresh)
        rows.append({"sample_id": r.sample_id, "view": r.view, "breast_side": side,
                     "confidence": round(conf, 3),
                     "needs_flip": side != args.target_side and side != "unknown"})
    rep = pd.DataFrame(rows)
    rep_path = args.manifest.parent / "orientation_report.csv"
    rep.to_csv(rep_path, index=False)

    print("Breast side by view (count):")
    print(pd.crosstab(rep.view, rep.breast_side).to_string())
    print()
    for view, g in rep.groupby("view"):
        major = g.breast_side.mode().iat[0]
        odd = g[g.breast_side != major]
        print(f"{view}: most images have the breast on the {major} "
              f"({(g.breast_side == major).mean():.1%}); {len(odd)} on the other side.")
        if len(odd):
            print("   check these:", ", ".join(odd.sample_id.head(20)), "..." if len(odd) > 20 else "")
    low = rep[rep.confidence < args.low_confidence]
    if len(low):
        print(f"\n{len(low)} images with low confidence (<{args.low_confidence}); look at them by eye:")
        print("  ", ", ".join(low.sample_id.head(20)), "..." if len(low) > 20 else "")
    print(f"\nTo bring all to the {args.target_side}: {int(rep.needs_flip.sum())} of {len(rep)} images need a horizontal flip.")
    print(f"Report: {rep_path}")

    if not args.apply:
        return
    if args.out is None:
        raise SystemExit("--apply needs --out")
    args.out.mkdir(parents=True, exist_ok=True)
    flip = dict(zip(rep.sample_id, rep.needs_flip))
    new_rows = []
    for r in man.itertuples():
        src = Path(r.path)
        sub = args.out / r.group
        sub.mkdir(exist_ok=True)
        dst = sub / (src.stem + "." + args.save_format)
        arr = read_raw(src)
        if flip[r.sample_id]:
            arr = arr[:, ::-1]
        save_image(arr, dst)
        d = r._asdict()
        d.pop("Index")
        d["path"] = str(dst)
        d["flipped"] = bool(flip[r.sample_id])
        box = getattr(r, "box_path", "")
        if isinstance(box, str) and box:  # flip the matching box file the same way
            bdst = sub / (Path(box).stem + "." + args.save_format)
            barr = read_raw(box)
            if flip[r.sample_id]:
                barr = barr[:, ::-1]
            save_image(barr, bdst)
            d["box_path"] = str(bdst)
        new_rows.append(d)
    pd.DataFrame(new_rows).to_csv(args.out / "manifest.csv", index=False)
    print(f"Wrote {len(new_rows)} images to {args.out} (flipped {int(rep.needs_flip.sum())}). "
          f"New manifest: {args.out / 'manifest.csv'}")


if __name__ == "__main__":
    main()
