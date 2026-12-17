"""Step 1: find the wanted mammogram files and copy them into a new working folder.

What it does
  1. Scans --src (recursively) for files named like C0393_CPR_LCC.png.
  2. Writes inventory.csv (every matching file) and prints a summary
     (patients per group, files per type / view / format), so you can see
     what is there before choosing.
  3. Copies the files you select into --dst, laid out as
         <dst>/case/<file>   and   <dst>/control/<file>
     and writes <dst>/manifest.csv, which the other scripts read.

Examples
  # only look, copy nothing
  python prepare_data.py --src /path/to/raw --dst /path/to/work --dry-run

  # copy CPR, both views, TIFF, without the box files
  python prepare_data.py --src /path/to/raw --dst /path/to/work_cpr --types CPR --format tiff

  # also copy the matching _box files next to the images
  python prepare_data.py --src /path/to/raw --dst /path/to/work_cpr --types CPR --format tiff --with-boxes

  # keep only patients who have BOTH LCC and RCC of the chosen type
  python prepare_data.py --src ... --dst ... --types VPR --require-both-views
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

from common import parse_filename


def scan(src: Path) -> pd.DataFrame:
    rows, skipped = [], 0
    for p in src.rglob("*"):
        if not p.is_file():
            continue
        info = parse_filename(p.name)
        if info is None:
            skipped += 1
            continue
        info["src_path"] = str(p)
        info["filename"] = p.name
        rows.append(info)
    print(f"Found {len(rows)} matching files ({skipped} other files ignored).")
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> None:
    if df.empty:
        print("Nothing found. Check --src and the file naming.")
        return
    imgs = df[~df.is_box]
    print("\nPatients per group:")
    print(df.groupby("group").patient_id.nunique().to_string())
    print("\nImage files (not _box) by type x view x format:")
    print(pd.crosstab([imgs.img_type, imgs.view], [imgs.group, imgs.ext]).to_string())
    print("\n_box files by type x view:")
    boxes = df[df.is_box]
    if len(boxes):
        print(pd.crosstab([boxes.img_type, boxes.view], boxes.group).to_string())
    print("\nPatients having each image type (any view, not _box):")
    print(imgs.groupby(["img_type", "group"]).patient_id.nunique().unstack(fill_value=0).to_string())
    print()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="folder with the raw files (searched recursively)")
    ap.add_argument("--dst", required=True, type=Path, help="new working folder to create / fill")
    ap.add_argument("--types", default="CPR", help="comma list of image types to keep, e.g. CPR or CPR,VPR (default CPR)")
    ap.add_argument("--views", default="LCC,RCC", help="comma list of views (default LCC,RCC)")
    ap.add_argument("--format", default="tiff", choices=["png", "tiff", "jpg"], help="image format to copy (default tiff; the .png files look like masks)")
    ap.add_argument("--with-boxes", action="store_true", help="also copy the matching *_box.tiff files")
    ap.add_argument("--require-both-views", action="store_true",
                    help="drop patients that do not have every view listed in --views")
    ap.add_argument("--expect", default="",
                    help="sanity check of selected image counts, e.g. case=426,control=426 (CPR cohort)")
    ap.add_argument("--dry-run", action="store_true", help="only scan and summarize, copy nothing")
    args = ap.parse_args(argv)

    if not args.src.is_dir():
        sys.exit(f"--src {args.src} is not a folder")

    df = scan(args.src)
    summarize(df)
    if df.empty:
        return

    args.dst.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.dst / "inventory.csv", index=False)
    print(f"Wrote full inventory: {args.dst / 'inventory.csv'}")

    types = [t.strip().upper() for t in args.types.split(",") if t.strip()]
    views = [v.strip().upper() for v in args.views.split(",") if v.strip()]
    sel = df[(~df.is_box) & df.img_type.isin(types) & df.view.isin(views) & (df.ext == args.format)].copy()

    if args.require_both_views:
        n_views = sel.groupby(["patient_id", "img_type"]).view.nunique()
        keep = n_views[n_views == len(views)].index
        sel = sel.set_index(["patient_id", "img_type"]).loc[keep].reset_index()

    # Duplicate names in different sub-folders would overwrite each other.
    dup = sel.filename.duplicated(keep=False)
    if dup.any():
        print("WARNING: same file name found in more than one sub-folder; keeping the first:")
        print(sel[dup][["filename", "src_path"]].to_string(index=False))
        sel = sel[~sel.filename.duplicated(keep="first")]

    print(f"Selected {len(sel)} images from {sel.patient_id.nunique()} patients "
          f"(types={types}, views={views}, format={args.format}).")
    print(sel.groupby("group").agg(images=("filename", "size"), patients=("patient_id", "nunique")).to_string())

    if args.expect:
        counts = sel.group.value_counts().to_dict()
        for item in args.expect.split(","):
            grp, n = item.split("=")
            got = counts.get(grp.strip(), 0)
            flag = "OK" if got == int(n) else "MISMATCH"
            print(f"Check {grp.strip()}: expected {n} images, found {got}  [{flag}]")

    if args.dry_run:
        print("Dry run: nothing copied.")
        return

    box_lookup = {}
    if args.with_boxes:
        b = df[df.is_box]
        box_lookup = {(r.patient_id, r.img_type, r.view): r.src_path for r in b.itertuples()}

    out_rows = []
    for r in sel.itertuples():
        sub = args.dst / r.group
        sub.mkdir(exist_ok=True)
        dst_file = sub / r.filename
        shutil.copy2(r.src_path, dst_file)
        box_dst = ""
        if args.with_boxes:
            bsrc = box_lookup.get((r.patient_id, r.img_type, r.view))
            if bsrc:
                box_dst = str(sub / Path(bsrc).name)
                shutil.copy2(bsrc, box_dst)
        out_rows.append({
            "sample_id": Path(r.filename).stem,
            "path": str(dst_file),
            "patient_id": r.patient_id,
            "group": r.group,
            "label": r.label,
            "img_type": r.img_type,
            "view": r.view,
            "box_path": box_dst,
            "src_path": r.src_path,
        })

    man = pd.DataFrame(out_rows)
    man.to_csv(args.dst / "manifest.csv", index=False)
    print(f"Copied {len(man)} images into {args.dst}. Manifest: {args.dst / 'manifest.csv'}")
    if args.with_boxes:
        print(f"  with box files for {(man.box_path != '').sum()} of them")


if __name__ == "__main__":
    main()
