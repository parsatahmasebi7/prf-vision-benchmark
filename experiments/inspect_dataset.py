"""
Inspect a downloaded BIDS retinotopy dataset and print everything needed to
write the real-data pRF fit correctly (no assumptions about file layout).

Usage:
    python experiments/inspect_dataset.py /path/to/ds003787

Paste the FULL output back so the exact stimulus-building + fitting code can be
written to match the real structure.
"""
import os
import sys
import json
import glob


def sh(p, root):
    return os.path.relpath(p, root)


def main(root):
    print("ROOT:", os.path.abspath(root))
    print("=" * 70)

    # 1) file tree (capped)
    print("\n## FILE TREE (first 200 entries)")
    n = 0
    for dp, dn, fn in os.walk(root):
        dn.sort()
        for f in sorted(fn):
            print(" ", sh(os.path.join(dp, f), root))
            n += 1
            if n >= 200:
                print("  ... (truncated)")
                break
        if n >= 200:
            break

    # 2) dataset_description + participants
    for name in ("dataset_description.json", "participants.tsv", "README"):
        hits = glob.glob(os.path.join(root, "**", name), recursive=True)
        for h in hits[:1]:
            print(f"\n## {name}")
            with open(h, errors="ignore") as fh:
                print(fh.read()[:1500])

    # 3) all task-*.json (TR, stimulus timing live here)
    print("\n## task-*.json files")
    for j in sorted(glob.glob(os.path.join(root, "**", "*task-*.json"), recursive=True)):
        print(f"\n-- {sh(j, root)}")
        try:
            with open(j, errors="ignore") as fh:
                d = json.load(fh)
            for k in ("RepetitionTime", "TaskName", "SliceTiming",
                      "EchoTime", "NumberOfVolumes"):
                if k in d:
                    print(f"   {k}: {d[k]}")
        except Exception as e:
            print("   (could not parse:", e, ")")

    # 4) events.tsv (first)
    ev = sorted(glob.glob(os.path.join(root, "**", "*events.tsv"), recursive=True))
    if ev:
        print(f"\n## events.tsv sample: {sh(ev[0], root)}")
        with open(ev[0], errors="ignore") as fh:
            for i, line in enumerate(fh):
                if i > 8:
                    break
                print("  ", line.rstrip())

    # 5) candidate stimulus / aperture files
    print("\n## candidate stimulus / aperture files")
    pats = ["*aperture*", "*stim*", "*.mat", "*bar*", "*design*"]
    seen = set()
    for p in pats:
        for h in glob.glob(os.path.join(root, "**", p), recursive=True):
            if h in seen or os.path.isdir(h):
                continue
            seen.add(h)
            print("  ", sh(h, root), f"({os.path.getsize(h)//1024} KB)")

    # 6) inspect any .mat stimulus files (keys + shapes)
    mats = [m for m in seen if m.endswith(".mat")]
    if mats:
        try:
            from scipy.io import loadmat
            import numpy as np  # noqa
            for m in mats[:3]:
                print(f"\n## .mat keys: {sh(m, root)}")
                try:
                    d = loadmat(m)
                    for k, v in d.items():
                        if k.startswith("__"):
                            continue
                        shp = getattr(v, "shape", None)
                        print(f"   {k}: shape={shp} dtype={getattr(v,'dtype',None)}")
                except Exception as e:
                    print("   (v7.3/HDF5 .mat? try h5py) ->", e)
        except ImportError:
            print("  (scipy not installed; skip .mat introspection)")

    # 7) BOLD nifti shapes + TR
    print("\n## BOLD nifti files (shape + TR)")
    try:
        import nibabel as nib
        bolds = sorted(glob.glob(os.path.join(root, "**", "*bold.nii*"),
                                 recursive=True))
        for b in bolds[:4]:
            img = nib.load(b)
            tr = float(img.header.get_zooms()[3]) if img.ndim == 4 else None
            print(f"   {sh(b, root)}  shape={img.shape}  TR={tr}")
        if not bolds:
            print("   (no *bold.nii* found in this subset)")
    except ImportError:
        print("  (nibabel not installed: pip install nibabel)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python experiments/inspect_dataset.py /path/to/dataset")
        sys.exit(1)
    main(sys.argv[1])
