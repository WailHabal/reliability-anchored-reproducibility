from __future__ import annotations

from pathlib import Path
import random
import csv
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "examples" / "synthetic"
IMG_ROOT = OUT / "images"

def make_image(path: Path, value: int, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (320, 320), (value, 120, 255 - value))
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 30, 290, 290], outline=(255-value, 255, value), width=4)
    draw.text((42, 145), label, fill=(255, 255, 255))
    img.save(path, "JPEG", quality=85)

def main():
    random.seed(42)
    for sub in ["front", "left", "right"]:
        (IMG_ROOT / sub).mkdir(parents=True, exist_ok=True)

    # Remove only previously generated synthetic fixture images before regeneration.
    for view in ("front", "left", "right"):
        for old in (IMG_ROOT / view).glob("SYN_V*_%s.jpg" % view):
            old.unlink()

    rows = []
    patient_ids = [f"SYN_P{idx:03d}" for idx in range(1, 31)]
    splits = {}
    for i, pid in enumerate(patient_ids):
        if i < 18:
            splits[pid] = "train"
        elif i < 24:
            splits[pid] = "tuning"
        else:
            splits[pid] = "test"

    visit_counter = 0
    for i, pid in enumerate(patient_ids):
        n_visits = [1, 2, 3, 2, 4, 1][i % 6]
        for v in range(1, n_visits + 1):
            visit_counter += 1
            # Artificial MASI-like value; deliberately synthetic and not drawn from real data.
            masi = 3 + (i % 12) + 0.5 * v
            if i == 28:
                masi = 12 + 0.5 * v
            if i in (0, 13, 19, 26):
                masi = 21 + v  # synthetic high-MASI examples to exercise code paths
            sid = f"SYN_V{visit_counter:04d}"
            image_paths = {}
            for view in ["front", "left", "right"]:
                rel = Path("images") / view / f"{sid}_{view}.jpg"
                image_paths[view] = rel.as_posix()
                make_image(OUT / rel, int(40 + (masi * 7) % 180), f"{sid} {view}")
            rows.append({
                "synthetic_patient_id": pid,
                "synthetic_visit_id": sid,
                "synthetic_visit_index": v,
                "split": splits[pid],
                "front_image": image_paths["front"],
                "left_image": image_paths["left"],
                "right_image": image_paths["right"],
                "synthetic_masi_total": round(masi, 2),
                "synthetic_masi_std": round(0.25 + (i % 5) * 0.15, 2),
                **{f"synthetic_{k}": (4.0 if k.startswith("A") else masi / 8.0)
                   for k in ("AF", "DF", "HF", "ARM", "DRM", "HRM", "ALM", "DLM", "HLM", "AC", "DC", "HC")},
            })

    out_csv = OUT / "synthetic_manifest.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    (OUT / "README.md").write_text(
        "# Synthetic fixture\n\n"
        "This fixture is artificial and is only for execution/schema smoke tests. "
        "It does not reproduce or approximate real participants, images, records, or performance. The 30 fictional patients have 65 visits and three procedural images per visit. Artificial component values reconstruct the artificial total; each role contains low, medium and high-MASI examples.\n",
        encoding="utf-8"
    )

    print(f"Wrote {out_csv} with {len(rows)} synthetic visits from {len(patient_ids)} fictional patients.")

if __name__ == "__main__":
    main()
