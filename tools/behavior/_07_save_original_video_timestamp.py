import csv
from pathlib import Path
import sys
from tools.behavior.common_paths import generation_assets_dir as GENERATION_ASSETS_DIR

# ---------- 설정 ----------
mapping_csv = "Seamless_mp4_path_mapping.csv"  # 이미 만들어둔 파일
avatar_names = [
    "PhilHellmuth",
    "JamieHess",
    "ChristiLukasiak",
    "JessicaWeiss",
    "GeorgiaHassarati",
    "IsabelTimerman",
    "CatherineMccord",
]

# ---------- 1. Read mapping CSV ----------
filename_to_path = {}
with open(mapping_csv, newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        # row["filename"] may include extension (.mp4)
        stem = Path(row["filename"]).stem
        filename_to_path[stem] = row["absolute_path"]

print(f"Loaded {len(filename_to_path)} entries from {mapping_csv}\n")

# ---------- 2. Process each avatar ----------
for avatar in avatar_names:
    avatar_dir = GENERATION_ASSETS_DIR / avatar
    ref_list_path = avatar_dir / "ref_vid_list.txt"
    output_csv = avatar_dir / "original_video_path_timestamp.csv"

    if not ref_list_path.exists():
        sys.exit(f"❌ {avatar}: ref_vid_list.txt not found at {ref_list_path}")

    rows = []
    with open(ref_list_path, "r") as f:
        for line in f:
            video_path = line.strip()
            if not video_path:
                continue
            stem = Path(video_path).stem  # e.g. V01_S0743_I00001210_P1515_110.880_115.620
            parts = stem.split("_")
            if len(parts) < 6:
                sys.exit(f"❌ {avatar}: Unexpected filename format: {stem}")

            base_id = "_".join(parts[:4])  # V01_S0743_I00001210_P1515
            start, end = parts[4], parts[5]
            abs_path = filename_to_path.get(base_id)

            if abs_path is None:
                sys.exit(f"❌ {avatar}: Cannot find video in mapping: {base_id}")

            rows.append({
                "video_id": base_id,
                "absolute_path": abs_path,
                "start": start,
                "end": end,
            })

    # CSV 저장
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["video_id", "absolute_path", "start", "end"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"✅ {avatar}: saved {len(rows)} entries → {output_csv}")

print("\n🎉 All avatars processed successfully.")
