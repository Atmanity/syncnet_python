import pandas as pd
from pathlib import Path
from tools.deprecated.behavior.common_paths import psnr_path

def filter_videos_by_psnr(threshold=30, out_file="tmp.txt"):
    df = pd.read_csv(psnr_path)
    df_filtered = df[df["PSNR_dB"] > threshold]
    print(f"Filtered {len(df_filtered)} videos with PSNR >= {threshold} dB")

    out_path = Path(out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for name in sorted(df_filtered["vid_name"]):
            f.write(name + "\n")
    print(f"Saved list to {out_path}")

if __name__ == "__main__":
    filter_videos_by_psnr()
