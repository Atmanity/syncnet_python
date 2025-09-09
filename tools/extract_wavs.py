#!/usr/bin/env python3

"""
extract_wavs.py

This script recursively searches through a target directory for video files
(default: *.mp4) whose path contains the substring "talking". For each match:

  • Extracts the audio track and saves it as a WAV file.
  • Preserves the original folder structure inside the output directory.
  • Optionally resamples audio (sample rate, channels).
  • Skips existing WAVs unless --overwrite is specified.
  • Records all successfully converted WAV file paths in a text file.

Example usage:
    python tools/extract_wavs.py /path/to/target_dir /path/to/output_dir \
        --sr 16000 --channels 1 --overwrite
    # python tools/extract_wavs.py /mnt/disk/video_data/influencers/All/cropped_highres influencer_audio \
    #   --sr 16000 --channels 1 --overwrite

Dependencies:
    • Python 3.7+
    • ffmpeg must be installed and accessible in PATH.
"""

import argparse
import sys
import subprocess
from pathlib import Path
import shutil
from typing import Optional
from tqdm import tqdm

def extract_wav(
    in_mp4: Path,
    out_wav: Path,
    ffmpeg_bin: str,
    sr: Optional[int],
    channels: Optional[int],
    overwrite: bool,
):
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y" if overwrite else "-n", "-i", str(in_mp4), "-vn", "-acodec", "pcm_s16le"]
    if channels is not None:
        cmd += ["-ac", str(channels)]
    if sr is not None:
        cmd += ["-ar", str(sr)]
    cmd += [str(out_wav)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode, res.stderr.strip()

def main():
    p = argparse.ArgumentParser(
        description="Extract WAV from MP4s (only paths containing 'talking'), preserving folder structure."
    )
    p.add_argument("target_dir", type=Path, help="Root directory to search for MP4s.")
    p.add_argument("output_dir", type=Path, help="Directory to write extracted WAVs (structure preserved).")
    p.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg", help="Path to ffmpeg binary.")
    p.add_argument("--list-file", default="converted_wavs.txt", help="Name of the txt file to write in output_dir.")
    p.add_argument("--sr", type=int, default=None, help="Sample rate for output WAV (e.g., 16000). Omit to keep source rate.")
    p.add_argument("--channels", type=int, choices=[1, 2], default=None, help="Number of channels (1 mono, 2 stereo). Omit to keep source.")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing WAVs.")
    p.add_argument("--ext", default="mp4", help="Video file extension to search (default: mp4).")
    p.add_argument("--pattern", default="talking", help="Substring that must appear in the file's path to process (case-insensitive).")
    args = p.parse_args()

    # Basic checks
    if not args.target_dir.is_dir():
        print(f"ERROR: target_dir not found: {args.target_dir}", file=sys.stderr)
        sys.exit(2)
    if shutil.which(args.ffmpeg) is None:
        print(f"ERROR: ffmpeg not found or not executable: {args.ffmpeg}", file=sys.stderr)
        sys.exit(2)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Gather candidates
    pattern_lower = args.pattern.lower() if args.pattern else None
    mp4s = list(args.target_dir.rglob(f"*.{args.ext}"))
    if pattern_lower:
        mp4s = [p for p in mp4s if pattern_lower in str(p.relative_to(args.target_dir)).lower()]

    converted = []
    skipped = 0
    failed = 0

    for in_mp4 in tqdm(mp4s):
        rel = in_mp4.relative_to(args.target_dir)
        out_wav = (args.output_dir / rel).with_suffix(".wav")
        if out_wav.exists() and not args.overwrite:
            skipped += 1
            continue
        code, err = extract_wav(in_mp4, out_wav, args.ffmpeg, args.sr, args.channels, args.overwrite)
        if code == 0:
            converted.append(out_wav.resolve())
        else:
            failed += 1
            print(f"[FAIL] {in_mp4} -> {out_wav}\n{err}\n", file=sys.stderr)

    # Write list file
    list_path = args.output_dir / args.list_file
    with open(list_path, "w", encoding="utf-8") as f:
        for pth in converted:
            f.write(str(pth) + "\n")

    # Summary
    print(f"Found {len(mp4s)} *.{args.ext} files matching pattern '{args.pattern}'.")
    print(f"Converted: {len(converted)} | Skipped (exists): {skipped} | Failed: {failed}")
    print(f"WAV list written to: {list_path}")

if __name__ == "__main__":
    main()