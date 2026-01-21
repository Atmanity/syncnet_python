import argparse
import random
import shutil
import subprocess
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
TARGET_FPS = 25


def run(cmd):
    subprocess.run(cmd, check=True)


def get_duration(media_path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=nokey=1:noprint_wrappers=1",
        str(media_path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    return float(out)


def video_has_audio(video_path: Path) -> bool:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a",
        "-show_entries", "stream=index",
        "-of", "csv=p=0",
        str(video_path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    return out != ""


def extract_frames(video_path: Path, frames_dir: Path):
    frames_dir.mkdir(parents=True, exist_ok=True)
    run([
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vf", "fps=1",
        str(frames_dir / "frame_%05d.png"),
    ])


def pick_random_image(frame_dir: Path) -> Path:
    imgs = [p for p in frame_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    if not imgs:
        raise RuntimeError(f"No images found in {frame_dir}")
    return random.choice(imgs)


def extract_video_segment(
    src_video: Path,
    out_video: Path,
    segment_len: float,
):
    duration = get_duration(src_video)

    if duration > segment_len:
        start = random.uniform(0, duration - segment_len)
        seg_len = segment_len
        print(f"[VIDEO] {src_video.stem}: {start:.2f}s → {start + seg_len:.2f}s")
    else:
        start = 0.0
        seg_len = duration
        print(f"[VIDEO] {src_video.stem}: full video ({duration:.2f}s)")

    run([
        "ffmpeg", "-y",
        "-ss", f"{start:.3f}",
        "-i", str(src_video),
        "-t", f"{seg_len:.3f}",
        "-vf", f"fps={TARGET_FPS}",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-an",
        str(out_video),
    ])


def extract_audio_first_segment(
    src_video: Path,
    out_audio: Path,
    segment_len: float,
):
    """
    Priority:
    1. Use external WAV if exists
    2. Else extract from video
    """
    wav_path = src_video.with_suffix(".wav")

    if wav_path.exists():
        duration = get_duration(wav_path)
        seg_len = min(segment_len, duration)
        print(f"[AUDIO] using WAV: {wav_path.name} (0 → {seg_len:.2f}s)")

        run([
            "ffmpeg", "-y",
            "-ss", "0",
            "-i", str(wav_path),
            "-t", f"{seg_len:.3f}",
            "-acodec", "pcm_s16le",
            "-ar", "48000",
            "-ac", "2",
            str(out_audio),
        ])
        return

    if video_has_audio(src_video):
        duration = get_duration(src_video)
        seg_len = min(segment_len, duration)
        print(f"[AUDIO] extracted from video (0 → {seg_len:.2f}s)")

        run([
            "ffmpeg", "-y",
            "-ss", "0",
            "-i", str(src_video),
            "-t", f"{seg_len:.3f}",
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "48000",
            "-ac", "2",
            str(out_audio),
        ])
        return

    print(f"[AUDIO] no audio found for {src_video.name}, skipping.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list_file", required=True,
                        help="Text file of absolute video paths")
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--segment_len", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    with open(args.list_file) as f:
        video_paths = [Path(l.strip()) for l in f if l.strip()]

    for video_path in video_paths:
        if not video_path.exists():
            raise FileNotFoundError(video_path)

        stem = video_path.stem
        identity_dir = output_root / stem
        identity_dir.mkdir(parents=True, exist_ok=True)

        frame_dir = video_path.parent / stem

        # ---------- FRAMES ----------
        if not frame_dir.exists():
            print(f"[FRAME] extracting frames for {stem}")
            extract_frames(video_path, frame_dir)

        image_path = pick_random_image(frame_dir)

        out_video = identity_dir / f"{stem}_v_0.mp4"
        out_audio = identity_dir / f"{stem}_a_0.wav"
        out_image = identity_dir / f"{stem}_i_0{image_path.suffix}"

        # ---------- VIDEO ----------
        extract_video_segment(
            src_video=video_path,
            out_video=out_video,
            segment_len=args.segment_len,
        )

        # ---------- AUDIO ----------
        extract_audio_first_segment(
            src_video=video_path,
            out_audio=out_audio,
            segment_len=args.segment_len,
        )

        # ---------- IMAGE ----------
        shutil.copy2(image_path, out_image)

        print(f"[OK] {stem}")

    print(f"\nDone. Output saved to:\n{output_root.resolve()}")


if __name__ == "__main__":
    main()
