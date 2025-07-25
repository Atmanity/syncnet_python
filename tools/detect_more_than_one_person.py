#!/usr/bin/env python
import os
import sys
import subprocess
import tempfile
import torch
from pathlib import Path
from pyannote.audio import Pipeline
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial


# ================================= CONFIG =================================== #
TARGET_SR = 16_000                         # sample‑rate expected by the model
# dataset_name = "the_skin_deep"
# dataset_name = "psychology_is"
# dataset_name = "amplify_me_hub"
dataset_name = "the_wellness_theory"
dataset_name_kebab = dataset_name.replace("_", "-")
dataset_name_capitalized = "".join([p.capitalize() for p in dataset_name.split("_")])
ROOT_DIR  = f"/mnt/wd1/data/youtube_zikai/{dataset_name}/"
LISTENING_TXT = f"{dataset_name_capitalized}_listening_video_paths.txt"

# Performance tuning - adjust based on your system:
NUM_WORKERS = 16                            # Start with 4, increase if you have more GPU memory
BATCH_SIZE = 50                            # Process files in smaller batches to save memory

# Set environment variables for better performance
os.environ['CUDA_LAUNCH_BLOCKING'] = '0'   # Async CUDA operations
os.environ['OMP_NUM_THREADS'] = '1'        # Avoid oversubscription

# ============================================================================= #

# input list --------------------------------------------------------- #
with open(LISTENING_TXT, "r") as f:
    rel_paths = [line.rstrip() for line in f.readlines()]
media_files = [os.path.join(ROOT_DIR, rel_path) for rel_path in rel_paths]

# Filter out files that don't exist to avoid wasted processing
media_files = [f for f in media_files if os.path.exists(f)]
print(f"Found {len(media_files)} existing files to process")


def _to_temp_wav(src: Path) -> Path:
    """Extract mono 16‑kHz WAV from any media file and return its path."""
    fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)                   # we'll let ffmpeg write the file
    cmd = [
        "ffmpeg", "-loglevel", "quiet", "-y",
        "-i", str(src),
        "-ac", "1", "-ar", str(TARGET_SR), "-vn",
        wav_path,
    ]
    subprocess.run(cmd, check=True)
    return Path(wav_path)


def init_worker():
    """Initialize pipeline for each worker process."""
    global pipe
    pipe = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
    )
    # Use GPU if available, but be careful with multiple processes
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipe.to(device)


def count_speakers_worker(media_path: str) -> tuple[str, int, str]:
    """Worker function to count speakers in a media file.

    Returns:
        tuple: (media_path, speaker_count, status)
    """
    try:
        media = Path(media_path)
        if not media.exists():
            return media_path, 0, f"FileNotFoundError: {media_path}"

        # ensure the pipeline sees a plain WAV
        if media.suffix.lower() == ".wav":
            wav_path, cleanup = media, False
        else:
            wav_path, cleanup = _to_temp_wav(media), True

        try:
            diar = pipe({"uri": media.stem, "audio": str(wav_path)})
            speaker_count = len(diar.labels())
            status = f"{'multiple' if speaker_count > 1 else 'single'} ({speaker_count} speaker{'s' if speaker_count != 1 else ''})"
            return media_path, speaker_count, status
        finally:
            if cleanup:
                wav_path.unlink(missing_ok=True)

    except Exception as e:
        return media_path, 0, f"error → {e}"


# ------------------------------- main loop --------------------------------- #
print(f"Processing {len(media_files)} files with {NUM_WORKERS} workers...")

more_than_one = []
failed_files = []

# Use ProcessPoolExecutor for parallel processing
with ProcessPoolExecutor(max_workers=NUM_WORKERS, initializer=init_worker) as executor:
    # Submit all tasks
    future_to_path = {executor.submit(count_speakers_worker, path): path for path in media_files}

    # Process results as they complete
    with tqdm(total=len(media_files), desc="Processing files") as pbar:
        for future in as_completed(future_to_path):
            path, speaker_count, status = future.result()

            if "error" in status:
                print(f"{path}: {status}", file=sys.stderr)
                failed_files.append(path)
            else:
                print(f"{path}: {status}")
                if speaker_count > 1:
                    more_than_one.append(path)

            pbar.update(1)

# Write results
with open(f"{dataset_name_kebab}_more_than_one.txt", "w") as f:
    f.write("\n".join(more_than_one))

# Write failed files for review
if failed_files:
    with open(f"{dataset_name_kebab}_failed.txt", "w") as f:
        f.write("\n".join(failed_files))
    print(f"\n{len(failed_files)} files failed to process. See {dataset_name_kebab}_failed.txt")

print(f"\nSummary:")
print(f"  Total files: {len(media_files)}")
print(f"  Multiple speakers: {len(more_than_one)}")
print(f"  Failed: {len(failed_files)}")
print(f"  Results written to: {dataset_name_kebab}_more_than_one.txt")
