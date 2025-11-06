import google.generativeai as genai
from PIL import Image
from io import BytesIO
from glob import glob
from pathlib import Path
import os
import time
from tqdm import tqdm
import random
from tools.deprecated.behavior.common_paths import neutral_pose_frames_dir as NEUTRAL_POSE_FRAMES_DIR

genai.configure(api_key="AIzaSyAYiUXmV5b7Y-dI4u6RJSFRCY09Jn3L-H8")
model = genai.GenerativeModel("gemini-2.5-flash-image")
neutral_pose_dir = NEUTRAL_POSE_FRAMES_DIR
save_dir = NEUTRAL_POSE_FRAMES_DIR / "nanobanana"
os.makedirs(save_dir, exist_ok=True)

prompt = (
    "Make the face front-facing and upright with neutral expression. "
    "Eyes open, mouth closed, looking straight ahead. "
)
negative = "eyes wide open"
# negative = "tilted head, off-center, looking sideways, open mouth, closed eyes, exaggerated expressions"

# Load the input image
ref_img_list = sorted(glob(str(Path(neutral_pose_dir) / "*.png")))
for idx, ref_img_path in tqdm(enumerate(ref_img_list)):
    # if idx < 198: continue
    time.sleep(random.uniform(1.0, 3.0))
    save_path = Path(save_dir) / Path(ref_img_path).name
    with open(ref_img_path, "rb") as f:
        image_bytes = f.read()
    #
    response = model.generate_content(
        contents=[
            {
                "inline_data": {
                    "mime_type": "image/png",   # ✅ 반드시 필요
                    "data": image_bytes
                }
            },
            {"text": prompt},
            {"text": "Do not: " + negative},
        ]
    )
    #
    # Save the neutral image into the file
    for part in response.candidates[0].content.parts:
        if part.inline_data:
            Image.open(BytesIO(part.inline_data.data)).save(save_path)
            print(f"✅ Saved {save_path}")
