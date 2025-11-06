import google.generativeai as genai
from PIL import Image
from io import BytesIO
from glob import glob
from pathlib import Path
import os
import time
from tqdm import tqdm
import random
from tools.behavior.common_paths import raw_image_dir as RAW_IMAGE_DIR
from tools.behavior.common_paths import neutral_pose_image_dir as NEUTRAL_POSE_IMAGE_DIR

genai.configure(api_key="AIzaSyAYiUXmV5b7Y-dI4u6RJSFRCY09Jn3L-H8")
model = genai.GenerativeModel("gemini-2.5-flash-image")
save_dir = NEUTRAL_POSE_IMAGE_DIR
os.makedirs(save_dir, exist_ok=True)

prompt = (
    "Make the face front-facing and upright with neutral expression. "
    "Eyes open, mouth closed, looking straight ahead. "
)
negative = "eyes wide open"

# Load the input image
ref_img_list = sorted(glob(str(Path(RAW_IMAGE_DIR) / "*.png")) + glob(str(Path(RAW_IMAGE_DIR) / "*.jpg")))
for idx, ref_img_path in tqdm(enumerate(ref_img_list)):
    time.sleep(random.uniform(1.0, 3.0))
    save_path = Path(save_dir) / f"{Path(ref_img_path).stem}.png"
    #
    if save_path.exists():
        print(f"✅ Already exists: {save_path}")
        continue
    #
    with open(ref_img_path, "rb") as f:
        image_bytes = f.read()
    #
    response = model.generate_content(
        contents=[
            {
                "inline_data": {
                    "mime_type": "image/png",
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
