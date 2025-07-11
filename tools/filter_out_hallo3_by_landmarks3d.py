import json
from pathlib import Path

json_dir = Path("detections_json_hallo3/")
json_list = sorted(list(json_dir.glob("*.json")))

json_path = json_list[0]
with open(json_path, 'r') as f:
    data = json.load(f)[0]

print(data)

for sample in data:
    if sample['landmark_68'] is None:
        print(sample)
        break