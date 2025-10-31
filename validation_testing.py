import os
import json
import pandas as pd
from PIL import Image

# Path to test videos with detected face boxes
TEST_VIDEOS_DIR = "public_test_videos"  # <-- update this
OUT_DIR = "splits"

os.makedirs(OUT_DIR, exist_ok=True)

data = []

# Compute average face–frame ratio per video
for video in os.listdir(TEST_VIDEOS_DIR):
    boxes_path = os.path.join(TEST_VIDEOS_DIR, video, "boxes.json")
    if not os.path.exists(boxes_path):
        continue

    # Read any frame to get resolution
    frame0 = os.path.join(TEST_VIDEOS_DIR, video, "frame0.jpg")
    if not os.path.exists(frame0):
        continue

    frame = Image.open(frame0)
    w, h = frame.size
    frame_area = w * h

    boxes = json.load(open(boxes_path))
    ratios = []
    for b in boxes:
        x1, y1, x2, y2 = b
        ratios.append(((x2 - x1) * (y2 - y1)) / frame_area)

    if len(ratios) == 0:
        continue

    avg_ratio = sum(ratios) / len(ratios)
    data.append({"video": video, "avg_ratio": avg_ratio})

df = pd.DataFrame(data)

# Group by face–frame ratio range
bins = [0, 0.05, 0.10, 0.20, 1.0]
labels = ["0_5", "5_10", "10_20", "20_100"]

df["ratio_group"] = pd.cut(df["avg_ratio"], bins=bins, labels=labels, include_lowest=True)

# Export 4 CSVs
for label in labels:
    df[df["ratio_group"] == label].to_csv(f"{OUT_DIR}/test_{label}.csv", index=False)

print("✅ Split CSVs created in:", OUT_DIR)
