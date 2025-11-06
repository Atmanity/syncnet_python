#!/usr/bin/env python3
"""
Visualize pose CSV results using Flask.

Features:
- Shows sample frames for each emotion
- Displays pose information (yaw, pitch, roll)
- Interactive web interface
"""

import os
import pandas as pd
import cv2
import base64
from pathlib import Path
from flask import Flask, render_template_string
from collections import Counter

from tools.behavior.common_paths import all_video_csv as CSV_PATH

app = Flask(__name__)

# HTML template
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Pose & Emotion Visualization</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }
        h1 {
            color: #333;
        }
        .stats {
            background: white;
            padding: 20px;
            border-radius: 8px;
            margin-bottom: 30px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        .emotion-section {
            background: white;
            padding: 20px;
            margin-bottom: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        .emotion-title {
            font-size: 24px;
            color: #2c3e50;
            margin-bottom: 15px;
            border-bottom: 2px solid #3498db;
            padding-bottom: 10px;
        }
        .samples-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }
        .sample-card {
            border: 1px solid #ddd;
            border-radius: 4px;
            padding: 10px;
            background: #fafafa;
        }
        .sample-card img {
            width: 100%;
            height: auto;
            border-radius: 4px;
        }
        .info {
            margin-top: 10px;
            font-size: 12px;
            color: #555;
        }
        .info-row {
            margin: 5px 0;
        }
        .label {
            font-weight: bold;
            color: #2c3e50;
        }
        .stat-item {
            display: inline-block;
            margin-right: 30px;
            font-size: 16px;
        }
    </style>
</head>
<body>
    <h1>🎭 Pose & Emotion Visualization</h1>
    
    <div class="stats">
        <h2>📊 Dataset Statistics</h2>
        <div class="stat-item"><span class="label">Total Frames:</span> {{ total_frames }}</div>
        <div class="stat-item"><span class="label">Total Videos:</span> {{ total_videos }}</div>
        <div class="stat-item"><span class="label">Participants:</span> {{ total_participants }}</div>
        <br><br>
        <h3>Emotion Distribution:</h3>
        {% for emotion, count in emotion_counts.items() %}
        <div class="stat-item"><span class="label">{{ emotion }}:</span> {{ count }} ({{ "%.1f"|format(count/total_frames*100) }}%)</div>
        {% endfor %}
    </div>
    
    {% for emotion, samples in samples_by_emotion.items() %}
    <div class="emotion-section">
        <div class="emotion-title">{{ emotion }} ({{ emotion_counts[emotion] }} frames)</div>
        <div class="samples-grid">
            {% for sample in samples %}
            <div class="sample-card">
                <img src="data:image/jpeg;base64,{{ sample.image }}" alt="{{ emotion }}">
                <div class="info">
                    <div class="info-row"><span class="label">Participant:</span> {{ sample.participant_id }}</div>
                    <div class="info-row"><span class="label">Frame:</span> {{ sample.frame_index }}</div>
                    <div class="info-row"><span class="label">Yaw:</span> {{ "%.1f"|format(sample.yaw) }}°</div>
                    <div class="info-row"><span class="label">Pitch:</span> {{ "%.1f"|format(sample.pitch) }}°</div>
                    <div class="info-row"><span class="label">Roll:</span> {{ "%.1f"|format(sample.roll) }}°</div>
                </div>
            </div>
            {% endfor %}
        </div>
    </div>
    {% endfor %}
</body>
</html>
"""

def frame_to_base64(video_path: str, frame_index: int) -> str:
    """Extract frame from video and convert to base64."""
    try:
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = cap.read()
        cap.release()
        
        if ret and frame is not None:
            # Resize for web display
            height, width = frame.shape[:2]
            max_width = 400
            if width > max_width:
                scale = max_width / width
                new_width = int(width * scale)
                new_height = int(height * scale)
                frame = cv2.resize(frame, (new_width, new_height))
            
            # Encode to JPEG
            _, buffer = cv2.imencode('.jpg', frame)
            img_base64 = base64.b64encode(buffer).decode('utf-8')
            return img_base64
        else:
            return ""
    except Exception as e:
        print(f"Error extracting frame: {e}")
        return ""

@app.route('/')
def index():
    print(f"Loading CSV from {CSV_PATH}...")
    df = pd.read_csv(CSV_PATH)
    
    # Filter out rows with missing emotion
    df = df[df['emotion'].notna()]
    
    # Statistics
    total_frames = len(df)
    total_videos = df['video_path'].nunique()
    total_participants = df['participant_id'].nunique()
    emotion_counts = df['emotion'].value_counts().to_dict()
    
    # Sample frames for each emotion
    samples_per_emotion = 6  # Number of samples to show per emotion
    samples_by_emotion = {}
    
    for emotion in df['emotion'].unique():
        emotion_df = df[df['emotion'] == emotion]
        
        # Sample randomly
        if len(emotion_df) > samples_per_emotion:
            sampled = emotion_df.sample(n=samples_per_emotion, random_state=42)
        else:
            sampled = emotion_df
        
        samples = []
        for idx, row in sampled.iterrows():
            img_base64 = frame_to_base64(row['video_path'], int(row['frame_index']))
            if img_base64:  # Only add if frame extraction succeeded
                samples.append({
                    'image': img_base64,
                    'participant_id': row['participant_id'],
                    'frame_index': int(row['frame_index']),
                    'yaw': float(row['yaw']),
                    'pitch': float(row['pitch']),
                    'roll': float(row['roll'])
                })
        
        if samples:  # Only add if we have valid samples
            samples_by_emotion[emotion] = samples
    
    return render_template_string(
        HTML_TEMPLATE,
        total_frames=total_frames,
        total_videos=total_videos,
        total_participants=total_participants,
        emotion_counts=emotion_counts,
        samples_by_emotion=samples_by_emotion
    )

if __name__ == '__main__':
    print(f"🚀 Starting visualization server...")
    print(f"📊 Loading data from: {CSV_PATH}")
    print(f"🌐 Open http://localhost:5001 in your browser")
    app.run(debug=True, host='0.0.0.0', port=5001)

