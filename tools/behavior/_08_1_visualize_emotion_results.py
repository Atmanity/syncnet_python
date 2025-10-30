#!/usr/bin/env python3
"""
Emotion Prediction Results Visualization

Visualizes emotion predictions from checkpoint CSV files with grouped samples.

== Usage ==

1. Run web server on port 5001:
   $ PYTHONPATH=./ python tools/behavior/_08_1_visualize_emotion_results.py 5001
   
2. Save as standalone HTML:
   $ PYTHONPATH=./ python tools/behavior/_08_1_visualize_emotion_results.py --save
   
3. Save HTML + run web server:
   $ PYTHONPATH=./ python tools/behavior/_08_1_visualize_emotion_results.py --save 5001

== Output ==
- Web: http://localhost:5001
- HTML: data/behavior_analysis/{dataset_name}_emotion_visualization.html

== Features ==
- Auto-loads checkpoint files
- Groups by emotion with 5 random samples each
- Responsive grid layout with color-coded emotions
- All images embedded as base64 in HTML
"""

import os
import glob
import pandas as pd
import numpy as np
from flask import Flask, render_template_string, jsonify
import cv2
import base64
from io import BytesIO
from tools.behavior.common_paths import BEHAV_ANAL, dataset_name

app = Flask(__name__)

# Checkpoint CSV paths
OUTPUT_CSV = os.path.join(BEHAV_ANAL, f"{dataset_name}_all_frames_pose_with_emotion.csv")


def get_checkpoint_files():
    """Get all checkpoint CSV files."""
    pattern = os.path.join(BEHAV_ANAL, "*_checkpoint_*.csv")
    files = sorted(glob.glob(pattern))
    print(f"DEBUG: Looking for pattern: {pattern}")
    print(f"DEBUG: Found {len(files)} checkpoint files: {files}")
    return files


def load_all_emotion_data():
    """Load all checkpoint data."""
    checkpoints = get_checkpoint_files()
    if not checkpoints:
        print("DEBUG: No checkpoint files found!")
        return None
    
    dfs = []
    for checkpoint_file in checkpoints:
        try:
            print(f"DEBUG: Loading {checkpoint_file}...")
            df = pd.read_csv(checkpoint_file)
            print(f"DEBUG: Loaded {len(df)} rows")
            dfs.append(df)
        except Exception as e:
            print(f"DEBUG: Error loading {checkpoint_file}: {e}")
            pass
    
    if dfs:
        result = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=['video_path', 'frame_index'])
        print(f"DEBUG: Total loaded: {len(result)} rows")
        return result
    
    print("DEBUG: No data frames loaded!")
    return None


def get_frame_from_video(video_path, frame_index):
    """Extract frame from video."""
    try:
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = cap.read()
        cap.release()
        
        if ret and frame is not None:
            # Maintain aspect ratio while fitting to max dimensions
            max_width = 400
            max_height = 300
            h, w = frame.shape[:2]
            
            # Calculate scaling factor
            scale = min(max_width / w, max_height / h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            
            # Resize maintaining aspect ratio
            frame = cv2.resize(frame, (new_w, new_h))
            
            _, buffer = cv2.imencode('.jpg', frame)
            img_base64 = base64.b64encode(buffer).decode()
            return img_base64
    except:
        pass
    return None


def generate_html_content():
    """Generate HTML content for visualization."""
    df = load_all_emotion_data()
    
    if df is None or len(df) == 0:
        return """
        <html>
        <body style="font-family: Arial; margin: 20px;">
        <h1>Emotion Results Visualization</h1>
        <p>No data found</p>
        </body>
        </html>
        """
    
    html = """
    <html>
    <head>
        <title>Emotion Results</title>
        <style>
            body { font-family: Arial; margin: 20px; background: #f5f5f5; }
            h1 { color: #333; }
            .stats { background: #e8f4f8; padding: 15px; border-radius: 5px; margin: 20px 0; }
            .emotion-section { margin: 30px 0; }
            .emotion-title { 
                font-size: 20px; 
                font-weight: bold; 
                color: white; 
                padding: 10px 15px; 
                border-radius: 5px;
                margin-bottom: 15px;
                display: inline-block;
            }
            .emotion-grid {
                display: grid;
                grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
                gap: 15px;
                margin-bottom: 30px;
            }
            .sample-card {
                background: white;
                border-radius: 8px;
                overflow: hidden;
                box-shadow: 0 2px 8px rgba(0,0,0,0.1);
                transition: transform 0.2s;
            }
            .sample-card:hover { transform: translateY(-5px); }
            .sample-card img { width: 100%; height: auto; display: block; }
            .sample-info {
                padding: 10px;
                font-size: 12px;
                color: #666;
            }
            .sample-info p { margin: 3px 0; }
        </style>
    </head>
    <body>
        <h1>🎬 Emotion Prediction Results</h1>
        <div class="stats">
            <p><strong>Total processed:</strong> """ + str(len(df)) + """ rows</p>
        </div>
    """
    
    # Group by emotion
    emotions = df['emotion'].value_counts()
    samples_per_emotion = 5
    
    # Color map for emotions
    color_map = {
        'Happiness': '#FFD700',
        'Sadness': '#4169E1',
        'Anger': '#DC143C',
        'Fear': '#8B008B',
        'Surprise': '#FF8C00',
        'Disgust': '#228B22',
        'Neutral': '#A9A9A9'
    }
    
    # Display each emotion
    for emotion, count in emotions.items():
        if pd.isna(emotion):
            emotion_label = '❓ Unknown'
            color = '#999999'
        else:
            emotion_label = f"😊 {emotion}"
            color = color_map.get(emotion, '#999999')
        
        # Get random samples for this emotion
        emotion_df = df[df['emotion'] == emotion] if pd.notna(emotion) else df[df['emotion'].isna()]
        samples = emotion_df.sample(n=min(samples_per_emotion, len(emotion_df)), random_state=42)
        
        html += f"""
        <div class="emotion-section">
            <div class="emotion-title" style="background: {color};">{emotion_label} ({count})</div>
            <div class="emotion-grid">
        """
        
        for _, row in samples.iterrows():
            video_path = row['video_path']
            frame_index = int(row['frame_index'])
            participant = row.get('participant_id', 'N/A')
            
            img_base64 = get_frame_from_video(video_path, frame_index)
            
            if img_base64:
                html += f"""
                <div class="sample-card">
                    <img src="data:image/jpeg;base64,{img_base64}" alt="Frame">
                    <div class="sample-info">
                        <p><strong>{os.path.basename(video_path)}</strong></p>
                        <p>Frame: {frame_index}</p>
                        <p>P: {participant}</p>
                    </div>
                </div>
                """
        
        html += """
            </div>
        </div>
        """
    
    html += """
    </body>
    </html>
    """
    
    return html


def save_standalone_html(output_path=None):
    """Generate and save standalone HTML file."""
    if output_path is None:
        output_path = os.path.join(BEHAV_ANAL, f"{dataset_name}_emotion_visualization.html")
    
    print(f"Generating standalone HTML...")
    html_content = generate_html_content()
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"✓ Saved to {output_path}")
    return output_path


@app.route('/')
def index():
    """Main page grouped by emotion."""
    return render_template_string(generate_html_content())


@app.route('/api/stats')
def get_stats():
    """Get emotion statistics."""
    df = load_all_emotion_data()
    
    if df is None:
        return jsonify({'error': 'No data'})
    
    stats = {
        'total_rows': len(df),
        'emotion_distribution': df['emotion'].value_counts().to_dict(),
        'null_emotions': int(df['emotion'].isna().sum())
    }
    
    return jsonify(stats)


if __name__ == '__main__':
    import sys
    
    # Parse arguments
    port = 5000
    save_html = False
    
    for arg in sys.argv[1:]:
        if arg == '--save':
            save_html = True
        else:
            try:
                port = int(arg)
            except:
                pass
    
    # Save standalone HTML if requested
    if save_html:
        output_html = save_standalone_html()
        print(f"✓ Standalone HTML saved")
    
    # Start Flask server
    print(f"Starting Flask app on port {port}...")
    print(f"Open http://localhost:{port} in your browser")
    print(f"Press Ctrl+C to stop")
    app.run(debug=False, host='0.0.0.0', port=port)
