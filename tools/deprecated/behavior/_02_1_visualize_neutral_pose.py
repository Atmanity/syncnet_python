"""
Visualize neutral pose frames sorted by head pose angles (yaw, pitch, roll).

INPUT: neutral_pose_csv containing participant_id, pose angles, and image_path
OUTPUT: Flask web server displaying frames sorted by yaw, pitch, and roll
        + Standalone HTML file with all images embedded
"""

import os
import base64
import json
import pandas as pd
from pathlib import Path
from PIL import Image
from io import BytesIO
from flask import Flask, render_template, jsonify, send_from_directory
from tools.behavior.common_paths import (
    neutral_pose_csv as NEUTRAL_POSE_CSV,
    dataset_name as DATASET_NAME,
    neutral_pose_frames_dir as NEUTRAL_POSE_FRAMES_DIR
)


# Create Flask app with template folder
template_folder = os.path.abspath(os.path.join(os.path.dirname(__file__), 'visualize_neutral_pose'))
app = Flask(__name__, template_folder=template_folder)


def load_pose_data():
    """Load CSV and return sorted data by each angle."""
    df = pd.read_csv(NEUTRAL_POSE_CSV)
    
    # Calculate pose_sum (sum of absolute values)
    df['pose_sum'] = abs(df['yaw']) + abs(df['pitch']) + abs(df['roll'])
    
    data = {
        'yaw': [],
        'pitch': [],
        'roll': [],
        'pose_sum': [],
        'expr_score': []
    }
    
    # Sort by each angle, pose_sum, and expr_score
    for angle in ['yaw', 'pitch', 'roll', 'pose_sum', 'expr_score']:
        sorted_df = df.sort_values(angle).reset_index(drop=True)
        for _, row in sorted_df.iterrows():
            data[angle].append({
                'pid': row['participant_id'],
                'yaw': float(row['yaw']),
                'pitch': float(row['pitch']),
                'roll': float(row['roll']),
                'expr_score': float(row['expr_score']),
                'gaze_angle': float(row.get('gaze_angle', 0.0)),
                'smile_strength': float(row.get('smile_strength', 0.0)),
                'value': float(row[angle]),
                'image': row['image_path'],
                'filename': Path(row['image_path']).name
            })
    
    return data


@app.route('/')
def index():
    """Main visualization page."""
    return render_template('index.html')


@app.route('/api/data')
def api_data():
    """JSON API endpoint for pose data."""
    return jsonify(load_pose_data())


@app.route('/images/<filename>')
def serve_image(filename):
    """Serve image files from neutral frames directory."""
    frame_dir = Path(NEUTRAL_POSE_FRAMES_DIR)
    if frame_dir.exists():
        return send_from_directory(str(frame_dir.resolve()), filename)
    return "File not found", 404


def generate_standalone_html():
    """Generate a standalone HTML file with all images embedded as base64."""
    print("📊 Generating standalone HTML with embedded images...")
    
    df = pd.read_csv(NEUTRAL_POSE_CSV)
    
    # Convert to absolute path
    frame_dir = Path(NEUTRAL_POSE_FRAMES_DIR).resolve()
    print(f"Looking for frames in: {frame_dir}")
    
    if not frame_dir.exists():
        print(f"❌ Frame directory not found: {frame_dir}")
        return None
    
    # Calculate pose_sum (sum of absolute values)
    df['pose_sum'] = abs(df['yaw']) + abs(df['pitch']) + abs(df['roll'])
    
    # Prepare data with embedded images
    data = {'yaw': [], 'pitch': [], 'roll': [], 'pose_sum': [], 'expr_score': []}
    loaded_count = 0
    missing_count = 0
    
    for angle in ['yaw', 'pitch', 'roll', 'pose_sum', 'expr_score']:
        sorted_df = df.sort_values(angle).reset_index(drop=True)
        for _, row in sorted_df.iterrows():
            filename = Path(row['image_path']).name
            img_path = frame_dir / filename
            
            # Convert image to base64 (JPG format for compression)
            img_base64 = ""
            if img_path.exists():
                try:
                    # Open PNG and convert to JPG
                    img = Image.open(img_path).convert('RGB')
                    img_buffer = BytesIO()
                    img.save(img_buffer, format='JPEG', quality=85)  # 85% quality
                    img_base64 = base64.b64encode(img_buffer.getvalue()).decode('utf-8')
                    loaded_count += 1
                except Exception as e:
                    print(f"⚠️ Error loading {filename}: {e}")
                    missing_count += 1
            else:
                print(f"⚠️ Image not found: {img_path}")
                missing_count += 1
            
            data[angle].append({
                'pid': row['participant_id'],
                'yaw': float(row['yaw']),
                'pitch': float(row['pitch']),
                'roll': float(row['roll']),
                'expr_score': float(row['expr_score']),
                'gaze_angle': float(row.get('gaze_angle', 0.0)),
                'smile_strength': float(row.get('smile_strength', 0.0)),
                'value': float(row[angle]),
                'image': img_base64
            })
    
    print(f"✅ Loaded {loaded_count} images, {missing_count} missing")
    
    # HTML template with embedded data and images
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Neutral Pose Visualization</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1600px;
            margin: 0 auto;
            background: white;
            border-radius: 12px;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
            padding: 30px;
        }
        
        h1 {
            text-align: center;
            color: #333;
            margin-bottom: 30px;
            font-size: 2em;
        }
        
        .controls {
            display: flex;
            justify-content: center;
            gap: 15px;
            margin-bottom: 30px;
            flex-wrap: wrap;
        }
        
        .btn {
            padding: 12px 24px;
            font-size: 1em;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            transition: all 0.3s ease;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        
        .btn-angle {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }
        
        .btn-angle:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(102, 126, 234, 0.4);
        }
        
        .btn-angle.active {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            box-shadow: 0 8px 20px rgba(245, 87, 108, 0.4);
        }
        
        .info {
            text-align: center;
            color: #666;
            margin-bottom: 20px;
            font-size: 0.95em;
        }
        
        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }
        
        .card {
            background: #f8f9fa;
            border-radius: 8px;
            overflow: hidden;
            transition: all 0.3s ease;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
        }
        
        .card:hover {
            transform: translateY(-5px);
            box-shadow: 0 8px 20px rgba(0, 0, 0, 0.15);
        }
        
        .image-container {
            width: 100%;
            aspect-ratio: 1;
            background: #e9ecef;
            overflow: hidden;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        
        .image-container img {
            width: 100%;
            height: 100%;
            object-fit: cover;
        }
        
        .image-container .placeholder {
            color: #adb5bd;
            font-size: 12px;
            text-align: center;
        }
        
        .card-info {
            padding: 12px;
            background: white;
        }
        
        .card-title {
            font-weight: 600;
            color: #333;
            font-size: 0.9em;
            margin-bottom: 6px;
        }
        
        .card-value {
            color: #f5576c;
            font-size: 0.85em;
            font-weight: 700;
            margin-bottom: 4px;
        }
        
        .card-poses {
            font-size: 0.75em;
            color: #666;
            line-height: 1.4;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎯 Neutral Pose Visualization</h1>
        
        <div class="controls">
            <button class="btn btn-angle active" data-angle="yaw">Yaw (Y)</button>
            <button class="btn btn-angle" data-angle="pitch">Pitch (P)</button>
            <button class="btn btn-angle" data-angle="roll">Roll (R)</button>
            <button class="btn btn-angle" data-angle="pose_sum">Pose Sum (|Y|+|P|+|R|)</button>
            <button class="btn btn-angle" data-angle="expr_score">Expression Score</button>
        </div>
        
        <div class="info" id="info">
            Click a button to view frames sorted by head angle
        </div>
        
        <div id="content"></div>
    </div>
    
    <script>
        const allData = JSON.parse(""" + json.dumps(json.dumps(data)) + """);
        let currentAngle = 'yaw';
        
        // Setup angle buttons
        document.querySelectorAll('.btn-angle').forEach(btn => {
            btn.addEventListener('click', () => {
                document.querySelectorAll('.btn-angle').forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                currentAngle = btn.dataset.angle;
                renderGrid(currentAngle);
            });
        });
        
        function renderGrid(angle) {
            const frames = allData[angle] || [];
            const angleLabels = { yaw: 'Yaw', pitch: 'Pitch', roll: 'Roll', pose_sum: 'Pose Sum', expr_score: 'Expression Score' };
            
            let html = `<div class="info">Showing ${frames.length} frames sorted by ${angleLabels[angle]}</div>`;
            html += '<div class="grid">';
            
            frames.forEach(frame => {
                const value = frame.value.toFixed(2);
                const imgSrc = frame.image ? `data:image/jpeg;base64,${frame.image}` : '';
                html += `
                    <div class="card">
                        <div class="image-container">
                            ${imgSrc ? `<img src="${imgSrc}" alt="${frame.pid}">` : '<div class="placeholder">No Image</div>'}
                        </div>
                        <div class="card-info">
                            <div class="card-title">${frame.pid}</div>
                            <div class="card-value">${angleLabels[angle]}: ${value}°</div>
                            <div class="card-poses">
                                Y: ${frame.yaw.toFixed(1)}°<br>
                                P: ${frame.pitch.toFixed(1)}°<br>
                                R: ${frame.roll.toFixed(1)}°<br>
                                Gaze: ${frame.gaze_angle.toFixed(2)}
                            </div>
                        </div>
                    </div>
                `;
            });
            
            html += '</div>';
            document.getElementById('content').innerHTML = html;
        }
        
        // Initial render
        renderGrid(currentAngle);
    </script>
</body>
</html>
"""
    
    output_path = Path(NEUTRAL_POSE_CSV).parent / f"neutral_pose_visualization_{DATASET_NAME}.html"
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"✅ Standalone HTML saved to: {output_path}")
    print(f"📦 File size: {output_path.stat().st_size / (1024*1024):.2f} MB")
    return output_path


if __name__ == '__main__':
    import sys
    
    # Check command line arguments
    if len(sys.argv) > 1 and sys.argv[1] == '--export':
        # Generate standalone HTML
        generate_standalone_html()
    else:
        # Run Flask server
        PORT = os.getenv('PORT', '9725')
        print(f"Starting Flask server on http://0.0.0.0:{PORT}")
        print(f"Or run with --export flag to generate standalone HTML:")
        print(f"  python _02_1_visualize_neutral_pose.py --export")
        app.run(host='0.0.0.0', port=PORT, debug=True)
