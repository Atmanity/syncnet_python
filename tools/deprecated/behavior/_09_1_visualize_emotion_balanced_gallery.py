#!/usr/bin/env python3
"""
Emotion Balanced Gallery Visualization

Visualizes emotion-balanced video gallery with Flask web interface.

== Usage ==

1. Run web server on port 5002:
   $ PYTHONPATH=./ python tools/behavior/_09_1_visualize_emotion_balanced_gallery.py 5002
   
2. Save as standalone HTML:
   $ PYTHONPATH=./ python tools.behavior/_09_1_visualize_emotion_balanced_gallery.py --save
   
3. Save HTML + run web server:
   $ PYTHONPATH=./ python tools/behavior/_09_1_visualize_emotion_balanced_gallery.py --save 5002

== Output ==
- Web: http://localhost:5002
- HTML: data/behavior_analysis/{dataset_name}_gallery_visualization.html

== Features ==
- Displays emotion-balanced gallery with one frame per emotion per participant
- Responsive grid layout with color-coded emotions
- Participant selector and emotion filter
- All images embedded as base64 in HTML
- API endpoints for statistics and data
"""

import os
import sys
import pandas as pd
import numpy as np
from flask import Flask, render_template_string, jsonify, request, send_file
import cv2
import base64
from io import BytesIO
from pathlib import Path
from tools.deprecated.behavior.common_paths import gallery_csv as GALLERY_CSV

app = Flask(__name__)

# Cache for gallery data
_gallery_cache = None
_participants_cache = None


def load_gallery_data():
    """Load gallery CSV data."""
    global _gallery_cache, _participants_cache
    
    if _gallery_cache is None:
        if not os.path.exists(str(GALLERY_CSV)):
            print(f"⚠️  Gallery CSV not found: {GALLERY_CSV}")
            return None, None
        
        _gallery_cache = pd.read_csv(str(GALLERY_CSV))
        _participants_cache = sorted(_gallery_cache['pid'].unique().tolist())
        print(f"✓ Loaded {len(_gallery_cache)} gallery entries")
    
    return _gallery_cache, _participants_cache


def get_frame_from_video(video_path, frame_index=0):
    """Extract a frame from video."""
    try:
        if not os.path.exists(video_path):
            return None
        
        cap = cv2.VideoCapture(video_path)
        
        # Get total frames
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Use first meaningful frame (skip very first frames which might be black)
        target_frame = min(max(5, frame_index), total_frames - 10)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        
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
    except Exception as e:
        print(f"Error extracting frame from {video_path}: {e}")
    
    return None


def generate_html_content():
    """Generate HTML content for gallery visualization."""
    gallery_df, participants = load_gallery_data()
    
    if gallery_df is None or len(gallery_df) == 0:
        return """
        <html>
        <head>
            <title>Emotion Balanced Gallery</title>
            <style>
                body { font-family: Arial; margin: 20px; }
            </style>
        </head>
        <body>
            <h1>Emotion Balanced Gallery Visualization</h1>
            <p>No gallery data found. Please run the emotion balanced gallery generation first.</p>
        </body>
        </html>
        """
    
    html = """
    <html>
    <head>
        <title>Emotion Balanced Gallery</title>
        <style>
            * { box-sizing: border-box; }
            body { 
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                margin: 0;
                padding: 20px;
                background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
                min-height: 100vh;
            }
            .container { max-width: 1400px; margin: 0 auto; }
            h1 { 
                color: #2c3e50;
                text-align: center;
                margin-bottom: 10px;
                font-size: 2.5em;
                text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
            }
            .subtitle {
                text-align: center;
                color: #7f8c8d;
                margin-bottom: 30px;
                font-size: 1.1em;
            }
            .controls {
                background: white;
                padding: 20px;
                border-radius: 10px;
                margin-bottom: 30px;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                display: flex;
                gap: 20px;
                flex-wrap: wrap;
                align-items: center;
            }
            .control-group {
                display: flex;
                align-items: center;
                gap: 10px;
            }
            .control-group label {
                font-weight: 600;
                color: #2c3e50;
            }
            .control-group select {
                padding: 8px 12px;
                border: 2px solid #bdc3c7;
                border-radius: 5px;
                font-size: 1em;
                cursor: pointer;
                transition: border-color 0.3s;
            }
            .control-group select:hover {
                border-color: #3498db;
            }
            .stats { 
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 20px;
                border-radius: 10px;
                margin-bottom: 30px;
                box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
            }
            .stats-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 20px;
            }
            .stat-item {
                background: rgba(255,255,255,0.1);
                padding: 15px;
                border-radius: 8px;
                border-left: 4px solid white;
            }
            .stat-label { font-size: 0.9em; opacity: 0.9; }
            .stat-value { font-size: 2em; font-weight: bold; margin-top: 5px; }
            
            .participant-section {
                margin-bottom: 40px;
            }
            .participant-title {
                font-size: 1.8em;
                font-weight: bold;
                color: white;
                background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
                padding: 15px 20px;
                border-radius: 8px;
                margin-bottom: 20px;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            }
            
            .emotion-grid {
                display: grid;
                grid-template-columns: repeat(auto-fill, minmax(250px, 1fr));
                gap: 20px;
                margin-bottom: 30px;
            }
            
            .emotion-card {
                background: white;
                border-radius: 12px;
                overflow: hidden;
                box-shadow: 0 4px 12px rgba(0,0,0,0.15);
                transition: all 0.3s ease;
                position: relative;
            }
            .emotion-card:hover {
                transform: translateY(-8px);
                box-shadow: 0 8px 24px rgba(0,0,0,0.2);
            }
            
            .emotion-badge {
                position: absolute;
                top: 10px;
                right: 10px;
                padding: 8px 12px;
                border-radius: 20px;
                font-size: 0.85em;
                font-weight: bold;
                color: white;
                z-index: 10;
                backdrop-filter: blur(4px);
            }
            
            .emotion-card img {
                width: 100%;
                height: 250px;
                object-fit: cover;
                display: block;
            }
            
            .emotion-info {
                padding: 15px;
                background: #f8f9fa;
            }
            .emotion-name {
                font-size: 1.2em;
                font-weight: bold;
                margin-bottom: 8px;
                color: #2c3e50;
            }
            .emotion-details {
                font-size: 0.85em;
                color: #7f8c8d;
                line-height: 1.6;
            }
            .emotion-details p {
                margin: 4px 0;
            }
            .detail-label {
                font-weight: 600;
                color: #34495e;
            }
            
            .empty-state {
                text-align: center;
                padding: 60px 20px;
                color: #7f8c8d;
            }
            .empty-state h2 {
                color: #2c3e50;
                margin-bottom: 10px;
            }
            
            .footer {
                text-align: center;
                margin-top: 40px;
                padding: 20px;
                color: #7f8c8d;
                font-size: 0.9em;
            }
            
            @media (max-width: 768px) {
                h1 { font-size: 1.8em; }
                .controls { flex-direction: column; align-items: flex-start; }
                .emotion-grid {
                    grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
                }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🎬 Emotion Balanced Gallery</h1>
            <div class="subtitle">Interactive visualization of emotion-categorized video gallery</div>
            
            <div class="controls">
                <div class="control-group">
                    <label for="pid-select">Participant:</label>
                    <select id="pid-select" onchange="filterByParticipant(this.value)">
                        <option value="">All Participants</option>
    """
    
    # Add participant options
    for pid in participants:
        html += f'                        <option value="{pid}">{pid}</option>\n'
    
    html += """
                    </select>
                </div>
            </div>
            
            <div class="stats">
                <div class="stats-grid">
                    <div class="stat-item">
                        <div class="stat-label">Total Videos</div>
                        <div class="stat-value" id="stat-total">""" + str(len(gallery_df)) + """</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-label">Participants</div>
                        <div class="stat-value" id="stat-participants">""" + str(len(participants)) + """</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-label">Emotions</div>
                        <div class="stat-value" id="stat-emotions">""" + str(gallery_df['emotion'].nunique()) + """</div>
                    </div>
                </div>
            </div>
            
            <div id="gallery-container"></div>
            <div class="footer">
                <p>Generated with Flask • All frames embedded in page</p>
            </div>
        </div>
        
        <script>
            const galleryData = """ + gallery_df.to_json(orient='records') + """;
            const emotionColors = {
                'Happiness': '#FFD700',
                'Sadness': '#4169E1',
                'Anger': '#DC143C',
                'Fear': '#8B008B',
                'Surprise': '#FF8C00',
                'Disgust': '#228B22',
                'Neutral': '#A9A9A9',
                'Contempt': '#FF1493',
                'Other': '#808080'
            };
            
            function getEmotionColor(emotion) {
                return emotionColors[emotion] || emotionColors['Other'];
            }
            
            function renderGallery(data = galleryData) {
                const container = document.getElementById('gallery-container');
                
                if (data.length === 0) {
                    container.innerHTML = `
                        <div class="empty-state">
                            <h2>No data found</h2>
                            <p>Please select a different filter or run the gallery generation first.</p>
                        </div>
                    `;
                    return;
                }
                
                // Group by participant
                const grouped = {};
                data.forEach(item => {
                    if (!grouped[item.pid]) grouped[item.pid] = [];
                    grouped[item.pid].push(item);
                });
                
                let html = '';
                Object.keys(grouped).sort().forEach(pid => {
                    const videos = grouped[pid];
                    html += `<div class="participant-section">
                        <div class="participant-title">👤 ${pid} (${videos.length} videos)</div>
                        <div class="emotion-grid">`;
                    
                    videos.forEach(item => {
                        const color = getEmotionColor(item.emotion);
                        html += `
                            <div class="emotion-card">
                                <div class="emotion-badge" style="background: ${color};">${item.emotion}</div>
                                <video id="vid-${data.indexOf(item)}" 
                                       style="width: 100%; height: 250px; background: #000; object-fit: cover;" 
                                       controls autoplay muted loop>
                                    <source src="" type="video/mp4">
                                    Your browser does not support the video tag.
                                </video>
                                <div class="emotion-info">
                                    <div class="emotion-name">${item.emotion}</div>
                                    <div class="emotion-details">
                                        <p><span class="detail-label">Yaw:</span> ${item.yaw_max.toFixed(2)}°</p>
                                        <p><span class="detail-label">Pitch:</span> ${item.pitch_max.toFixed(2)}°</p>
                                        <p><span class="detail-label">Roll:</span> ${item.roll_max.toFixed(2)}°</p>
                                    </div>
                                </div>
                            </div>
                        `;
                    });
                    
                    html += '</div></div>';
                });
                
                container.innerHTML = html;
                
                // Load videos via API
                data.forEach((item, idx) => {
                    const videoElement = document.getElementById(`vid-${idx}`);
                    
                    // Set video source
                    videoElement.querySelector('source').src = `/api/video?video_path=${encodeURIComponent(item.video_path)}`;
                    videoElement.load();
                });
            }
            
            function filterByParticipant(pid) {
                if (pid === '') {
                    renderGallery(galleryData);
                } else {
                    const filtered = galleryData.filter(item => item.pid === pid);
                    renderGallery(filtered);
                }
            }
            
            // Initial render
            renderGallery();
        </script>
    </body>
    </html>
    """
    
    return html


def save_standalone_html(output_path=None):
    """Generate and save standalone HTML file."""
    if output_path is None:
        gallery_csv_path = Path(GALLERY_CSV)
        output_dir = gallery_csv_path.parent
        dataset_name = gallery_csv_path.stem.rsplit('_', 2)[0]  # Extract dataset name
        output_path = output_dir / f"{dataset_name}_gallery_visualization.html"
    
    print(f"Generating standalone HTML...")
    html_content = generate_html_content()
    
    # Create directory if it doesn't exist
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"✓ Saved to {output_path}")
    return output_path


@app.route('/')
def index():
    """Main gallery page."""
    return render_template_string(generate_html_content())


@app.route('/api/stats')
def get_stats():
    """Get gallery statistics."""
    gallery_df, participants = load_gallery_data()
    
    if gallery_df is None:
        return jsonify({'error': 'No data'})
    
    stats = {
        'total_videos': len(gallery_df),
        'num_participants': len(participants),
        'num_emotions': gallery_df['emotion'].nunique(),
        'emotion_distribution': gallery_df['emotion'].value_counts().to_dict(),
        'participants': participants,
    }
    
    return jsonify(stats)


@app.route('/api/frame')
def get_frame():
    """Get frame from video."""
    video_path = request.args.get('video_path', '')
    
    if not video_path:
        return jsonify({'error': 'No video path provided'}), 400
    
    img_base64 = get_frame_from_video(video_path)
    
    if img_base64:
        return jsonify({'frame': img_base64})
    else:
        return jsonify({'error': 'Failed to extract frame'}), 400


@app.route('/api/video')
def get_video():
    """Stream video file."""
    video_path = request.args.get('video_path', '')
    
    if not video_path:
        return jsonify({'error': 'No video path provided'}), 400
    
    if not os.path.exists(video_path):
        return jsonify({'error': f'Video file not found: {video_path}'}), 404
    
    try:
        # Return video file with proper streaming
        return send_file(
            video_path,
            mimetype='video/mp4',
            as_attachment=False
        )
    except Exception as e:
        print(f"Error streaming video {video_path}: {e}")
        return jsonify({'error': 'Failed to stream video'}), 500


@app.route('/api/gallery')
def get_gallery():
    """Get full gallery data."""
    gallery_df, _ = load_gallery_data()
    
    if gallery_df is None:
        return jsonify({'error': 'No data'})
    
    # Filter by participant if specified
    pid = request.args.get('pid', '')
    if pid:
        gallery_df = gallery_df[gallery_df['pid'] == pid]
    
    return jsonify(gallery_df.to_dict(orient='records'))


if __name__ == '__main__':
    # Parse arguments
    port = 5002
    save_html = False
    
    for arg in sys.argv[1:]:
        if arg == '--save':
            save_html = True
        else:
            try:
                port = int(arg)
            except ValueError:
                pass
    
    # Save standalone HTML if requested
    if save_html:
        save_standalone_html()
        print(f"✓ Standalone HTML saved")
    
    # Load gallery data at startup
    gallery_df, participants = load_gallery_data()
    
    if gallery_df is None:
        print("⚠️  Warning: Gallery CSV not found. Server will display empty state.")
    
    # Start Flask server
    print(f"\n{'='*60}")
    print(f"Starting Flask app on port {port}...")
    print(f"Open http://localhost:{port} in your browser")
    print(f"Press Ctrl+C to stop")
    print(f"{'='*60}\n")
    
    app.run(debug=False, host='0.0.0.0', port=port)
