"""
Step 05: Visualize Similarity Scores

INPUT: Step 04 output directory containing:
- Reference image: "PhilHellmuth.png" (target face for similarity comparison)  
- Ranked frames: "00_0.6290.png", "01_0.4747.png", etc. (frames sorted by cosine similarity)

OUTPUT: Web visualization showing:
- Reference image prominently displayed
- Grid of ranked frames with similarity scores
- Color-coded scores (green=positive, red=negative)
"""

from flask import Flask, render_template, send_from_directory, jsonify
import os
from pathlib import Path
from tools.deprecated.behavior.common_paths import BEHAV_ANAL, lia_version, dataset_name, shapes_dir as SHAPES_DIR
from tools.deprecated.behavior.common_paths import similarity_dir as SIMILARITY_DIR

# Create Flask app with correct template folder
# Convert script-relative path to absolute path for Flask
template_folder = os.path.abspath(os.path.join(os.path.dirname(__file__), 'visualize_similarity_scores'))
app = Flask(__name__, template_folder=template_folder)

def load_similarity_data(person=None):
    """
    Load similarity results from step 04 output directory
    
    INPUT: SHAPES_DIR containing PNG files from step 04:
    - Structure: similarity_LIA_v4/PersonName/
    - Reference: "PhilHellmuth.png" (non-numeric filename)
    - Ranked frames: "00_0.6290.png", "01_0.4747.png", ... (format: rank_score.png)
    
    INTERMEDIATE: Parse filenames to extract:
    - Rank order (00, 01, 02, ...)
    - Cosine similarity scores (0.6290, 0.4747, ...)
    
    OUTPUT: Tuple of (ref_image_name, frames_list, person_dir)
    - ref_image_name: filename of reference image
    - frames_list: sorted list of {index, score, filename} dicts
    - person_dir: path to the person subdirectory
    """
    similarity_base_dir = SIMILARITY_DIR
    if not similarity_base_dir.exists():
        return None, [], None
    
    # Find person subdirectory
    person_dir = None
    
    # If person specified, use it; otherwise find first subdirectory
    if person:
        person_dir = similarity_base_dir / person
    else:
        # Find first subdirectory containing images
        subdirs = [d for d in similarity_base_dir.iterdir() if d.is_dir()]
        if subdirs:
            person_dir = subdirs[0]  # Use first subdirectory
    
    if not person_dir or not person_dir.exists():
        return None, [], None
    
    # Find reference image (non-numeric filename like "PhilHellmuth.png")
    ref_image = next((f for f in person_dir.glob("*.png") if not f.stem[0].isdigit()), None)
    
    # Load ranked frames (numeric filenames like "00_0.6290.png")
    ranked_files = sorted([f for f in person_dir.glob("*.png") if f.stem[0].isdigit()])
    frames = []
    for img_path in ranked_files:
        # Parse similarity score from filename: "00_P0505_0.6290.png" → rank=0, pid=P0505, score=0.6290
        parts = img_path.stem.split('_')
        if len(parts) == 3:
            idx, pid, score_str = parts
            frames.append({
                'index': int(idx),           # Rank position (0, 1, 2, ...)
                'pid': pid,                 # Participant ID
                'score': float(score_str),   # Cosine similarity score
                'filename': img_path.name    # Full filename for serving
            })
    
    return ref_image.name if ref_image else None, frames, person_dir

@app.route('/')
def index():
    """
    Main visualization page endpoint
    
    INPUT: HTTP GET request to root path
    INTERMEDIATE: Load similarity data from step 04 output
    OUTPUT: Rendered HTML page with reference image and ranked frames grid
    """
    ref_image, frames, person_dir = load_similarity_data()
    return render_template('index.html', 
                         ref_image=ref_image, frames=frames)

@app.route('/images/<filename>')
def serve_image(filename):
    """
    Image serving endpoint for PNG files
    
    INPUT: HTTP GET request for specific image filename
    OUTPUT: PNG image file from person subdirectory (e.g., "PhilHellmuth.png", "00_0.6290.png")
    """
    _, _, person_dir = load_similarity_data()
    if person_dir:
        # Convert Path object to absolute string path for send_from_directory
        return send_from_directory(str(person_dir.resolve()), filename)
    return "File not found", 404

@app.route('/api/data')
def api_data():
    """
    JSON API endpoint for similarity data
    
    INPUT: HTTP GET request to /api/data
    OUTPUT: JSON response with structure:
    {
        'ref_image': 'PhilHellmuth.png',
        'frames': [
            {'index': 0, 'score': 0.6290, 'filename': '00_0.6290.png'},
            {'index': 1, 'score': 0.4747, 'filename': '01_0.4747.png'},
            ...
        ]
    }
    """
    ref_image, frames, _ = load_similarity_data()
    return jsonify({'ref_image': ref_image, 'frames': frames})

if __name__ == '__main__':
    """
    Web server startup
    
    INPUT: Environment variable PORT (default: 9724)
    OUTPUT: Flask web server running on http://0.0.0.0:PORT
    - Navigate to http://localhost:9724 to view similarity visualization
    """
    PORT = os.getenv('PORT', '9724')
    app.run(host='0.0.0.0', port=PORT, debug=True)