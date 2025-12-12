from flask import Flask, render_template, send_from_directory, request
import os
import base64
import argparse
import pandas as pd
from pathlib import Path

app = Flask(__name__)

# Global variables to store arguments
ARGS = None

# Templates for static HTML export
EXPORT_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Model Evaluation Results</title>
    <style>
        body {{ font-family: sans-serif; margin: 20px; }}
        .item {{ border: 1px solid #ccc; padding: 10px; margin-bottom: 20px; border-radius: 5px; }}
        .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }}
        .media-container {{ text-align: center; }}
        img, video {{ max-width: 100%; height: auto; max-height: 300px; }}
        h3 {{ margin-top: 0; }}
    </style>
</head>
<body>
    <h1>Evaluation Results</h1>
    {items}
</body>
</html>
"""

EXPORT_ITEM_TEMPLATE = """
    <div class="item">
        <h3>{avatar}</h3>
        <div class="grid">
            <div class="media-container">
                <h4>Reference Image</h4>
                <img src="{ref_img}" alt="Ref Image">
            </div>
            <div class="media-container">
                <h4>Reference Video</h4>
                <video controls src="{ref_vid}"></video>
            </div>
            <div class="media-container">
                <h4>Generated Video</h4>
                <video controls src="{generated}"></video>
            </div>
            <div class="media-container">
                <h4>Baseline</h4>
                <video controls src="{baseline}"></video>
            </div>
        </div>
    </div>
"""

def file_to_data_uri(filepath):
    """Convert file to base64 data URI."""
    ext = Path(filepath).suffix.lower()
    mime_types = {
        '.png': 'image/png',
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.gif': 'image/gif',
        '.webp': 'image/webp',
        '.mp4': 'video/mp4',
        '.webm': 'video/webm',
        '.mov': 'video/quicktime',
    }
    mime_type = mime_types.get(ext, 'application/octet-stream')
    with open(filepath, 'rb') as f:
        data = base64.b64encode(f.read()).decode('utf-8')
    return f"data:{mime_type};base64,{data}"

def build_baseline_lookup(baseline_csv_path):
    """Build a lookup dictionary from (Avatar, AudioPath, RefImagePath) to baseline OutputVideoPath."""
    if not baseline_csv_path or not os.path.exists(baseline_csv_path):
        return {}
    baseline_df = pd.read_csv(baseline_csv_path)
    lookup = {}
    for _, row in baseline_df.iterrows():
        key = (row['Avatar'], row['AudioPath'], row['RefImagePath'])
        lookup[key] = row['OutputVideoPath']
    return lookup

def export_static_html(csv_path, data_root, output_path, baseline_csv_path=None):
    """Export results to a single self-contained HTML file."""
    df = pd.read_csv(csv_path)
    baseline_lookup = build_baseline_lookup(baseline_csv_path)
    items_html = []
    encoded_cache = {}

    total = len(df)
    for idx, row in df.iterrows():
        print(f"Processing {idx+1}/{total}...", end='\r')
        
        generated_path = row['OutputVideoPath']
        if not os.path.exists(generated_path):
            print(f"\n[WARN] Generated file not found: {generated_path}")
            continue

        ref_img_src = os.path.join(data_root, row['RefImagePath'])
        ref_vid_src = os.path.join(data_root, row['RefVideoPath'])
        
        # Get baseline path
        baseline_key = (row['Avatar'], row['AudioPath'], row['RefImagePath'])
        baseline_path = baseline_lookup.get(baseline_key)

        def get_data_uri(filepath):
            if filepath is None:
                return None
            if filepath in encoded_cache:
                return encoded_cache[filepath]
            if not os.path.exists(filepath):
                print(f"\n[WARN] File not found: {filepath}")
                return None
            uri = file_to_data_uri(filepath)
            encoded_cache[filepath] = uri
            return uri

        ref_img_uri = get_data_uri(ref_img_src)
        ref_vid_uri = get_data_uri(ref_vid_src)
        generated_uri = get_data_uri(generated_path)
        baseline_uri = get_data_uri(baseline_path) if baseline_path else ""

        if ref_img_uri and ref_vid_uri and generated_uri:
            items_html.append(EXPORT_ITEM_TEMPLATE.format(
                avatar=row['Avatar'],
                ref_img=ref_img_uri,
                ref_vid=ref_vid_uri,
                generated=generated_uri,
                baseline=baseline_uri if baseline_uri else ""
            ))

    html_content = EXPORT_HTML_TEMPLATE.format(items='\n'.join(items_html))
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        f.write(html_content)
    
    file_size_mb = output_file.stat().st_size / (1024 * 1024)
    print(f"\n=== Export Complete ===")
    print(f"Output: {output_file.absolute()}")
    print(f"File size: {file_size_mb:.1f} MB")

@app.route('/')
def index():
    # Load combinations from CSV if provided, or scan results directory?
    # It's better to scan the results directory to show what's actually generated.
    # But CSV has metadata about pairings.
    
    # Let's try to load from CSV if available to group things correctly.
    # If not, we fall back to scanning.
    
    items = []
    
    print(f"[DEBUG] data_root: {ARGS.data_root}")
    print(f"[DEBUG] csv_path: {ARGS.csv_path}")
    print(f"[DEBUG] baseline_csv_path: {ARGS.baseline_csv_path}")
    
    # Build baseline lookup
    baseline_lookup = build_baseline_lookup(ARGS.baseline_csv_path)
    
    if ARGS.csv_path and os.path.exists(ARGS.csv_path):
        df = pd.read_csv(ARGS.csv_path)
        for idx, row in df.iterrows():
            # Check if result exists
            generated_path = row['OutputVideoPath']
            # If path is relative, it might be relative to where script was run.
            # We need absolute paths or paths relative to result_root.
            
            # Assuming generated_path matches file system structure
            if os.path.exists(generated_path):
                # Make paths absolute using data_root for input files
                ref_img_path = os.path.join(ARGS.data_root, row['RefImagePath']) if ARGS.data_root else row['RefImagePath']
                ref_vid_path = os.path.join(ARGS.data_root, row['RefVideoPath']) if ARGS.data_root else row['RefVideoPath']
                
                # Get baseline path
                baseline_key = (row['Avatar'], row['AudioPath'], row['RefImagePath'])
                baseline_path = baseline_lookup.get(baseline_key, '')
                
                if idx == 0:  # Print first item for debugging
                    print(f"[DEBUG] First item paths:")
                    print(f"  ref_img: {ref_img_path}")
                    print(f"  ref_vid: {ref_vid_path}")
                    print(f"  generated: {generated_path}")
                    print(f"  baseline: {baseline_path}")
                
                items.append({
                    'avatar': row['Avatar'],
                    'ref_img': ref_img_path,
                    'ref_vid': ref_vid_path,
                    'generated': generated_path,
                    'baseline': baseline_path
                })
    else:
        # Scan mode (simplified)
        # Assuming structure: result_root/Avatar/generated_video.mp4
        pass

    return render_template('index.html', items=items)

@app.route('/file/<path:filename>')
def serve_file(filename):
    # Security check: ensure file is within allowed paths?
    # For local tool, we might be lenient.
    # Handle absolute paths (filename might start without / due to URL parsing)
    if not filename.startswith('/'):
        filename = '/' + filename
    directory = os.path.dirname(filename)
    basename = os.path.basename(filename)
    return send_from_directory(directory, basename)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--result_root', type=str, default='results', help='Root directory of results')
    parser.add_argument('--csv_path', type=str, default='test_combinations.csv', help='Path to combination CSV')
    parser.add_argument('--baseline_csv_path', type=str, default=None, help='Path to baseline combination CSV')
    parser.add_argument('--data_root', type=str, default=None, help='Root directory for input data (ref images, videos)')
    parser.add_argument('--port', type=int, default=5000)
    parser.add_argument('--export', type=str, default=None, help='Export to static HTML file and exit (e.g., --export results.html)')
    args = parser.parse_args()
    ARGS = args
    
    if args.export:
        if not args.data_root:
            print("Error: --data_root is required for export")
            exit(1)
        export_static_html(args.csv_path, args.data_root, args.export, args.baseline_csv_path)
    else:
        app.run(host='0.0.0.0', port=args.port, debug=True)
