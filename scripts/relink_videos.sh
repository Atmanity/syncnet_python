#!/usr/bin/env bash
# relink_videos.sh  <A_root>  <B_root>  <DEST_root>
# Creates DEST_root that mirrors A_root but with symlinks to the
# matching video files found somewhere under B_root.

set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "Usage: $0 <A_root> <B_root> <DEST_root>" >&2
    exit 1
fi

A_root=$(realpath "$1")
B_root=$(realpath "$2")
dest=$(realpath -m "$3")

# ---------- 1. Build a filename → full‑path lookup table for B ----------
declare -A idx            # bash associative array
while IFS= read -r -d '' f; do
    idx["$(basename "$f")"]=$f
done < <(find "$B_root" -type f -name '*.mp4' -print0)

# ---------- 2. Copy only the directory tree of A into DEST -------------
rsync -a -f"+ */" -f"- *" "$A_root"/ "$dest"/

# ---------- 3. Create a symlink for each file that exists in A ----------
while IFS= read -r -d '' a_file; do
    rel_path=${a_file#$A_root/}                # path inside A
    base=$(basename "$a_file")

    b_file=${idx[$base]-}
    if [[ -z $b_file ]]; then
        echo "Warning: '$base' not found in B – skipped." >&2
        continue
    fi

    link_dir="$dest/$(dirname "$rel_path")"
    mkdir -p "$link_dir"                       # should already exist, but safe

    # Symlink path *relative* to its location (works if you move the whole tree)
    ln -sf "$(realpath --relative-to="$link_dir" "$b_file")" \
           "$link_dir/$base"
done < <(find "$A_root" -type f -name '*.mp4' -print0)

echo "Done.  Mirrored tree with symlinks is in: $dest"
