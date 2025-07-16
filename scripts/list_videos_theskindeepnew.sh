#!/bin/bash

### List all videos
cd /mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/youtube/the_skin_deep
find theSkinDeep_batch_0* \
     -type f \
     -path '*/segment/*/*.mp4' \
     -printf '%p\n' |          # ← %p keeps the batch folder
LC_ALL=C sort > /home/ysuh/code/float/TheSkinDeepNew_video_paths.txt

### List listening videos only
cd /mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/youtube/the_skin_deep
find theSkinDeep_batch_0* \
     -type f \
     -path '*/segment/listening/*.mp4' \
     -printf '%p\n' |          # ← %p keeps the batch folder
LC_ALL=C sort > /home/ysuh/code/float/TheSkinDeepNew_video_paths_listening.txt
