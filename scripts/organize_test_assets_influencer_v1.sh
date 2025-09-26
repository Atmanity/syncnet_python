#!/bin/bash

# ------------------------------------------------------------
# Organize test assets for influencer_v1
# ------------------------------------------------------------

ROOT_DIR="/home/ysuh/code/float/data/behavior_control"
TEST_ASSET_ID="influencer_v1"

#
SRC_DIR_TEST_ASSETS="/home/ysuh/code/float_mingi/test_assets/influencers_v1"
SRC_DIR_INFLUENCER_REFERENCE_VIDEOS="/home/ysuh/code/float_mingi/influencer_reference_videos_v2"

cd $ROOT_DIR
mkdir -p ${TEST_ASSET_ID}
mkdir -p ${TEST_ASSET_ID}/audio
mkdir -p ${TEST_ASSET_ID}/ref_image
mkdir -p ${TEST_ASSET_ID}/ref_video

influencer_list=(
    "CatherineMccord"
    "ChloeTing"
    "ChristiLukasiak"
    "GeorgiaHassarati"
    "IsabelTimerman"
    "JamieHess"
    "JessicaWeiss"
    "PhilHellmuth"
    "EyebrowsMan"
)

# ------------------------------------------------------------
### Audio
# Create directories
cd $ROOT_DIR/${TEST_ASSET_ID}/audio
for influencer in "${influencer_list[@]}"; do
    mkdir -p ${influencer}
done

# Copy audio files
src=${SRC_DIR_TEST_ASSETS}
dst=${ROOT_DIR}/${TEST_ASSET_ID}/audio
for influencer in "${influencer_list[@]}"; do
    cp ${src}/${influencer}/audio/*.wav ${dst}/${influencer}
done

# ------------------------------------------------------------
### Ref Image
# Create directories
cd $ROOT_DIR/${TEST_ASSET_ID}/ref_image
for influencer in "${influencer_list[@]}"; do
    mkdir -p ${influencer}
done

# Copy ref image files
src=${SRC_DIR_TEST_ASSETS}
dst=${ROOT_DIR}/${TEST_ASSET_ID}/ref_image
for influencer in "${influencer_list[@]}"; do
    cp ${src}/${influencer}/ref_img/*.png ${dst}/${influencer}
done

# ------------------------------------------------------------
### Ref Video
# Create directories
cd $ROOT_DIR/${TEST_ASSET_ID}/ref_video
mkdir -p listening
mkdir -p talking

# Copy ref video files
src=${SRC_DIR_INFLUENCER_REFERENCE_VIDEOS}
dst=${ROOT_DIR}/${TEST_ASSET_ID}/ref_video
for influencer in "${influencer_list[@]}"; do
    # Listening
    mkdir -p ${dst}/listening/${influencer}
    cp ${src}/listening/${influencer}/*.mp4 ${dst}/listening/${influencer}
    # Talking
    if [ "$influencer" == "EyebrowsMan" ]; then
        continue
    fi
    mkdir -p ${dst}/talking/${influencer}
    cp ${src}/talking/${influencer}/*.mp4 ${dst}/talking/${influencer}
done