import pandas as pd
import numpy as np
# from tools.behavior import common_paths
from tools.deprecated.behavior.common_paths import all_frames_pose_csv_with_emotion as ALL_FRAMES_POSE_CSV_WITH_EMOTION
from tools.deprecated.behavior.common_paths import survived_videos_csv as SURVIVED_VIDEOS_CSV
from tools.deprecated.behavior.common_paths import num_pid as NUM_PID
from tools.deprecated.behavior.common_paths import gallery_csv as GALLERY_CSV

EMOTION_THRES = 0.25
YAW_THRES, PITCH_THRES, ROLL_THRES = 10, 10, 10


def filter_by_emotion_pose_and_save_to_csv():
    print("Loading data...")
    df = pd.read_csv(ALL_FRAMES_POSE_CSV_WITH_EMOTION)
    print(f"Total rows: {len(df)}")

    pid_list = sorted(list(set(df.participant_id.tolist())))
    print(f"len(pid_list): {len(pid_list)}\n")

    # Filter by pid_list[:10] first
    # df_filtered = df[df.participant_id.isin(pid_list[:10])].copy()
    df_filtered = df.copy()
    print(f"Filtered rows: {len(df_filtered)}")

    # Compute the absolute values of yaw, pitch, and roll
    df_filtered['abs_yaw'] = df_filtered['yaw'].abs()
    df_filtered['abs_pitch'] = df_filtered['pitch'].abs()
    df_filtered['abs_roll'] = df_filtered['roll'].abs()

    print("Computing aggregates by video...")
    # Use groupby to compute the aggregates by video
    grouped = df_filtered.groupby(['participant_id', 'video_path']).agg({
        'emotion': lambda x: x.value_counts().index[0],  # main emotion
        'abs_yaw': 'max',
        'abs_pitch': 'max',
        'abs_roll': 'max'
    }).reset_index()

    # Compute the emotion difference for filtering
    def get_emotion_diff(group):
        counts = group['emotion'].value_counts(normalize=True)
        major_ratio = counts.iloc[0]
        second_ratio = counts.iloc[1] if len(counts) > 1 else 0.0
        return major_ratio - second_ratio

    emotion_diffs = df_filtered.groupby('video_path').apply(get_emotion_diff)
    grouped['emotion_diff'] = grouped['video_path'].map(emotion_diffs)

    # Apply the filters
    print("Applying filters...")
    result = grouped[
        (grouped['emotion_diff'] > EMOTION_THRES) &
        (grouped['abs_yaw'] < YAW_THRES) &
        (grouped['abs_pitch'] < PITCH_THRES) &
        (grouped['abs_roll'] < ROLL_THRES)
    ].copy()

    # Rename the columns
    result = result.rename(columns={
        'participant_id': 'pid',
        'abs_yaw': 'yaw_max',
        'abs_pitch': 'pitch_max',
        'abs_roll': 'roll_max'
    })

    pid_list_collected = result['pid'].tolist()
    video_path_list_collected = result['video_path'].tolist()
    emotion_list = result['emotion'].tolist()
    yaw_max_list = result['yaw_max'].tolist()
    pitch_max_list = result['pitch_max'].tolist()
    roll_max_list = result['roll_max'].tolist()

    print(f"✅ Found {len(result)} survived videos")

    # Create DataFrame and save to CSV
    result_df = pd.DataFrame({
        'pid': pid_list_collected,
        'video_path': video_path_list_collected,
        'emotion': emotion_list,
        'yaw_max': yaw_max_list,
        'pitch_max': pitch_max_list,
        'roll_max': roll_max_list
    })

    result_df.to_csv(SURVIVED_VIDEOS_CSV, index=False)
    print(f"✅ Saved {len(result_df)} videos to {SURVIVED_VIDEOS_CSV}")
    print(f"\nDataFrame shape: {result_df.shape}")
    print(result_df.head())
    return result_df

def get_emotion_balanced_gallery_and_save(result_df, save_path):
    pid_in_order = result_df.groupby('pid')['video_path'].count().sort_values(ascending=False).keys().tolist()
    pid_selected = pid_in_order[:NUM_PID]
    gallery_df = pd.DataFrame()
    for pid in pid_selected:
        print(f"Processing {pid}...")
        selected_df = result_df[result_df['pid'] == pid]
        # select video_path from selected_df, one with the smallest yaw_max + pitch_max + roll_max, for each emotion
        selected_df = selected_df.groupby('emotion').apply(lambda x: x.sort_values(by=['yaw_max', 'pitch_max', 'roll_max']).head(1))
        gallery_df = pd.concat([gallery_df, selected_df])
    gallery_df.to_csv(save_path, index=False)
    print(f"✅ Saved {len(gallery_df)} videos to {save_path}")
    return gallery_df

if __name__ == "__main__":
    result_df = filter_by_emotion_pose_and_save_to_csv()
    get_emotion_balanced_gallery_and_save(result_df, GALLERY_CSV)