from torch.utils.data import Dataset
import numpy as np
import os
from tqdm import tqdm
from loguru import logger
import pandas as pd
from float.utils import read_json, get_landmarks_relative_to_bbox
from torch.utils.data import DataLoader
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
import cv2

# A1
# THE_SKIN_DEEP_ROOT_DIR = "/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/youtube/the_skin_deep/"
# PSYCHOLOGY_IS_ROOT_DIR = "/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/youtube/psychology_is/"
# AMPLIFY_ME_HUB_ROOT_DIR = "/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/youtube/amplify_me_hub/"
# THE_WELLNESS_THEORY_ROOT_DIR = "/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/youtube/the_wellness_theory/"
# PHIL_HELLMUTH_ROOT_DIR = "/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/influencer/phil_hellmuth/processed/clean_cropped/phil_hellmuth_clean/"
# A2
THE_SKIN_DEEP_ROOT_DIR = "/mnt/wd1/data/youtube_zikai_relink/the_skin_deep"
PSYCHOLOGY_IS_ROOT_DIR = "/mnt/wd1/data/youtube_zikai_relink/psychology_is"
AMPLIFY_ME_HUB_ROOT_DIR = "/mnt/wd1/data/youtube_zikai_relink/amplify_me_hub"
THE_WELLNESS_THEORY_ROOT_DIR = "/mnt/wd1/data/youtube_zikai_relink/the_wellness_theory"
REAL_TALK_ROOT_DIR = "/mnt/wwn-0x5002538f34a0a7de/data/RealTalk/cropped_2p5xlarge_cropagain/"

# Features for quality classifier (must match training)
def dataset_to_numpy(ds, batch=512):
    dl = DataLoader(ds, batch_size=batch, shuffle=False)
    feats, labels = [], []
    for xb, yb in dl:
        B = xb.size(0)
        xb_np = xb.numpy().reshape(B, 5, 68, 2)

        flat = xb_np.reshape(B, -1)                  # 680
        extra = []
        for samp in xb_np:
            per = np.stack([_frame_stats(f) for f in samp])  # (5,5)
            mean_stats = per.mean(0)                         # (5,)
            temporal = samp.reshape(5, 136).std(0).mean()    # (1,)
            extra.append(np.concatenate([mean_stats, [temporal]]))
        extra = np.stack(extra)                              # (B,6)

        feats.append(np.hstack([flat, extra]))               # (B,686)
        labels.append(yb.numpy())
    X = np.concatenate(feats).astype(np.float32)
    y = np.concatenate(labels).astype(np.int32)
    return X, y

def _frame_stats(pts):
    cx, cy = pts.mean(0)
    off = np.hypot(cx-.5, cy-.5)
    xmin, ymin = pts.min(0); xmax, ymax = pts.max(0)
    area = (xmax-xmin)*(ymax-ymin)
    le, re = pts[36:42].mean(0), pts[42:48].mean(0); nose = pts[30]
    yaw = np.arctan2(nose[0] - .5*(le[0]+re[0]), 1e-6)
    pitch = .5*(le[1]+re[1]) - nose[1]
    iod = np.linalg.norm(le-re)/(xmax-xmin+1e-6)
    return np.array([off, area, yaw, pitch, iod], np.float32)

class Hallo3DatasetForQualityClassifier_whole(Dataset):
    def __init__(self):
        super().__init__()
        self.video_ids = [line.strip() for line in open("/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/hallo3/video_files.txt", "r").readlines()]
        self.bbox_json_dict = {}
        self.detection_json_dict = {}
        cnt_skipped = 0
        videoids_to_skip = []
        for video_id in tqdm(self.video_ids):
            bbox_json_path = f"detections_json_hallo3/{video_id}.json"
            detection_json_path = f"detections_json_hallo3_for_filtering/{video_id}.json"
            if not os.path.exists(bbox_json_path) or not os.path.exists(detection_json_path):
                # logger.warning(f"Skipping {video_id} because bbox or detection json file does not exist")
                cnt_skipped += 1
                videoids_to_skip.append(video_id)
                continue
            self.bbox_json_dict[video_id] = read_json(bbox_json_path)
            self.detection_json_dict[video_id] = read_json(detection_json_path)
        for video_id in videoids_to_skip:
            self.video_ids.remove(video_id)
        logger.info(f"len(video_ids): {len(self.video_ids)}")
        logger.info(f"len(bbox_json_dict): {len(self.bbox_json_dict)}")
        logger.info(f"len(detection_json_dict): {len(self.detection_json_dict)}")
        logger.info(f"skipped {cnt_skipped} videos")

        logger.info(f"Loaded {len(self.bbox_json_dict)} bbox json files and {len(self.detection_json_dict)} detection json files (skipped {cnt_skipped} videos)")

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, idx):
        video_id = self.video_ids[idx]
        ### Get landmarks relative to bbox
        landmarks_relative = get_landmarks_relative_to_bbox(self.bbox_json_dict[video_id][0]['bbox'], self.detection_json_dict[video_id])
        return landmarks_relative, -1

class DatasetForQualityClassifier_whole(Dataset):
    def get_video_id_from_rel_video_path(self, rel_video_path):
        return rel_video_path.split("/")[0] + "/" + rel_video_path.split("/")[-1].split(".")[0]

    def __init__(self):
        super().__init__()
        self.video_ids = []
        self.bbox_dict = {}
        self.detection_json_dict = {}
        cnt_skipped = 0
        rel_video_paths_to_skip = []
        for rel_video_path in tqdm(self.rel_video_paths):
            video_path = os.path.join(self.root_dir, rel_video_path)
            video_id = self.get_video_id_from_rel_video_path(rel_video_path)
            detection_json_path = os.path.join(self.detection_json_dir, f"{video_id}.json")
            if not os.path.exists(detection_json_path):
                logger.warning(f"Skipping {detection_json_path} because detection json file does not exist")
                cnt_skipped += 1
                rel_video_paths_to_skip.append(rel_video_path)
                continue

            detection_json = read_json(detection_json_path)
            if len(detection_json) != 5:
                cnt_skipped += 1
                rel_video_paths_to_skip.append(rel_video_path)
                continue

            # read resolution from video file
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video file: {video_path}")
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            self.video_ids.append(video_id)
            self.bbox_dict[video_id] = [
                int(width / 2 * (1 - 1/1.6)), int(height / 2 * (1 - 1/1.6)),
                int(width / 2 * (1 + 1/1.6)), int(height / 2 * (1 + 1/1.6))
            ]
            self.detection_json_dict[video_id] = detection_json
        for rel_video_path in rel_video_paths_to_skip:
            self.rel_video_paths.remove(rel_video_path)
        logger.info(f"len(rel_video_paths): {len(self.rel_video_paths)}")
        logger.info(f"len(detection_json_dict): {len(self.detection_json_dict)}")
        logger.info(f"Loaded {len(self.detection_json_dict)} detection json files (skipped {cnt_skipped} videos)")

    def __len__(self):
        return len(self.rel_video_paths)

    def __getitem__(self, idx):
        rel_video_path = self.rel_video_paths[idx]
        video_id = self.get_video_id_from_rel_video_path(rel_video_path)
        bbox = self.bbox_dict[video_id]
        landmarks_relative = get_landmarks_relative_to_bbox(bbox, self.detection_json_dict[video_id]) # bbox is the whole image
        return landmarks_relative, -1

class TheSkinDeepDatasetForQualityClassifier_whole(DatasetForQualityClassifier_whole):
    def __init__(self, mode):
        self.root_dir = THE_SKIN_DEEP_ROOT_DIR
        self.rel_video_paths = [line.strip() for line in open(f"TheSkinDeep_{mode}_video_paths.txt", "r").readlines()]
        self.detection_json_dir = "detections_json_the-skin-deep_for_filtering"
        super().__init__()

class PsychologyIsDatasetForQualityClassifier_whole(DatasetForQualityClassifier_whole):
    def __init__(self, mode):
        self.root_dir = PSYCHOLOGY_IS_ROOT_DIR
        self.rel_video_paths = [line.strip() for line in open(f"PsychologyIs_{mode}_video_paths.txt", "r").readlines()]
        self.detection_json_dir = "detections_json_psychology-is_for_filtering"
        super().__init__()

class AmplifyMeHubDatasetForQualityClassifier_whole(DatasetForQualityClassifier_whole):
    def __init__(self, mode):
        self.root_dir = AMPLIFY_ME_HUB_ROOT_DIR
        self.rel_video_paths = [line.strip() for line in open(f"AmplifyMeHub_{mode}_video_paths.txt", "r").readlines()]
        self.detection_json_dir = "detections_json_amplify-me-hub_for_filtering"
        super().__init__()

class TheWellnessTheoryDatasetForQualityClassifier_whole(DatasetForQualityClassifier_whole):
    def __init__(self, mode):
        self.root_dir = THE_WELLNESS_THEORY_ROOT_DIR
        self.rel_video_paths = [line.strip() for line in open(f"TheWellnessTheory_{mode}_video_paths.txt", "r").readlines()]
        self.detection_json_dir = "detections_json_the-wellness-theory_for_filtering"
        super().__init__()

class PhilHellmuthDatasetForQualityClassifier_whole(DatasetForQualityClassifier_whole):
    def __init__(self, mode):
        self.root_dir = PHIL_HELLMUTH_ROOT_DIR
        self.rel_video_paths = [line.strip() for line in open(f"PhilHellmuth_{mode}_video_paths.txt", "r").readlines()]
        self.detection_json_dir = "detections_json_phil-hellmuth_for_filtering"
        super().__init__()

class RealTalkDatasetForQualityClassifier_whole(DatasetForQualityClassifier_whole):
    def __init__(self, mode):
        self.root_dir = REAL_TALK_ROOT_DIR
        self.rel_video_paths = [line.strip() for line in open(f"RealTalk_{mode}_video_paths.txt", "r").readlines()]
        self.detection_json_dir = "detections_json_real-talk_for_filtering"
        super().__init__()

if __name__ == "__main__":
    # ---------------------------------------------------------------------------
    # 6. Pseudo-labelling
    # ---------------------------------------------------------------------------
    POS_TH = 0.06        # asymmetric thresholds

    ### Define all datasets to process
    datasets = {
        "Hallo3": Hallo3DatasetForQualityClassifier_whole,
        "TheSkinDeep": TheSkinDeepDatasetForQualityClassifier_whole,
        "PsychologyIs": PsychologyIsDatasetForQualityClassifier_whole,
        "AmplifyMeHub": AmplifyMeHubDatasetForQualityClassifier_whole,
        "TheWellnessTheory": TheWellnessTheoryDatasetForQualityClassifier_whole,
        "PhilHellmuth": PhilHellmuthDatasetForQualityClassifier_whole,
        "RealTalk": RealTalkDatasetForQualityClassifier_whole,
    }

    ### Load dataset to label
    for dataset_name, dataset_class in datasets.items():
        for mode in ["listening", "talking"]:
            print(f"Processing {dataset_name} - {mode}")
            dataset_tolabel = dataset_class(mode)

            incomplete_video_ids = []
            for data in dataset_tolabel:
                if data[0].shape[0] != 5:
                    incomplete_video_ids.append(data[1])
            print(f"Incomplete video ids: {incomplete_video_ids}")
            print(f"Number of incomplete video ids: {len(incomplete_video_ids)}")

            ### Load model and scaler for quality classifier
            train_ratio, val_ratio = 0.9, 0.1
            model_path = f"hallo3_labler_train_ratio_{train_ratio}_val_ratio_{val_ratio}.npy"
            stats_path = f"hallo3_labler_scaler_stats_train_ratio_{train_ratio}_val_ratio_{val_ratio}.npz"

            if os.path.exists(model_path) and os.path.exists(stats_path):
                print(f"Loading model from {model_path} and stats from {stats_path}")
                model = lgb.Booster(model_file=model_path)
                scaler = StandardScaler()
                scaler.mean_ = np.load(stats_path)['mean_']
                scaler.scale_ = np.load(stats_path)['scale_']
            else:
                raise ValueError(f"Model and stats file not found: {model_path} and {stats_path}")

            ### Predict probabilities
            X_tolabel, _ = dataset_to_numpy(dataset_tolabel)
            pb = model.predict(scaler.transform(X_tolabel), num_iteration=model.best_iteration)

            ### Save pseudo-labels
            # for POS_TH in [0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]:
            # for POS_TH in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            for POS_TH in [0.06, 0.08]:
                csv_path = f"{dataset_name}_{mode}_labler_pseudo_labels_train_ratio_{train_ratio}_val_ratio_{val_ratio}_POS_TH_{POS_TH}.csv"
                # Keep high-confidence samples
                keep = (pb >= POS_TH)
                # Convert video_ids to numpy array for boolean indexing
                video_ids = np.array(dataset_tolabel.video_ids)
                recs = [(video_id, prob) for video_id, prob in zip(video_ids[keep], pb[keep])]

                df = pd.DataFrame(recs, columns=["video_id", "prob"])
                df.to_csv(csv_path, index=False)
                print(f"Saved {len(df)} pseudo-labels → {csv_path}")
                print(f"Selection rate: {len(df) / len(dataset_tolabel):.3f} ({len(df)}/{len(dataset_tolabel)} samples)")
            print(f"Average probability (within selected): {df['prob'].mean():.3f}")
