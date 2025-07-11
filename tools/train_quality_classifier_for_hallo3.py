from torch.utils.data import Dataset
import random
from loguru import logger
import json
import numpy as np
import os
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from tqdm import tqdm
import pandas as pd

def read_json(json_path):
    with open(json_path, 'r') as f:
        return json.load(f)

def get_landmarks_relative_to_bbox(bbox_json, detection_json):
    x_min, y_min, x_max, y_max = bbox_json[0]['bbox']
    landmarks_relative = []
    for det in detection_json:
        landmarks = np.array(det['landmark_68'])
        landmarks_relative_x = (landmarks[:, 0] - x_min) / (x_max - x_min) # Normalize to [0, 1]
        landmarks_relative_y = (landmarks[:, 1] - y_min) / (y_max - y_min) # Normalize to [0, 1]
        landmarks_relative.append(np.concatenate([landmarks_relative_x, landmarks_relative_y], axis=0))
    landmarks_relative = np.stack(landmarks_relative)
    return landmarks_relative

class Hallo3DatasetForQualityClassifier(Dataset):
    def __init__(self, mode, split='train', train_ratio=0.8, val_ratio=0.1, random_seed=42):
        super().__init__()
        self.mode = mode
        self.split = split
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.random_seed = random_seed

        ### Load index to videoid mapping
        idx_list_txt = "Hallo3_validation/train/idx_list.txt"
        with open(idx_list_txt, 'r') as f:
            idx_list = f.read().splitlines()
            self.idx_to_videoid = {int(line.split(",")[0]): line.split(",")[1].strip() for line in idx_list}

        self.index_dataset()
        self.bbox_json_dict = {}
        self.detection_json_dict = {}
        cnt_skipped = 0
        print(f"len(video_ids): {len(self.video_ids)}")
        videoids_to_skip = []
        for video_id in self.video_ids:
            bbox_json_path = f"detections_json_hallo3/{video_id}.json"
            detection_json_path = f"detections_json_hallo3_for_filtering/{video_id}.json"
            if not os.path.exists(bbox_json_path) or not os.path.exists(detection_json_path):
                logger.warning(f"Skipping {video_id} because bbox or detection json file does not exist")
                videoids_to_skip.append(video_id)
                cnt_skipped += 1
                continue
            self.bbox_json_dict[video_id] = read_json(bbox_json_path)
            self.detection_json_dict[video_id] = read_json(detection_json_path)
        logger.info(f"Loaded {len(self.bbox_json_dict)} bbox json files and {len(self.detection_json_dict)} detection json files (skipped {cnt_skipped} videos)")

        for video_id in videoids_to_skip:
            self.video_ids.remove(video_id)

        ### Load labels
        labels_csv = "hallo3_labels.csv"
        with open(labels_csv, 'r') as f:
            lines = f.read().splitlines()[1:-1]
            lines = [line.split(',') for line in lines]
            self.good = {self.idx_to_videoid[int(line[0].split(".mp4")[0])]: line[1]=='1' for line in lines if int(line[0].split(".mp4")[0]) in self.idx_to_videoid}
            self.bad = {self.idx_to_videoid[int(line[0].split(".mp4")[0])]: line[2]=='1' for line in lines if int(line[0].split(".mp4")[0]) in self.idx_to_videoid}

        ### Assert that good and bad are not both true
        for k, v in self.good.items():
            assert(not(v == True and self.bad[k] == True))

        print(f"len(video_ids): {len(self.video_ids)}")
        print(f"len(good): {len(self.good)}")
        print(f"len(bad): {len(self.bad)}")
        print(f"len(bbox_json_dict): {len(self.bbox_json_dict)}")
        print(f"len(detection_json_dict): {len(self.detection_json_dict)}")

        for video_id in self.video_ids:
            assert(video_id in self.good and video_id in self.bad), f"video_id: {video_id}"
            assert(video_id in self.bbox_json_dict), f"video_id: {video_id}"
            assert(video_id in self.detection_json_dict), f"video_id: {video_id}"

    def __len__(self):
        return len(self.video_ids)

    def index_dataset(self):
        all_video_ids = sorted(self.idx_to_videoid.values())
        # Create reproducible train/val split
        random.seed(self.random_seed)
        random.shuffle(all_video_ids)

        split_idx = int(len(all_video_ids) * self.train_ratio)
        val_idx = split_idx + int(len(all_video_ids) * self.val_ratio)

        if self.split == 'train':
            self.video_ids = all_video_ids[:split_idx]
        elif self.split == 'val':
            self.video_ids = all_video_ids[split_idx:val_idx]
        elif self.split == 'test':
            self.video_ids = all_video_ids[val_idx:]
        else:
            raise ValueError(f"Split must be 'train' or 'val', got {self.split}")

        logger.info(f"Created {self.split} split with {len(self.video_ids)} samples (total samples: {len(all_video_ids)})")
        logger.info(f"split: {self.split}, selected_subdirs: {self.video_ids}")

    def __getitem__(self, idx):
        video_id = self.video_ids[idx]

        ### Get landmarks relative to bbox
        landmarks_relative = get_landmarks_relative_to_bbox(self.bbox_json_dict[video_id], self.detection_json_dict[video_id])

        ### Get label
        is_good = self.good[video_id]
        is_bad = self.bad[video_id]
        assert(not(is_good == True and is_bad == True))

        if self.mode == "strict_clean":
            label = 1 if is_good else 0
        elif self.mode == "loose_clean":
            label = 1 if is_bad else 0
        else:
            raise ValueError(f"Invalid mode: {self.mode}")
        return landmarks_relative, label
    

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
        landmarks_relative = get_landmarks_relative_to_bbox(self.bbox_json_dict[video_id], self.detection_json_dict[video_id])
        return landmarks_relative, -1
    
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

if __name__ == "__main__":

    # ---------------------------------------------------------------------------
    # 1. Load datasets
    # train_ratio, val_ratio = 0.8, 0.1
    train_ratio, val_ratio = 0.9, 0.1
    test_ratio = 1.0 - train_ratio - val_ratio

    model_path = f"hallo3_labler_train_ratio_{train_ratio}_val_ratio_{val_ratio}.npy"
    stats_path = f"hallo3_labler_scaler_stats_train_ratio_{train_ratio}_val_ratio_{val_ratio}.npz"

    if os.path.exists(model_path) and os.path.exists(stats_path):
        print(f"Loading model from {model_path} and stats from {stats_path}")
        model = lgb.Booster(model_file=model_path)
        scaler = StandardScaler()
        scaler.mean_ = np.load(stats_path)['mean_']
        scaler.scale_ = np.load(stats_path)['scale_']
    else:
        train_ds = Hallo3DatasetForQualityClassifier(mode="strict_clean", split='train', train_ratio=train_ratio, val_ratio=val_ratio)
        val_ds   = Hallo3DatasetForQualityClassifier(mode="strict_clean", split='val', train_ratio=train_ratio, val_ratio=val_ratio)
        if test_ratio > 0:
            test_ds  = Hallo3DatasetForQualityClassifier(mode="strict_clean", split='test', train_ratio=train_ratio, val_ratio=val_ratio)

        X_tr, y_tr = dataset_to_numpy(train_ds)
        X_va, y_va = dataset_to_numpy(val_ds)
        if test_ratio > 0:
            X_te, y_te = dataset_to_numpy(test_ds)

        # ---------------------------------------------------------------------------
        # 3. Standardise features **after** train / val split
        scaler = StandardScaler().fit(X_tr)
        X_tr, X_va = scaler.transform(X_tr), scaler.transform(X_va)
        if test_ratio > 0:
            X_te = scaler.transform(X_te)


        # ---------------------------------------------------------------------------
        # 4. Train LightGBM with imbalance handling
        POS_WEIGHT = 9.0                       # 1 : 9 imbalance → weight rare-positives
        params = dict(
            objective        = "binary",
            metric           = ["auc", "binary_logloss"],
            learning_rate    = 0.05,
            max_depth        = 4,
            num_leaves       = 31,
            feature_fraction = 0.8,
            bagging_fraction = 0.8,
            bagging_freq     = 1,
            scale_pos_weight = POS_WEIGHT,
            lambda_l2        = 1.0,
            verbose          = -1,
            seed             = 42,
        )

        lgb_train = lgb.Dataset(X_tr, label=y_tr)
        lgb_val   = lgb.Dataset(X_va, label=y_va, reference=lgb_train)

        model = lgb.train(
            params,
            lgb_train,
            num_boost_round = 1000,
            valid_sets      = [lgb_train, lgb_val],
            valid_names     = ["train", "val"],
            callbacks=[
                lgb.early_stopping(stopping_rounds=30),   # ⬅️  replacement
                lgb.log_evaluation(period=50),            # optional progress prints
            ],
        )

        # ---------------------------------------------------------------------------
        # 5. Fit scaler + model together for inference convenience
        # ---------------------------------------------------------------------------
        model.save_model(model_path)
        np.savez(stats_path, mean_=scaler.mean_, scale_=scaler.scale_)

        print(f"[LightGBM] best val-AUC = {model.best_score['val']['auc']:.4f}")

        if test_ratio > 0:
            pred_proba = model.predict(X_te, num_iteration=model.best_iteration)
            pred_label = (pred_proba >= 0.5).astype(int)

            auc  = roc_auc_score(y_te, pred_proba)
            f1   = f1_score(y_te, pred_label)
            acc  = accuracy_score(y_te, pred_label)

            print(f"\n==== Test  Results ====")
            print(f"AUC       : {auc:.4f}")
            print(f"F1-score  : {f1:.4f}")
            print(f"Accuracy  : {acc:.4f}")

    # ---------------------------------------------------------------------------
    # 6. Pseudo-labelling
    # ---------------------------------------------------------------------------
    POS_TH = 0.7        # asymmetric thresholds

    dataset_tolabel = Hallo3DatasetForQualityClassifier_whole()

    # Use existing dataset_to_numpy function (ignoring dummy labels)
    X_tolabel, _ = dataset_to_numpy(dataset_tolabel)
    pb = model.predict(scaler.transform(X_tolabel), num_iteration=model.best_iteration)
    
    for POS_TH in [0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]:
        # Keep high-confidence samples
        keep = (pb >= POS_TH)    
        # Convert video_ids to numpy array for boolean indexing
        video_ids = np.array(dataset_tolabel.video_ids)
        recs = [(video_id, prob) for video_id, prob in zip(video_ids[keep], pb[keep])]

        df = pd.DataFrame(recs, columns=["video_id", "prob"])
        df.to_csv(f"hallo3_labler_pseudo_labels_train_ratio_{train_ratio}_val_ratio_{val_ratio}_POS_TH_{POS_TH}.csv", index=False)
        print(f"Saved {len(df)} pseudo-labels → hallo3_labler_pseudo_labels_train_ratio_{train_ratio}_val_ratio_{val_ratio}_POS_TH_{POS_TH}.csv")
        print(f"Selection rate: {len(df) / len(dataset_tolabel):.3f} ({len(df)}/{len(dataset_tolabel)} samples)")
        print(f"Average probability (within selected): {df['prob'].mean():.3f}")