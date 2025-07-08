from torch.utils.data import Dataset
import glob, os
from torchvision import transforms
import numpy as np
from PIL import Image
import torch
import cv2

class VidDataset(Dataset) :
    def __init__(self, vid_dir, num_frame=40) :
        # Look for common video file extensions
        video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.wmv', '*.flv', '*.webm']
        self.vids = []
        for ext in video_extensions:
            self.vids.extend(sorted(glob.glob(os.path.join(vid_dir, ext))))
        
        self.num_frame = num_frame
        self.preprocess = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        print(f"num_frame: {self.num_frame}")

    def __len__(self) :
        return len(self.vids)

    def __getitem__(self, idx) :
        vid_pth = self.vids[idx]

        # Read video frames using OpenCV
        cap = cv2.VideoCapture(vid_pth)
        frames = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)

        cap.release()

        # Apply preprocessing to each frame
        assert len(frames) > self.num_frame, f'Video {vid_pth} has less than {self.num_frame} frames'
        vid = [self.preprocess(Image.fromarray(frame.astype(np.uint8))) for frame in frames[:self.num_frame]]
        vid = torch.stack(vid)
        # print(f"vid: {vid.shape}")

        return vid
