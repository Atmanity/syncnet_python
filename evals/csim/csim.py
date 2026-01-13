import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from arcface_torch.backbones import get_model
import argparse
import torch
import numpy as np
from torchvision import transforms
import cv2
from typing import List, Union

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    vec1 = vec1.flatten()
    vec2 = vec2.flatten()
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)


def extract_frame_features(frame, model, device):
    with torch.no_grad():
        # img = transform(frame).unsqueeze(0).float()
        img = torch.from_numpy(frame).unsqueeze(0).float().to(device)
        img.div_(255).sub_(0.5).div_(0.5)

        # print(img.shape)
        features = model(img)
        return features.squeeze().cpu().numpy()  # shape: [512]


def get_args():
    parser = argparse.ArgumentParser(description='PyTorch ArcFace Training')
    parser.add_argument('--network',
                        type=str,
                        default='r100',
                        help='backbone network')
    parser.add_argument('--weight',
                        type=str,
                        default='./arcface_torch/backbone.pth')
    parser.add_argument('--gen_vid',
                        type=str,
                        default='../../ng.mp4')
    parser.add_argument('--gt_vid',
                        type=str,
                        default='../../g.mp4')
    parser.add_argument('--max_frames',
                        default=None)
    parser.add_argument('--device',
                        type=str,
                        default='cuda')
    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()

    net = get_model(args.network, fp16=False)
    net.load_state_dict(torch.load(args.weight))
    net.eval()
    net.to(args.device)



    '''Start processing'''
    gen_video = cv2.VideoCapture(args.gen_vid)
    gt_video = cv2.VideoCapture(args.gt_vid)
    total_frames = int(min(gen_video.get(cv2.CAP_PROP_FRAME_COUNT), gt_video.get(cv2.CAP_PROP_FRAME_COUNT)))
    # assert gen_video.get(cv2.CAP_PROP_FRAME_COUNT) == gt_video.get(cv2.CAP_PROP_FRAME_COUNT), "The number of frames in the two videos must be the same"
    # total_frames = int(gen_video.get(cv2.CAP_PROP_FRAME_COUNT))

    similarities: List[float] = []
    frame_count = 0

    while (args.max_frames and frame_count < args.max_frames) \
        or (frame_count < total_frames):
        ret1, frame1 = gen_video.read()
        ret2, frame2 = gt_video.read()
        if not ret1 or not ret2:
            break

        frame1 = cv2.resize(frame1, (112, 112))
        frame2 = cv2.resize(frame2, (112, 112))
        frame1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB)
        frame2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB)
        frame1 = np.transpose(frame1, (2, 0, 1))
        frame2 = np.transpose(frame2, (2, 0, 1))

        feat1 = extract_frame_features(frame1, net, args.device)
        feat2 = extract_frame_features(frame2, net, args.device)

        sim = cosine_similarity(feat1, feat2)
        similarities.append(sim)
        frame_count += 1

    gen_video.release()
    gt_video.release()

    if not similarities:
        print("No frames to compare.")

    similarities = np.array(similarities)
    print(f"Compared {len(similarities)} frames.")
    print(f"Mean cosine similarity: {similarities.mean():.4f}")
    print(f"Standard deviation: {similarities.std():.4f}")