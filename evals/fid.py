import cv2
import torch
import numpy as np
from tqdm import tqdm
from scipy import linalg
from torchvision.models import inception_v3
from torchvision.models import Inception_V3_Weights
from torchvision import transforms
import warnings
warnings.filterwarnings("ignore")

# 图像预处理
def get_transform(image_size=299):
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
    ])

# 提取单个帧的特征
def extract_feature_from_frame(frame, model, transform, device):
    image = transform(frame).unsqueeze(0).to(device)
    with torch.no_grad():
        feature = model(image).cpu().numpy()
    return feature.squeeze()

# 主函数
def compute_video_fid_stream(video_path1, video_path2, max_frames=100,
                             device='cuda' if torch.cuda.is_available() else 'cpu'):
    print("Initializing model...")
    model = inception_v3(
        # pretrained=True, 
        # transform_input=False
        weights=Inception_V3_Weights.DEFAULT,
        transform_input=False
    )
    # model.fc = torch.nn.Identity()  # 去掉分类头
    model.eval().to(device)

    transform = get_transform()

    cap1 = cv2.VideoCapture(video_path1)
    cap2 = cv2.VideoCapture(video_path2)

    feat_list1, feat_list2 = [], []
    count = 0

    print("Processing videos...")
    while count < max_frames:
        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()
        if not ret1 or not ret2:
            break

        frame1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB)
        frame2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB)

        feat1 = extract_feature_from_frame(frame1, model, transform, device)
        feat2 = extract_feature_from_frame(frame2, model, transform, device)

        feat_list1.append(feat1)
        feat_list2.append(feat2)

        count += 1

    cap1.release()
    cap2.release()

    features1 = np.stack(feat_list1, axis=0)
    features2 = np.stack(feat_list2, axis=0)

    mu1, sigma1 = np.mean(features1, axis=0), np.cov(features1, rowvar=False)
    mu2, sigma2 = np.mean(features2, axis=0), np.cov(features2, rowvar=False)

    # 计算 FID
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = np.sum((mu1 - mu2)**2) + np.trace(sigma1 + sigma2 - 2 * covmean)
    return float(fid)

# 示例用法
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt-vid', type=str, default='/home/zliao/Codes/float_main/g.mp4')
    parser.add_argument('--gen-vid', type=str, default='/home/zliao/Codes/float_main/ng.mp4')
    args = parser.parse_args()
    
    # video1 = "/home/zliao/Codes/float_main/g.mp4"
    # video2 = "/home/zliao/Codes/float_main/ng.mp4"
    fid = compute_video_fid_stream(args.gt_vid, args.gen_vid)
    print(f"FID between videos: {fid:.4f}")
