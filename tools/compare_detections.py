from insightface.app import FaceAnalysis
import face_alignment
import cv2
import torch
import numpy as np
from decord import VideoReader
from decord import cpu
from glob import glob
import os


def get_first_frame(
    video_path: str,
    start_frame: int,
):
    vr = VideoReader(video_path, ctx=cpu(0))
    first_frame = vr[start_frame].asnumpy()
    h, w = first_frame.shape[:2]
    vr.seek(0)
    return first_frame, h, w

def detect_faces(video_path, detector_name):
    if detector_name == "buffalo_l":
        ### Input
        vid = cv2.VideoCapture(video_path)
        img = vid.read()[1]

        app = FaceAnalysis(name="buffalo_l",
                            providers=["CUDAExecutionProvider"],
                            batch_size=1)
        app.prepare(ctx_id=0, det_size=(640, 640))

        faces = app.get(img, max_num=0)
        records = []

        if faces:
            # Find the face with the best combination of size and confidence
            best_face = None
            best_score = 0

            for f in faces:
                # Calculate bounding box area (size)
                bbox_area = (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
                # Combine confidence score and size (normalize area by image size)
                img_area = img.shape[0] * img.shape[1]
                size_ratio = bbox_area / img_area
                # Score combines detection confidence and relative size
                combined_score = f.det_score * (1 + size_ratio)

                if combined_score > best_score:
                    best_score = combined_score
                    best_face = f

            # Process only the best face
            if best_face:
                f = best_face
                bbox = f.bbox

    elif detector_name == "face_alignment":

        img, height, width = get_first_frame(video_path, 0)

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        fa = face_alignment.FaceAlignment(
            face_alignment.LandmarksType.TWO_D,
            flip_input=False,
            device=device
        )

        mult = 360. / min(width, height)
        resized_img = cv2.resize(
            img, dsize=(0, 0), fx=mult, fy=mult,
            interpolation=cv2.INTER_AREA if mult < 1. else cv2.INTER_CUBIC
        )

        # 不再需要线程锁，每个进程有自己的FA实例
        bboxes = fa.face_detector.detect_from_image(resized_img)
        bboxes = [
            (int(x1 / mult), int(y1 / mult), int(x2 / mult), int(y2 / mult), score)
            for (x1, y1, x2, y2, score) in bboxes if score > 0.95
        ]
        bboxes = sorted(bboxes, key=lambda x: x[4], reverse=True)
        bbox = np.array(bboxes[0])  
    else:
        raise ValueError(f"Detector {detector_name} not supported")
    
    return bbox


if __name__ == "__main__":
    video_dir = "seamless_interaction_improvised_train_0000_0000"
    video_list = glob(os.path.join(video_dir, "*.mp4"))
    for video_path in video_list:
        bbox1 = detect_faces(video_path, "buffalo_l")
        bbox2 = detect_faces(video_path, "face_alignment")
        print("video_path: ", video_path)
        print("bbox1: ", bbox1)
        print("bbox2: ", bbox2)
        print("-"*100)