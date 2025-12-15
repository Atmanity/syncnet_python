"""
    Inference Stage 2
"""
from typing import List
import os, torch, random, cv2, torchvision, subprocess, librosa, datetime, tempfile, face_alignment
import numpy as np
import time
import albumentations as A
import albumentations.pytorch.transforms as A_pytorch
import soundfile as sf

from tqdm import tqdm
from pathlib import Path
from transformers import Wav2Vec2FeatureExtractor

from float.models.FLOAT import FLOAT
from float.options.base_options import BaseOptions

### Debug
from float.data import RAVDESSDataset
from torch.utils.data import DataLoader
from torchvision import transforms

from tools.detect_failure_case import DetectFailureCase

# Add this import at the top of generate.py
try:
    from insightface.app import FaceAnalysis
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False
    print("Warning: InsightFace not available. Install with: pip install insightface")

class DataProcessor:
    def __init__(self, opt):
        self.opt = opt
        self.fps = opt.fps
        self.sampling_rate = opt.sampling_rate
        self.input_size = opt.input_size

        self.fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, flip_input=False)

        # Initialize InsightFace app as None - will be initialized on first use
        self.insightface_app = None

        # wav2vec2 audio preprocessor
        self.wav2vec_preprocessor = Wav2Vec2FeatureExtractor.from_pretrained(opt.wav2vec_model_path, local_files_only=True)

        # image transform
        self.transform = A.Compose([
                A.Resize(height=opt.input_size, width=opt.input_size, interpolation=cv2.INTER_AREA),
                A.Normalize(mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5)),
                A_pytorch.ToTensorV2(),
            ])

        # 3D feats
        self.use_3d_feats = opt.use_3d_feats
        self.norm_3d_feats = opt.norm_3d_feats
        self.threeD_feat_types = opt.threeD_feat_types
        if opt.use_3d_feats != 'none' and opt.norm_3d_feats:
            self.threeD_stats_dict = torch.load(opt.threeD_feat_stats_path)

    @torch.no_grad()
    def process_img(self, img:np.ndarray) -> np.ndarray:
        mult = 360. / img.shape[0]

        resized_img = cv2.resize(img, dsize=(0, 0), fx = mult, fy = mult, interpolation=cv2.INTER_AREA if mult < 1. else cv2.INTER_CUBIC)
        bboxes = self.fa.face_detector.detect_from_image(resized_img)
        bboxes = [(int(x1 / mult), int(y1 / mult), int(x2 / mult), int(y2 / mult), score) for (x1, y1, x2, y2, score) in bboxes if score > 0.95]
        bboxes = bboxes[0] # Just use first bbox

        bsy = int((bboxes[3] - bboxes[1]) / 2)
        bsx = int((bboxes[2] - bboxes[0]) / 2)
        my  = int((bboxes[1] + bboxes[3]) / 2)
        mx  = int((bboxes[0] + bboxes[2]) / 2)

        bs = int(max(bsy, bsx) * 1.6)
        # bs = int(max(bsy, bsx) * 1.2)  # larger face
        # bs = int(max(bsy, bsx) * 1.8)  # smaller face
        img = cv2.copyMakeBorder(img, bs, bs, bs, bs, cv2.BORDER_CONSTANT, value=0)
        my, mx  = my + bs, mx + bs      # BBox center y, bbox center x

        crop_img = img[my - bs:my + bs,mx - bs:mx + bs]
        crop_img = cv2.resize(crop_img, dsize = (self.input_size, self.input_size), interpolation = cv2.INTER_AREA if mult < 1. else cv2.INTER_CUBIC)
        return crop_img

    # TODO: This is a long method, will put it into an utility or tool folder.
    @torch.no_grad()
    def process_img_insightface(self, img: np.ndarray, use_padding: bool = True) -> np.ndarray:
        """
        Process image using InsightFace detection and video pipeline cropping logic.
        This replaces the original process_img() method to use the same detection
        and cropping approach as detect_faces_video.py and crop_video.py.

        Args:
            img: Input image as numpy array (H, W, C)
            use_padding: If True, adds padding to ensure full crop size even near boundaries.
                        If False, crops without padding and may result in smaller crops near edges.

        Returns:
            Cropped and resized face image as numpy array (input_size, input_size, C)
        """
        # Import InsightFace here to avoid dependency issues if not available
        try:
            from insightface.app import FaceAnalysis
        except ImportError:
            print("Warning: InsightFace not available, falling back to face_alignment")
            return self.process_img(img)

        # Initialize InsightFace app if not already done
        if not hasattr(self, 'insightface_app') or self.insightface_app is None:
            try:
                self.insightface_app = FaceAnalysis(
                    name="buffalo_l",
                    providers=["CUDAExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"],
                    batch_size=1
                )
                self.insightface_app.prepare(ctx_id=0, det_size=(640, 640))
            except Exception as e:
                print(f"Warning: Failed to initialize InsightFace: {e}, falling back to face_alignment")
                return self.process_img(img)

        # Detect faces using InsightFace (same as detect_faces_video.py)
        try:
            faces = self.insightface_app.get(img, max_num=0)
        except Exception as e:
            print(f"Warning: InsightFace detection failed: {e}, falling back to face_alignment")
            return self.process_img(img)

        if not faces:
            # Fallback to original face_alignment if no faces detected
            print("Warning: No faces detected with InsightFace, falling back to face_alignment")
            return self.process_img(img)

        # Find the best face using the same logic as detect_faces_video.py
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

        if best_face is None:
            print("Warning: No suitable face found, falling back to face_alignment")
            return self.process_img(img)

        # Get bounding box from InsightFace (format: [x1, y1, x2, y2])
        bbox = best_face.bbox.tolist()

        # Use the same enlargement logic as crop_video.py
        enlargement_factor = 1.6
        # enlargement_factor = 1.2
        # enlargement_factor = 1.8
        img_height, img_width = img.shape[:2]

        # Calculate current width and height
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1

        # Calculate center point
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        # Calculate enlarged dimensions
        new_width = width * enlargement_factor
        new_height = height * enlargement_factor

        # Make it square by using the maximum dimension
        square_size = max(new_width, new_height)

        if use_padding:
            # Calculate the required padding (similar to original process_img)
            # This is the radius from center to edge of the square
            bs = int(square_size / 2)

            # Pad the image with zeros (same as original process_img)
            img = cv2.copyMakeBorder(img, bs, bs, bs, bs, cv2.BORDER_CONSTANT, value=0)

            # Adjust center coordinates by adding the padding offset
            center_x += bs
            center_y += bs

            # Calculate square bbox coordinates centered on the adjusted center
            new_x1 = int(center_x - square_size / 2)
            new_y1 = int(center_y - square_size / 2)
            new_x2 = int(center_x + square_size / 2)
            new_y2 = int(center_y + square_size / 2)

        else:
            # No padding approach - clamp to image bounds
            new_x1 = center_x - square_size / 2
            new_y1 = center_y - square_size / 2
            new_x2 = center_x + square_size / 2
            new_y2 = center_y + square_size / 2

            # Clamp to image bounds
            new_x1 = max(0, int(new_x1))
            new_y1 = max(0, int(new_y1))
            new_x2 = min(img_width, int(new_x2))
            new_y2 = min(img_height, int(new_y2))

            # After clamping, the bbox might not be perfectly square anymore
            # So we need to adjust to maintain square aspect ratio within bounds
            actual_width = new_x2 - new_x1
            actual_height = new_y2 - new_y1

            if actual_width != actual_height:
                # Make it square by using the smaller dimension (due to boundary constraints)
                min_size = min(actual_width, actual_height)

                # Recalculate centered square bbox with the constrained size
                new_x1 = max(0, int(center_x - min_size / 2))
                new_y1 = max(0, int(center_y - min_size / 2))
                new_x2 = min(img_width, new_x1 + min_size)
                new_y2 = min(img_height, new_y1 + min_size)

                # Final adjustment to ensure it fits within bounds
                if new_x2 > img_width:
                    new_x1 = img_width - min_size
                    new_x2 = img_width
                if new_y2 > img_height:
                    new_y1 = img_height - min_size
                    new_y2 = img_height

        # Crop the image using the enlarged bounding box
        crop_img = img[new_y1:new_y2, new_x1:new_x2]

        # Resize to target input size
        crop_img = cv2.resize(crop_img, dsize=(self.input_size, self.input_size),
                            interpolation=cv2.INTER_AREA if crop_img.shape[0] > self.input_size else cv2.INTER_CUBIC)

        return crop_img

    def default_img_loader(self, path) -> np.ndarray:
        img = cv2.imread(path)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def default_aud_loader(self, path: str) -> torch.Tensor:
        speech_array, sampling_rate = librosa.load(path, sr = self.sampling_rate)
        print('### speech_array (before)', speech_array)
        # speech_array = np.zeros_like(speech_array)  # idle
        print('### speech_array (after)', speech_array)
        return self.wav2vec_preprocessor(speech_array, sampling_rate = sampling_rate, return_tensors = 'pt').input_values[0]

    def default_aud_loader_mix_audio_silence(self, path: str, chunk_second: int = 8) -> torch.Tensor:
        """
        Mix audio with the original audio and silence every n-second chunk to check the model's ability to handle silence.
        - If the chunk index is even, replace the chunk with silence.
        - If the chunk index is odd, keep the original chunk.
        """
        speech_array, sampling_rate = librosa.load(path, sr=self.sampling_rate)

        # Number of samples in n seconds
        chunk_size = int(chunk_second * sampling_rate)

        # Create a copy to modify
        modified_array = speech_array.copy()

        # Iterate over chunks
        for i in range(0, len(modified_array), chunk_size):
            chunk_idx = i // chunk_size
            if chunk_idx % 2 == 0:
                # Even index → silence
                modified_array[i : i + chunk_size] = 0.0
            # Odd index → keep original (do nothing)

        return self.wav2vec_preprocessor(
            modified_array,
            sampling_rate=sampling_rate,
            return_tensors="pt"
        ).input_values[0]

    def process_3d_feats(self, ref_video_3d_path:str) -> torch.Tensor:
        ref_video_3d_feat_dict = torch.load(ref_video_3d_path)
        threeD_feat_list = []
        if 'pose' in self.threeD_feat_types:
            pose_feats = ref_video_3d_feat_dict['pose_params'].unsqueeze(0)
            if self.norm_3d_feats:
                pose_mean = self.threeD_stats_dict['pose_mean'].unsqueeze(0).unsqueeze(0)
                pose_std = self.threeD_stats_dict['pose_std'].unsqueeze(0).unsqueeze(0)
                pose_feats = (pose_feats - pose_mean) / pose_std
            threeD_feat_list.append(pose_feats)
        if 'expression' in self.threeD_feat_types:
            expression_feats = ref_video_3d_feat_dict['expression_params'].unsqueeze(0)
            if self.norm_3d_feats:
                expression_mean = self.threeD_stats_dict['expression_mean'].unsqueeze(0).unsqueeze(0)
                expression_std = self.threeD_stats_dict['expression_std'].unsqueeze(0).unsqueeze(0)
                expression_feats = (expression_feats - expression_mean) / expression_std
            threeD_feat_list.append(expression_feats)
        if 'jaw' in self.threeD_feat_types:
            jaw_feats = ref_video_3d_feat_dict['jaw_params'].unsqueeze(0)
            if self.norm_3d_feats:
                jaw_mean = self.threeD_stats_dict['jaw_mean'].unsqueeze(0).unsqueeze(0)
                jaw_std = self.threeD_stats_dict['jaw_std'].unsqueeze(0).unsqueeze(0)
                jaw_feats = (jaw_feats - jaw_mean) / jaw_std
            threeD_feat_list.append(jaw_feats)
        if 'eyelid' in self.threeD_feat_types:
            eyelid_feats = ref_video_3d_feat_dict['eyelid_params'].unsqueeze(0)
            if self.norm_3d_feats:
                eyelid_mean = self.threeD_stats_dict['eyelid_mean'].unsqueeze(0).unsqueeze(0)
                eyelid_std = self.threeD_stats_dict['eyelid_std'].unsqueeze(0).unsqueeze(0)
                eyelid_feats = (eyelid_feats - eyelid_mean) / eyelid_std
            threeD_feat_list.append(eyelid_feats)
        if 'shape' in self.threeD_feat_types:
            shape_feats = ref_video_3d_feat_dict['shape_params'].unsqueeze(0)
            if self.norm_3d_feats:
                shape_mean = self.threeD_stats_dict['shape_mean'].unsqueeze(0).unsqueeze(0)
                shape_std = self.threeD_stats_dict['shape_std'].unsqueeze(0).unsqueeze(0)
                shape_feats = (shape_feats - shape_mean) / shape_std
            threeD_feat_list.append(shape_feats)
        threeD_feats = torch.cat(threeD_feat_list, dim=-1)

        return threeD_feats

    def preprocess(
        self,
        ref_path:str,
        audio_path:str,
        ref_r_s_path:str = None,
        ref_video_3d_path:str = None,
        prev_r_s_path:str = None,
        prev_video_path:str = None,
        no_crop:bool = False,
    ) -> dict:
        s = self.default_img_loader(ref_path)
        if not no_crop:
            s = self.process_img(s)
            # s = self.process_img_insightface(s, use_padding=False)  # same as training data
        s = self.transform(image=s)['image'].unsqueeze(0)
        a = self.default_aud_loader(audio_path).unsqueeze(0)
        if ref_r_s_path is not None and ref_video_3d_path is not None:
            ref_r_s_lia = torch.load(ref_r_s_path)
            if len(ref_r_s_lia.shape) == 2:
                ref_r_s_lia = ref_r_s_lia.unsqueeze(0)
            ref_r_s_lia = ref_r_s_lia[:, :self.opt.num_ref_frames]  # (1, 189, 512) -> (1, 125, 512)

            ref_r_s_3d = self.process_3d_feats(ref_video_3d_path)
            if ref_r_s_3d.ndim == 2:
                ref_r_s_3d = ref_r_s_3d.unsqueeze(0)
            ref_r_s_3d = ref_r_s_3d[:, :self.opt.num_ref_frames]  # (1, 189, 56) -> (1, 125, 56)

            if self.use_3d_feats == 'none':
                ref_r_s = ref_r_s_lia
            elif self.use_3d_feats == 'replace':
                ref_r_s = ref_r_s_3d
            elif self.use_3d_feats == 'concat':
                ref_r_s = torch.cat([ref_r_s_lia, ref_r_s_3d], dim=-1)
            else:
                raise ValueError(f"Invalid use_3d_feats: {self.use_3d_feats}")
        else:
            ref_r_s = None

        if prev_r_s_path is not None:
            assert prev_video_path is not None, "prev_video_path is required when prev_r_s_path is provided"
            print(f"prev_r_s_path: {prev_r_s_path}")
            prev_r_s = torch.load(prev_r_s_path)
            if len(prev_r_s.shape) == 2:
                prev_r_s = prev_r_s.unsqueeze(0)
            # prev_r_s: (1, T, 512)
            prev_a = self.default_aud_loader(prev_video_path).unsqueeze(0)
            num_frame = min(prev_r_s.shape[1], 60000)
            start_frame = max(0, prev_r_s.shape[1] - num_frame)
            prev_r_s = prev_r_s[:, start_frame:]
            prev_a = prev_a[:, int(start_frame * self.sampling_rate / self.fps):] # (1, T, 512)
            # Pad or trim prev_a to match the length of prev_s
            T = int(num_frame * self.sampling_rate / self.fps)
            if prev_a.shape[1] < T:
                prev_a = torch.cat([prev_a, torch.zeros(1, T - prev_a.shape[1])], dim=1)
            elif prev_a.shape[1] > T:
                prev_a = prev_a[:, :T]

            # Save padded/trimmed prev_a to temporary file
            prev_a_temp_path = None
            if prev_a is not None:
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_audio:
                    prev_a_temp_path = temp_audio.name
                # Convert tensor to numpy and save as wav file
                prev_a_numpy = prev_a.squeeze(0).cpu().numpy()
                sf.write(prev_a_temp_path, prev_a_numpy, self.sampling_rate)
        else:
            prev_r_s = None
            prev_a = None
            prev_a_temp_path = None

        print(f"s.shape: {s.shape}, a.shape: {a.shape}")
        print(f"s.min(): {s.min()}, s.max(): {s.max()}")
        print(f"a.min(): {a.min()}, a.max(): {a.max()}")
        print(f"s.mean(): {s.mean()}, s.std(): {s.std()}")
        print(f"a.mean(): {a.mean()}, a.std(): {a.std()}")
        if prev_r_s is not None:
            print(f"prev_r_s.shape: {prev_r_s.shape}")
            print(f"prev_r_s.min(): {prev_r_s.min()}, prev_r_s.max(): {prev_r_s.max()}")
            print(f"prev_r_s.mean(): {prev_r_s.mean()}, prev_r_s.std(): {prev_r_s.std()}")
            print(f"prev_a.shape: {prev_a.shape}")
            print(f"prev_a.min(): {prev_a.min()}, prev_a.max(): {prev_a.max()}")
            print(f"prev_a.mean(): {prev_a.mean()}, prev_a.std(): {prev_a.std()}")
        return {'s': s, 'a': a, 'p': None, 'e': None, 'prev_r_s': prev_r_s, 'prev_a': prev_a, 'ref_r_s': ref_r_s}, prev_a_temp_path


class InferenceAgent:
    def __init__(self, opt):
        torch.cuda.empty_cache()
        self.opt = opt
        self.rank = opt.rank

        # Load Model
        self.load_model()
        self.load_weight(opt.ckpt_path, rank=self.rank)
        self.G.to(self.rank)
        self.G.eval()

        # Load Data Processor
        self.data_processor = DataProcessor(opt)

    def load_model(self) -> None:
        self.G = FLOAT(self.opt)

    def load_weight(self, checkpoint_path: str, rank: int) -> None:
        # checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

        # Handle different checkpoint formats
        if 'model_state_dict' in checkpoint:
            state_dict_orig = torch.load("checkpoints/float.pth")
            state_dict = checkpoint['model_state_dict']
            # print(f"state_dict - state_dict_orig: {set(state_dict.keys()) - set(state_dict_orig.keys())}")
            # print(f"state_dict_orig - state_dict: {set(state_dict_orig.keys()) - set(state_dict.keys())}")
            state_dict.update({k: v for k, v in state_dict_orig.items() if k.startswith("motion_autoencoder.")})
        else:
            state_dict = checkpoint

        with torch.no_grad():
            for model_name, model_param in self.G.named_parameters():
                if model_name in state_dict:
                    model_param.copy_(state_dict[model_name].to(rank))
                elif "wav2vec2" in model_name: pass
                else:
                    print(f"! Warning; {model_name} not found in state_dict.")

        del checkpoint, state_dict

    def save_video(
        self,
        vid_target_recon: torch.Tensor,
        video_path: str,
        audio_path: str,
        prev_video_path: str = None,
        prev_a_temp_path: str = None,
    ) -> str:
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as temp_video:
            temp_filename = temp_video.name
            vid = vid_target_recon.permute(0, 2, 3, 1)
            vid = vid.detach().clamp(-1, 1).cpu()
            vid = ((vid + 1) / 2 * 255).type('torch.ByteTensor')
            torchvision.io.write_video(temp_filename, vid, fps=self.opt.fps)
            if audio_path is not None:
                if prev_video_path is not None:
                    # Create temporary files for audio processing
                    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_audio1:
                        temp_audio1_filename = temp_audio1.name
                    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_audio2:
                        temp_audio2_filename = temp_audio2.name

                    with open(os.devnull, 'wb') as f:

                        # Concatenate the two audio files
                        command = "ffmpeg -i {} -i {} -filter_complex '[0:0][1:0]concat=n=2:v=0:a=1[out]' -map '[out]' {} -y".format(
                            prev_a_temp_path, audio_path, temp_audio2_filename)
                        subprocess.call(command, shell=True, stdout=f, stderr=f)

                        # Combine the concatenated audio with the video
                        command = "ffmpeg -i {} -i {} -c:v copy -c:a aac -shortest {} -y".format(
                            temp_filename, temp_audio2_filename, video_path)
                        subprocess.call(command, shell=True, stdout=f, stderr=f)

                else:
                    with open(os.devnull, 'wb') as f:
                        command =  "ffmpeg -i {} -i {} -c:v copy -c:a aac {} -y".format(temp_filename, audio_path, video_path)
                        subprocess.call(command, shell=True, stdout=f, stderr=f)
                if os.path.exists(video_path):
                    os.remove(temp_filename)
            else:
                os.rename(temp_filename, video_path)
            return video_path

    @torch.no_grad()
    def run_inference(
        self,
        res_video_path: str,
        ref_path: str,
        audio_path: str,
        ref_r_s_path: str = None,
        ref_video_3d_path: str = None,
        prev_r_s_path: str = None,
        prev_video_path: str = None,
        a_cfg_scale: float    = 2.0,
        r_cfg_scale: float    = 1.0,
        e_cfg_scale: float    = 1.0,
        emo: str             = 'S2E',
        nfe: int            = 10,
        no_crop: bool         = False,
        seed: int            = 25,
        verbose: bool         = False,
        save_latent: bool     = False,
        detect_failure_case: bool = False
    ) -> str:

        data, prev_a_temp_path = self.data_processor.preprocess(
            ref_path, audio_path,
            ref_r_s_path = ref_r_s_path,
            ref_video_3d_path = ref_video_3d_path,
            prev_r_s_path = prev_r_s_path,
            prev_video_path = prev_video_path,
            no_crop = no_crop
        )
        if verbose: print(f"> [Done] Preprocess.")

        # inference
        torch.cuda.synchronize()
        start_time = time.time()
        output = self.G.inference(
            data         = data,
            a_cfg_scale = a_cfg_scale,
            r_cfg_scale = r_cfg_scale,
            e_cfg_scale = e_cfg_scale,
            emo         = emo,
            nfe            = nfe,
            seed        = seed
        )
        d_hat = output['d_hat']
        if save_latent:
            r_d = output['r_d']
        torch.cuda.synchronize()
        print(f"inference took: {time.time() - start_time} sec", flush=True)

        res_video_path = self.save_video(d_hat, res_video_path, audio_path, prev_video_path, prev_a_temp_path)
        if save_latent:
            latent_path = res_video_path.replace(".mp4", "_latent.pt")
            torch.save(r_d.cpu(), latent_path)
        if verbose:
            print(f"> [Done] result saved at {res_video_path}")
            if save_latent:
                print(f"> [Done] latent saved at {latent_path}")

        # detect failure case
        if detect_failure_case:
            failure_case_detector = DetectFailureCase(self.opt, self.G.motion_autoencoder, data, res_video_path)
            failure_case_detector.detect_failure(output['r_d'])

        return res_video_path


class InferenceOptions(BaseOptions):
    def __init__(self):
        super().__init__()

    def initialize(self, parser):
        super().initialize(parser)
        parser.add_argument("--ref_path",
                default=None, type=str,help='ref')
        parser.add_argument('--aud_path',
                default=None, type=str, help='audio')
        parser.add_argument('--ref_r_s_path',
                default=None, type=str, help='ref r_s')
        parser.add_argument('--ref_video_3d_path',
                default=None, type=str, help='ref video 3d feats')
        parser.add_argument('--prev_r_s_path',
                default=None, type=str, help='prev r_s')
        parser.add_argument('--prev_video_path',
                default=None, type=str, help='prev video')
        parser.add_argument('--emo',
                default=None, type=str, help='emotion', choices=['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise'])
        parser.add_argument('--no_crop',
                action = 'store_true', help = 'not using crop')
        parser.add_argument('--res_video_path',
                default=None, type=str, help='res video path')
        parser.add_argument('--ckpt_path',
                default="/home/nvadmin/workspace/taek/float-pytorch/checkpoints/float.pth", type=str, help='checkpoint path')
        parser.add_argument('--res_dir',
                default="./results", type=str, help='result dir')
        parser.add_argument('--save_latent',
                action = 'store_true', help = 'save latent')
        parser.add_argument('--detect_failure_case',
                action = 'store_true', help = 'detect failure case')
        return parser


if __name__ == '__main__':
    opt = InferenceOptions().parse()
    opt.rank, opt.ngpus  = 0,1
    opt.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    agent = InferenceAgent(opt)
    os.makedirs(opt.res_dir, exist_ok = True)

    # -------------- input -------------
    ref_path         = opt.ref_path
    aud_path         = opt.aud_path
    # ----------------------------------

    if opt.res_video_path is None:
        video_name = os.path.splitext(os.path.basename(ref_path))[0]
        audio_name = os.path.splitext(os.path.basename(aud_path))[0]
        call_time = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        res_video_path = os.path.join(opt.res_dir, "%s-%s-%s-nfe%s-seed%s-acfg%s-ecfg%s-%s.mp4" \
                                    % (call_time, video_name, audio_name, opt.nfe, opt.seed, opt.a_cfg_scale, opt.e_cfg_scale, opt.emo))
    else:
        res_video_path = opt.res_video_path

    agent.run_inference(
        res_video_path,
        ref_path,
        aud_path,
        ref_r_s_path = opt.ref_r_s_path,
        ref_video_3d_path = opt.ref_video_3d_path,
        prev_r_s_path = opt.prev_r_s_path,
        prev_video_path = opt.prev_video_path,
        a_cfg_scale = opt.a_cfg_scale,
        r_cfg_scale = opt.r_cfg_scale,
        e_cfg_scale = opt.e_cfg_scale,
        emo         = opt.emo,
        nfe            = opt.nfe,
        no_crop     = opt.no_crop,
        seed        = opt.seed,
        # is_speaking = opt.is_speaking,
        save_latent = opt.save_latent,
        detect_failure_case = opt.detect_failure_case
    )

    ### For debugging
    # transform = transforms.Compose([
    #     transforms.Resize((512, 512)),
    #     transforms.ToTensor(),
    #     transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    # ])
    # dataset = RAVDESSDataset(
    #     root_dir='/mnt/wwn-0x5002538f34a0a7de/data/RAVDESS/',
    #     window_size=int(2 * 25 + 10),
    #     transform=transform,
    #     split='train',
    #     audio_transform=None,
    #     audio_sample_rate=16000,
    #     fps=25,
    # )
    # dataloader = DataLoader(dataset, batch_size=2, shuffle=False)

    # opt.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # opt.vel_loss_weight = 1.0
    # for idx_batch, batch in enumerate(dataloader):
    #     if idx_batch > 10:
    #         break
    #     frames, audio, metadata = batch['frames'], batch['audio'], batch['metadata']
    #     frames = frames.to(opt.device)
    #     audio = audio.to(opt.device)
    #     loss_dict = agent.G(frames, audio)
    #     loss = loss_dict['loss']
    #     loss_ot = loss_dict['loss_ot']
    #     loss_vel = loss_dict['loss_vel']
    #     print(f"[idx_batch: {idx_batch}] loss: {loss}, loss_ot: {loss_ot}, loss_vel: {loss_vel}")
