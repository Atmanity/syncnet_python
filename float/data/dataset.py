from torch.utils.data import Dataset
from pathlib import Path
from .base import BaseDataset
from .RAVDESS import RAVDESSDataset
from .HDTF import HDTFDataset
from .TFHP import TFHPDataset
from .Hallo3 import Hallo3Dataset
from .VideoDataset import (TheSkinDeepListeningDataset, TheSkinDeepListeningZeroAudioDataset, TheSkinDeepTalkingDataset,
                            PsychologyIsListeningDataset, PsychologyIsListeningZeroAudioDataset, PsychologyIsTalkingDataset,
                            AmplifyMeHubListeningDataset, AmplifyMeHubListeningZeroAudioDataset, AmplifyMeHubTalkingDataset,
                            TheWellnessTheoryListeningDataset, TheWellnessTheoryListeningZeroAudioDataset, TheWellnessTheoryTalkingDataset,
                            PhilHellmuthTalkingDataset, PhilHellmuthListeningDataset, RealTalkListeningDataset,
                            CatherineMccordTalkingDataset, ChloeTingTalkingDataset, ChristiLukasiakTalkingDataset,
                            GeorgiaHassaratiTalkingDataset, IsabelTimermanTalkingDataset, JamieHessTalkingDataset,
                            JessicaWeissTalkingDataset)

class CombinedDataset(BaseDataset):
    def __init__(self, datasets):
        self.datasets = datasets

    def __len__(self):
        return sum(len(dataset) for dataset in self.datasets)

    def __getitem__(self, idx):
        idx_dataset = 0
        for dataset in self.datasets:
            if idx < len(dataset):
                return dataset[idx]
            idx -= len(dataset)
        raise IndexError

def build_dataset(
    root_dir,
    dataset_names,
    transform,
    window_size=60,
    split='train',
    audio_transform=None,
    audio_sample_rate=16000,
    fps=25,
    wav2vec_model_path='./checkpoints/wav2vec2-base-960h',
    use_speaking_scores=False,
):
    """
    Build a combined dataset from multiple datasets with weighted sampling.

    Args:
        root_dir (str): Root directory of the dataset
        dataset_names (str or list): Dataset name(s) to use
        transform (callable): Transform to apply to video frames
        window_size (int): Number of frames to sample in each window
        split (str): 'train' or 'val' to specify which split to use
        audio_transform (callable): Transform to apply to audio
        audio_sample_rate (int): Sample rate for audio
        fps (int): Frames per second of the video
        wav2vec_model_path (str): Path to wav2vec2 model checkpoints
    """

    # Mapping of dataset names to their corresponding classes
    dataset_classes = {
        "RAVDESS": RAVDESSDataset,
        "HDTF": HDTFDataset,
        "TFHP": TFHPDataset,
        "Hallo3": Hallo3Dataset,
        "TheSkinDeepListening": TheSkinDeepListeningDataset,
        "TheSkinDeepListeningZeroAudio": TheSkinDeepListeningZeroAudioDataset,
        "TheSkinDeepTalking": TheSkinDeepTalkingDataset,
        "PsychologyIsListening": PsychologyIsListeningDataset,
        "PsychologyIsListeningZeroAudio": PsychologyIsListeningZeroAudioDataset,
        "PsychologyIsTalking": PsychologyIsTalkingDataset,
        "AmplifyMeHubListening": AmplifyMeHubListeningDataset,
        "AmplifyMeHubListeningZeroAudio": AmplifyMeHubListeningZeroAudioDataset,
        "AmplifyMeHubTalking": AmplifyMeHubTalkingDataset,
        "TheWellnessTheoryListening": TheWellnessTheoryListeningDataset,
        "TheWellnessTheoryListeningZeroAudio": TheWellnessTheoryListeningZeroAudioDataset,
        "TheWellnessTheoryTalking": TheWellnessTheoryTalkingDataset,
        "PhilHellmuthTalking": PhilHellmuthTalkingDataset,
        "PhilHellmuthListening": PhilHellmuthListeningDataset,
        "RealTalkListening": RealTalkListeningDataset,
        "CatherineMccordTalking": CatherineMccordTalkingDataset,
        "ChloeTingTalking": ChloeTingTalkingDataset,
        "ChristiLukasiakTalking": ChristiLukasiakTalkingDataset,
        "GeorgiaHassaratiTalking": GeorgiaHassaratiTalkingDataset,
        "IsabelTimermanTalking": IsabelTimermanTalkingDataset,
        "JamieHessTalking": JamieHessTalkingDataset,
        "JessicaWeissTalking": JessicaWeissTalkingDataset,
    }

    if isinstance(dataset_names, str):
        dataset_names = [dataset_names]

    # Common parameters for all datasets
    common_params = {
        'root_dir': root_dir,
        'transform': transform,
        'window_size': window_size,
        'split': split,
        'audio_transform': audio_transform,
        'audio_sample_rate': audio_sample_rate,
        'fps': fps,
        'wav2vec_model_path': wav2vec_model_path,
        'use_speaking_scores': use_speaking_scores,
    }

    datasets = []
    for dataset_name in dataset_names:
        if dataset_name not in dataset_classes:
            raise ValueError(f"Invalid dataset: {dataset_name}")

        dataset_class = dataset_classes[dataset_name]
        datasets.append(dataset_class(**common_params))

    return CombinedDataset(datasets)
