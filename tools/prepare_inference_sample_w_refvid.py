# Example for the original FLOAT's LIA: PYTHONPATH=./ python tools/prepare_inference_sample.py
# Example for LIA_v4: PYTHONPATH=./ python tools/prepare_inference_sample.py --lia_version LIA_v4 --lia_path data/checkpoints/lia_4.pth
# Example for LIA-X: PYTHONPATH=./ python tools/prepare_inference_sample.py --LIA-X --dim_m 40


from generate import DataProcessor
from generate import InferenceOptions
from float.models.FLOAT import FLOAT
import torch
from loguru import logger

def main():
    FLOAT_variant = "replace"
    # Chloe
    ref_path = "data/in-context/test_assets/ChloeTing/chloe_ting_talking_40_f249.png"
    audio_path = "data/in-context/test_assets/ChloeTing/chloe_ting_talking_40.wav"
    ref_r_s_path = "data/in-context/test_assets/ChloeTing/chloe_puckering_lip_smirk_feats.pth"
    r_s_path = "data/in-context/test_assets/ChloeTing/chloe_puckering_lip.pth"
    # Jessica
    # ref_path = "data/in-context/test_assets/ChloeTing/chloe_ting_talking_40_f249.png"
    # audio_path = "data/in-context/test_assets/ChloeTing/chloe_ting_talking_40.wav"
    # ref_r_s_path = "data/in-context/test_assets/ChloeTing/chloe_puckering_lip_smirk_feats.pth"
    # # Phil
    # ref_path = "data/in-context/test_assets/ChloeTing/chloe_ting_talking_40_f249.png"
    # audio_path = "data/in-context/test_assets/ChloeTing/chloe_ting_talking_40.wav"
    # ref_r_s_path = "data/in-context/test_assets/ChloeTing/chloe_puckering_lip_smirk_feats.pth"

    opt = InferenceOptions().parse()
    opt.rank, opt.ngpus  = 0, 1
    opt.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    logger.info(opt)

    data_processor = DataProcessor(opt)
    data, _ = data_processor.preprocess(ref_path, audio_path, no_crop=False)

    model = FLOAT(opt)
    if opt.lia_version == "LIA_X":
        # pretrained LIA weights are already loaded in FLOAT
        pass
    else:
        state_dict = torch.load(opt.lia_path)
        model.motion_autoencoder.load_state_dict({k.replace("motion_autoencoder.", ""): v for k, v in state_dict.items() if k.startswith("motion_autoencoder.")})
        logger.info(f"Loaded LIA weights from {opt.lia_path}")
    logger.info("LIA version: " + opt.lia_version)
    model.cuda()
    model.eval()

    s = data['s'].to(opt.device)
    a = data['a']

    with torch.no_grad():
        if opt.lia_version == "LIA_X":
            s_r, _, s_r_feats = model.motion_autoencoder.enc(s, input_target=None)
            r_s_lambda = model.motion_autoencoder.enc.enc_r2t(s_r)
            r_s = model.motion_autoencoder.dec.direction(r_s_lambda)
        else:
            s_r, _, s_r_feats = model.motion_autoencoder.enc(s, input_target=None)
            r_s_lambda = model.motion_autoencoder.enc.fc(s_r)
            r_s = model.motion_autoencoder.dec.direction(r_s_lambda)

    # sam altman example
    # s_r: torch.Size([1, 512]), r_s_lambda: torch.Size([1, 20]), r_s: torch.Size([1, 512]), a: torch.Size([1, 240640])
    logger.info(f"s_r: {s_r.shape}, r_s_lambda: {r_s_lambda.shape}, r_s: {r_s.shape}, a: {a.shape}")

    # load reference video latents
    _3dmm_feat = torch.load(ref_r_s_path)
    ref_r_s = torch.load(r_s_path)

    data_inference = {
        's_r': s_r.cpu(),
        's_r_feats': [f.cpu() for f in s_r_feats],
        'r_s': r_s.cpu(),
        'ref_r_s': {
            'lia': ref_r_s.cpu(), 
            '3dmm': _3dmm_feat
        },
        'a': a.cpu(),
        'audio_path': audio_path
    }

    save_path =f"test_assets/data_inference_highres_w_3DMM.pth"
    torch.save(data_inference, save_path)
    logger.info(f"Saved {save_path}")

if __name__ == "__main__":
    main()
