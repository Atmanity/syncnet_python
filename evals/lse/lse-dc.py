import argparse
from syncnet_python.SyncNetInstance_calc_scores import SyncNetInstance

def get_args():
    parser = argparse.ArgumentParser(description = "SyncNet")
    parser.add_argument('--initial_model', type=str, default="/home/zliao/Codes/float_main/evals/lse/syncnet_python/data/syncnet_v2.model", help='')
    parser.add_argument('--batch_size', type=int, default='20', help='')
    parser.add_argument('--vshift', type=int, default='15', help='')
    parser.add_argument('--data_dir', type=str, default='/home/zliao/Codes/float_main/evals/lse/syncnet_python/data/work', help='')
    parser.add_argument('--vid', type=str, default='/home/zliao/Codes/float_main/g.mp4', help='')
    parser.add_argument('--reference', type=str, default='', help='')
    parser.add_argument('--device', type=str, default='cuda', help='')
    return parser.parse_args()

if __name__ == "__main__":
    args = get_args()
    
    model = SyncNetInstance()
    model.to(args.device)
    model.loadParameters(args.initial_model);
    
    vid_path = args.vid
    offset, conf, dist = model.evaluate_framewise(args, videofile=vid_path)
    print(f"LSE-C: {conf}")
    print(f"LSE-D: {dist}")