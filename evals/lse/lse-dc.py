import argparse
import os
import pickle
import sys
# Add syncnet_python to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'syncnet_python'))

from syncnet_python.SyncNetInstance_calc_scores import SyncNetInstance

def get_args():
    parser = argparse.ArgumentParser(description = "SyncNet")
    parser.add_argument('--initial_model', type=str, default="./syncnet_python/data/syncnet_v2.model", help='')
    parser.add_argument('--batch_size', type=int, default='20', help='')
    parser.add_argument('--vshift', type=int, default='15', help='')
    parser.add_argument('--data_dir', type=str, default='./syncnet_python/data/work', help='')
    parser.add_argument('--vid', type=str, required=True, help='')
    parser.add_argument('--reference', type=str, default='', help='')
    parser.add_argument('--tmp_dir', type=str, default='./tmp', help='')
    parser.add_argument('--device', type=str, default='cuda', help='')
    return parser.parse_args()

if __name__ == "__main__":
    args = get_args()
    setattr(args,'work_dir',os.path.join(args.data_dir,'pywork'))

    model = SyncNetInstance()
    model.to(args.device)
    model.loadParameters(args.initial_model)

    vid_path = args.vid
    offset, conf, dist = model.evaluate(args, videofile=vid_path)
    print(f"LSE-O: {offset}")
    print(f"LSE-C: {conf}")
    print(f"LSE-D: {dist}")

    # ==================== PRINT RESULTS TO FILE ====================

    with open(os.path.join(args.tmp_dir,'activesd.pckl'), 'wb') as fil:
        # pickle.dump(dists, fil)
        pickle.dump(
            {
                'dist': float(dist),
                'conf': float(conf),
                'offset': float(offset)
            }, fil
        )
    print(f"Saved to {os.path.join(args.tmp_dir,'activesd.pckl')}")