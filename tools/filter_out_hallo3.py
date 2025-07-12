import h5py
import os
import statistics
from tqdm import tqdm

def copy_group_structure_with_filter(source_group, target_group, short_samples, mismatched_samples, group_name=""):
    """Copy HDF5 group structure, filtering out samples shorter than 60 frames"""
    
    for key in source_group.keys():
        item = source_group[key]
        
        if isinstance(item, h5py.Group):
            # Create group in target
            new_group = target_group.create_group(key)
            
            # Copy attributes if any
            for attr_name, attr_value in item.attrs.items():
                new_group.attrs[attr_name] = attr_value
            
            # Recursively copy contents
            copy_group_structure_with_filter(item, new_group, short_samples, mismatched_samples, key)
            
        elif isinstance(item, h5py.Dataset):
            # Check if this sample should be skipped
            if key in short_samples:
                print(f"Skipping short sample: {group_name}/{key}")
                continue
            elif key in mismatched_samples:
                print(f"Skipping mismatched sample: {group_name}/{key}")
                continue
            else:
                print(f"Copying sample: {group_name}/{key}, shape: {item.shape}")
            
            # Copy dataset
            dataset = target_group.create_dataset(key, data=item[:], dtype=item.dtype)
            
            # Copy attributes if any
            for attr_name, attr_value in item.attrs.items():
                dataset.attrs[attr_name] = attr_value

def filter_hdf5_file(input_file, output_file, min_frames=60, min_audio_samples=38400):
    """Create a new HDF5 file with samples shorter than min_frames or min_audio_samples filtered out"""
    
    print(f"Reading from: {input_file}")
    print(f"Writing to: {output_file}")
    print(f"Filtering samples with less than {min_frames} frames OR less than {min_audio_samples} audio samples")
    
    # First pass: identify short samples from both r_s and audio groups
    short_samples = set()
    mismatched_samples = set()
    
    with h5py.File(input_file, 'r') as source:
        # Check frame count from r_s group
        r_s_group = source['r_s']
        for sample_id in tqdm(r_s_group.keys()):
            # Identify short samples from r_s group
            sample_data = r_s_group[sample_id]
            num_frames = sample_data.shape[0]
            if num_frames < min_frames:
                short_samples.add(sample_id)
                print(f"Marking short sample (frames): {sample_id}, frames: {num_frames}")
            else:
                print(f"Identifying short samples from audio group: {sample_id}")
                audio_length = source['audio'][sample_id].shape[-1]
                if audio_length < min_audio_samples:
                    short_samples.add(sample_id)
                    print(f"Marking short sample (audio): {sample_id}, audio length: {audio_length}")
            
            if (num_frames - 1) * 16000 / 25 > audio_length:
                mismatched_samples.add(sample_id)
    
    print(f"Found {len(short_samples)} short samples to filter out")
    
    with h5py.File(input_file, 'r') as source:
        with h5py.File(output_file, 'w') as target:
            
            # Copy root level attributes
            for attr_name, attr_value in source.attrs.items():
                target.attrs[attr_name] = attr_value
            
            for key in source.keys():
                item = source[key]
                
                if isinstance(item, h5py.Group):
                    # Create group in target
                    new_group = target.create_group(key)
                    
                    # Copy attributes
                    for attr_name, attr_value in item.attrs.items():
                        new_group.attrs[attr_name] = attr_value
                    
                    # Apply filtering to all groups (audio, r_s, metadata, etc.)
                    print(f"Processing group: {key}")
                    copy_group_structure_with_filter(item, new_group, short_samples, mismatched_samples, key)
                
                elif isinstance(item, h5py.Dataset):
                    # Copy dataset directly
                    print(f"Copying dataset: {key}, shape: {item.shape}")
                    dataset = target.create_dataset(key, data=item[:], dtype=item.dtype)
                    
                    # Copy attributes
                    for attr_name, attr_value in item.attrs.items():
                        dataset.attrs[attr_name] = attr_value

if __name__ == "__main__":
    input_file = './data/hallo3_preprocessed.h5'
    output_file = './data/hallo3_preprocessed_filtered.h5'
    
    # Remove output file if it exists
    if os.path.exists(output_file):
        os.remove(output_file)
        print(f"Removed existing {output_file}")
    
    # Filter the HDF5 file
    filter_hdf5_file(input_file, output_file, min_frames=60, min_audio_samples=38400)
    
    print(f"\nFiltering complete! New file created: {output_file}")
    
    # Quick verification
    print("\nVerifying the new file structure...")
    num_frames_list = []
    with h5py.File(output_file, 'r') as f:
        print(f"Root keys: {list(f.keys())}")
        for sample_id in f['r_s'].keys():
            num_frames = f['r_s'][sample_id].shape[0]
            num_frames_list.append(num_frames)
        print(f"Total samples: {len(num_frames_list)}")
        print(f"Min frames: {min(num_frames_list)}")
        print(f"Max frames: {max(num_frames_list)}")
        print(f"Average frames: {sum(num_frames_list) / len(num_frames_list)}")
        print(f"Median frames: {statistics.median(num_frames_list)}")