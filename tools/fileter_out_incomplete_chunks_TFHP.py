import h5py
import torch
import os

def copy_group_structure_with_filter(source_group, target_group, incomplete_chunks, current_path=""):
    """Recursively copy HDF5 group structure, filtering out incomplete chunks across all groups"""
    
    for key in source_group.keys():
        item = source_group[key]
        current_item_path = f"{current_path}/{key}" if current_path else key
        
        if isinstance(item, h5py.Group):
            # Create group in target
            new_group = target_group.create_group(key)
            
            # Copy attributes if any
            for attr_name, attr_value in item.attrs.items():
                new_group.attrs[attr_name] = attr_value
            
            # Recursively copy contents
            copy_group_structure_with_filter(item, new_group, incomplete_chunks, current_item_path)
            
        elif isinstance(item, h5py.Dataset):
            # Check if this chunk should be skipped
            if key.startswith('chunk_'):
                # Build the chunk path for comparison (subject/sequence/chunk_XXX)
                path_parts = current_item_path.split('/')
                # print(f"DEBUG: Processing chunk {key} at path {current_item_path}")
                # print(f"DEBUG: Path parts: {path_parts}")
                
                if len(path_parts) >= 3:  # Should be [subject, sequence, chunk_XXX]
                    chunk_path = f"{path_parts[0]}/{path_parts[1]}/{key}"  # subject/sequence/chunk_XXX
                    # print(f"DEBUG: Constructed chunk_path: {chunk_path}")
                    # print(f"DEBUG: Incomplete chunks set contains: {list(incomplete_chunks)[:5]}...")  # Show first 5
                    
                    if chunk_path in incomplete_chunks:
                        print(f"Skipping incomplete chunk: {item.name}")
                        continue
                    else:
                        print(f"Copying complete chunk: {item.name}, shape: {item.shape}")
                else:
                    print(f"Warning: Could not construct path for chunk {key} at {current_item_path} (path_parts: {path_parts})")
            
            # Copy dataset
            dataset = target_group.create_dataset(key, data=item[:], dtype=item.dtype)
            
            # Copy attributes if any
            for attr_name, attr_value in item.attrs.items():
                dataset.attrs[attr_name] = attr_value

def filter_hdf5_file(input_file, output_file, chunk_size=38400):
    """Create a new HDF5 file with incomplete chunks filtered out"""
    
    print(f"Reading from: {input_file}")
    print(f"Writing to: {output_file}")
    print(f"Filtering chunks with size < {chunk_size}")
    
    # First pass: identify incomplete chunks from audio group
    incomplete_chunks = set()
    
    with h5py.File(input_file, 'r') as source:
        if 'audio' in source:
            print("Identifying incomplete chunks from audio group...")
            audio_group = source['audio']
            for subject in audio_group.keys():
                for sequence in audio_group[subject].keys():
                    sequence_group = audio_group[subject][sequence]
                    for chunk_key in sequence_group.keys():
                        if chunk_key.startswith('chunk_'):
                            chunk_data = sequence_group[chunk_key]
                            if chunk_data.shape[-1] < chunk_size:
                                chunk_path = f"{subject}/{sequence}/{chunk_key}"
                                incomplete_chunks.add(chunk_path)
                                print(f"Marking incomplete chunk: {chunk_path}, shape: {chunk_data.shape}")
    
    print(f"Found {len(incomplete_chunks)} incomplete chunks to filter out")
    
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
                    
                    # Apply filtering to all groups (audio, r_s, metadata)
                    print(f"Processing group: {key}")
                    copy_group_structure_with_filter(item, new_group, incomplete_chunks)
                
                elif isinstance(item, h5py.Dataset):
                    # Copy dataset directly
                    print(f"Copying dataset: {key}, shape: {item.shape}")
                    dataset = target.create_dataset(key, data=item[:], dtype=item.dtype)
                    
                    # Copy attributes
                    for attr_name, attr_value in item.attrs.items():
                        dataset.attrs[attr_name] = attr_value

if __name__ == "__main__":
    input_file = './tfhp_preprocessed.h5'
    output_file = './tfhp_preprocessed_filtered.h5'
    
    # Remove output file if it exists
    if os.path.exists(output_file):
        os.remove(output_file)
        print(f"Removed existing {output_file}")
    
    # Filter the HDF5 file
    filter_hdf5_file(input_file, output_file)
    
    print(f"\nFiltering complete! New file created: {output_file}")
    
    # Quick verification
    print("\nVerifying the new file structure...")
    with h5py.File(output_file, 'r') as f:
        print(f"Root keys: {list(f.keys())}")
        if 'audio' in f:
            audio_count = 0
            chunk_count = 0
            for subject in f['audio'].keys():
                for sequence in f['audio'][subject].keys():
                    audio_count += 1
                    sequence_chunks = len(f['audio'][subject][sequence].keys())
                    chunk_count += sequence_chunks
                    print(f"audio/{subject}/{sequence}: {sequence_chunks} chunks")
            print(f"Total sequences: {audio_count}, Total chunks: {chunk_count}")