#!/usr/bin/env python3
"""
Merge new latents with existing latents, adjusting indices appropriately.
"""

import torch
import pandas as pd
import argparse
import os


def merge_latents(existing_latents_path: str, new_latents_path: str,
                  existing_index_path: str, new_index_path: str,
                  output_latents_path: str, output_index_path: str):
    """Merge new latents with existing ones."""

    # Load existing latents and index
    if os.path.exists(existing_latents_path) and os.path.getsize(existing_latents_path) > 0:
        existing_latents = torch.load(existing_latents_path, map_location='cpu')
        print(f"Loaded existing latents: {existing_latents.shape}")
    else:
        existing_latents = None
        print("No existing latents found")

    if os.path.exists(existing_index_path) and os.path.getsize(existing_index_path) > 0:
        existing_index = pd.read_csv(existing_index_path)
        print(f"Loaded existing index: {len(existing_index)} videos")
    else:
        existing_index = pd.DataFrame(columns=['VideoPath', 'StartIdx', 'EndIdx'])
        print("No existing index found")

    # Load new latents and index
    new_latents = torch.load(new_latents_path, map_location='cpu')
    print(f"Loaded new latents: {new_latents.shape}")

    new_index = pd.read_csv(new_index_path)
    print(f"Loaded new index: {len(new_index)} videos")

    # Normalize column names to handle both formats
    # Check which column name format is used
    if 'StartIdx' in new_index.columns:
        start_col = 'StartIdx'
        end_col = 'EndIdx'
    elif 'start_idx' in new_index.columns:
        start_col = 'start_idx'
        end_col = 'end_idx'
    else:
        raise ValueError(f"Unknown column format. Found columns: {new_index.columns.tolist()}")

    # Normalize existing index if needed
    if existing_index is not None and len(existing_index) > 0:
        if 'StartIdx' in existing_index.columns and start_col == 'start_idx':
            existing_index = existing_index.rename(columns={'StartIdx': 'start_idx', 'EndIdx': 'end_idx'})
            start_col = 'start_idx'
            end_col = 'end_idx'
        elif 'start_idx' in existing_index.columns and start_col == 'StartIdx':
            existing_index = existing_index.rename(columns={'start_idx': 'StartIdx', 'end_idx': 'EndIdx'})
            start_col = 'StartIdx'
            end_col = 'EndIdx'

    # Adjust new index start positions
    if existing_latents is not None:
        offset = len(existing_latents)
        new_index[start_col] = new_index[start_col] + offset
        new_index[end_col] = new_index[end_col] + offset
    else:
        offset = 0

    # Concatenate latents
    if existing_latents is not None:
        merged_latents = torch.cat([existing_latents, new_latents], dim=0)
    else:
        merged_latents = new_latents

    # Concatenate indices (ensure column names match)
    if len(existing_index) > 0:
        # Rename columns to match if needed
        if set(existing_index.columns) != set(new_index.columns):
            if 'StartIdx' in existing_index.columns and 'start_idx' in new_index.columns:
                new_index = new_index.rename(columns={'start_idx': 'StartIdx', 'end_idx': 'EndIdx'})
            elif 'start_idx' in existing_index.columns and 'StartIdx' in new_index.columns:
                existing_index = existing_index.rename(columns={'StartIdx': 'start_idx', 'EndIdx': 'end_idx'})
                new_index = new_index.rename(columns={'StartIdx': 'start_idx', 'EndIdx': 'end_idx'})

    merged_index = pd.concat([existing_index, new_index], ignore_index=True)

    # Save merged results
    torch.save(merged_latents, output_latents_path)
    merged_index.to_csv(output_index_path, index=False)

    print(f"Merged latents: {len(existing_latents) if existing_latents is not None else 0} + {len(new_latents)} = {len(merged_latents)} frames")
    print(f"Merged index: {len(existing_index)} + {len(new_index)} = {len(merged_index)} videos")
    print(f"Saved to: {output_latents_path} and {output_index_path}")


def main():
    parser = argparse.ArgumentParser(description='Merge new latents with existing latents')
    parser.add_argument('--existing_latents', type=str, required=True, help='Path to existing latents.pth')
    parser.add_argument('--new_latents', type=str, required=True, help='Path to new latents.pth')
    parser.add_argument('--existing_index', type=str, required=True, help='Path to existing latent_index.csv')
    parser.add_argument('--new_index', type=str, required=True, help='Path to new latent_index.csv')
    parser.add_argument('--output_latents', type=str, required=True, help='Output path for merged latents')
    parser.add_argument('--output_index', type=str, required=True, help='Output path for merged index')
    args = parser.parse_args()

    merge_latents(
        args.existing_latents, args.new_latents,
        args.existing_index, args.new_index,
        args.output_latents, args.output_index
    )


if __name__ == '__main__':
    main()