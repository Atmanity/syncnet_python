#!/usr/bin/env python3
"""
GPU Runtime Benchmark for FMT (Flow Matching Transformer) Module

This script benchmarks the runtime performance of the FMT model on GPU,
including proper CUDA event timing, warmup runs, and statistics over multiple samples.
"""

import os
import sys
import argparse
import torch
import numpy as np
from loguru import logger

# Add parent directory to path to import float modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from float.models.FMT import FlowMatchingTransformer
from float.options.base_options import BaseOptions


class BenchmarkConfig:
    """Configuration for benchmarking"""
    def __init__(self):
        self.warmup_runs = 10
        self.benchmark_runs = 50
        self.batch_size = 1
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        

def create_dummy_inputs(opt, batch_size=1, device='cuda'):
    """
    Create dummy inputs for FMT model forward pass.
    
    Args:
        opt: Options object with model configuration
        batch_size: Batch size for inputs
        device: Device to place tensors on
        
    Returns:
        Dictionary of input tensors
    """
    num_frames = int(opt.wav2vec_sec * opt.fps)
    num_prev_frames = int(opt.num_prev_frames)
    
    inputs = {
        't': torch.rand(batch_size, device=device),  # timestep [0, 1]
        'x': torch.randn(batch_size, num_frames, opt.dim_w, device=device),  # motion latent
        'wa': torch.randn(batch_size, num_frames, opt.dim_a, device=device),  # audio latent
        'wr': torch.randn(batch_size, opt.dim_w, device=device),  # reference motion latent
        'we': torch.randn(batch_size, 1, opt.dim_e, device=device),  # emotion latent
        'alpha_dict': None,
        'prev_x': torch.randn(batch_size, num_prev_frames, opt.dim_w, device=device) if num_prev_frames > 0 else None,
        'prev_wa': torch.randn(batch_size, num_prev_frames, opt.dim_a, device=device) if num_prev_frames > 0 else None,
    }
    
    return inputs


def benchmark_forward_pass(model, inputs, warmup_runs=10, benchmark_runs=50):
    """
    Benchmark model forward pass with proper CUDA event timing.
    Uses forward_with_cfv to match actual inference behavior.
    
    Args:
        model: FMT model to benchmark
        inputs: Dictionary of input tensors
        warmup_runs: Number of warmup iterations
        benchmark_runs: Number of benchmark iterations
        
    Returns:
        Dictionary with timing statistics
    """
    device = next(model.parameters()).device
    
    logger.info(f"Running {warmup_runs} warmup iterations...")
    
    # Warmup phase
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model.forward_with_cfv(
                t=inputs['t'],
                x=inputs['x'],
                wa=inputs['wa'],
                wr=inputs['wr'],
                we=inputs['we'],
                alpha_dict=inputs['alpha_dict'],
                prev_x=inputs['prev_x'],
                prev_wa=inputs['prev_wa'],
                a_cfg_scale=2.0,
                r_cfg_scale=1.0,
                e_cfg_scale=1.0,
                s_cfg_scale=1.0,
            )
            if device.type == 'cuda':
                torch.cuda.synchronize()
    
    logger.info(f"Running {benchmark_runs} benchmark iterations...")
    
    # Benchmark phase with CUDA events for precise timing
    timings = []
    
    if device.type == 'cuda':
        # Use CUDA events for precise GPU timing
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        with torch.no_grad():
            for _ in range(benchmark_runs):
                start_event.record()
                _ = model.forward_with_cfv(
                    t=inputs['t'],
                    x=inputs['x'],
                    wa=inputs['wa'],
                    wr=inputs['wr'],
                    we=inputs['we'],
                    alpha_dict=inputs['alpha_dict'],
                    prev_x=inputs['prev_x'],
                    prev_wa=inputs['prev_wa'],
                    a_cfg_scale=2.0,
                    r_cfg_scale=1.0,
                    e_cfg_scale=1.0,
                    s_cfg_scale=1.0,
                )
                end_event.record()
                torch.cuda.synchronize()
                
                # Get elapsed time in milliseconds
                elapsed_time = start_event.elapsed_time(end_event)
                timings.append(elapsed_time)
    else:
        # CPU timing
        import time
        with torch.no_grad():
            for _ in range(benchmark_runs):
                start_time = time.perf_counter()
                _ = model.forward_with_cfv(
                    t=inputs['t'],
                    x=inputs['x'],
                    wa=inputs['wa'],
                    wr=inputs['wr'],
                    we=inputs['we'],
                    alpha_dict=inputs['alpha_dict'],
                    prev_x=inputs['prev_x'],
                    prev_wa=inputs['prev_wa'],
                    a_cfg_scale=2.0,
                    r_cfg_scale=1.0,
                    e_cfg_scale=1.0,
                    s_cfg_scale=1.0,
                )
                end_time = time.perf_counter()
                timings.append((end_time - start_time) * 1000)  # Convert to ms
    
    # Compute statistics
    timings = np.array(timings)
    stats = {
        'mean': np.mean(timings),
        'std': np.std(timings),
        'min': np.min(timings),
        'max': np.max(timings),
        'median': np.median(timings),
        'p95': np.percentile(timings, 95),
        'p99': np.percentile(timings, 99),
        'all_timings': timings
    }
    
    return stats


def benchmark_memory_usage(model, inputs):
    """
    Benchmark GPU memory usage.
    
    Args:
        model: FMT model to benchmark
        inputs: Dictionary of input tensors
        
    Returns:
        Dictionary with memory statistics
    """
    device = next(model.parameters()).device
    
    if device.type != 'cuda':
        logger.warning("Memory benchmarking only available for CUDA devices")
        return {}
    
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    # Measure memory before
    mem_before = torch.cuda.memory_allocated() / 1024**2  # MB
    
    with torch.no_grad():
        _ = model.forward_with_cfv(
            t=inputs['t'],
            x=inputs['x'],
            wa=inputs['wa'],
            wr=inputs['wr'],
            we=inputs['we'],
            alpha_dict=inputs['alpha_dict'],
            prev_x=inputs['prev_x'],
            prev_wa=inputs['prev_wa'],
            a_cfg_scale=2.0,
            r_cfg_scale=1.0,
            e_cfg_scale=1.0,
            s_cfg_scale=1.0,
        )
        torch.cuda.synchronize()
    
    # Measure memory after
    mem_after = torch.cuda.memory_allocated() / 1024**2  # MB
    mem_peak = torch.cuda.max_memory_allocated() / 1024**2  # MB
    
    stats = {
        'allocated_before_mb': mem_before,
        'allocated_after_mb': mem_after,
        'peak_allocated_mb': mem_peak,
        'activation_memory_mb': mem_peak - mem_before
    }
    
    return stats


def print_results(timing_stats, memory_stats, model_info, config):
    """
    Print formatted benchmark results.
    
    Args:
        timing_stats: Dictionary with timing statistics
        memory_stats: Dictionary with memory statistics
        model_info: Dictionary with model information
        config: Benchmark configuration
    """
    print("\n" + "="*80)
    print(" FMT Model Runtime Benchmark Results")
    print("="*80)
    
    print("\n[Configuration]")
    print(f"  Batch Size: {config.batch_size}")
    print(f"  Wav2Vec Sec: {model_info['wav2vec_sec']}")
    print(f"  Num Frames: {model_info['num_frames']}")
    print(f"  Num Prev Frames: {model_info['num_prev_frames']}")
    print(f"  Warmup Runs: {config.warmup_runs}")
    print(f"  Benchmark Runs: {config.benchmark_runs}")
    
    print("\n[Timing Results]")
    print(f"  Mean:      {timing_stats['mean']:8.3f} ms")
    print(f"  Std Dev:   {timing_stats['std']:8.3f} ms")
    print(f"  Min:       {timing_stats['min']:8.3f} ms")
    print(f"  Max:       {timing_stats['max']:8.3f} ms")
    print(f"  Median:    {timing_stats['median']:8.3f} ms")
    print(f"  95th pct:  {timing_stats['p95']:8.3f} ms")
    print(f"  99th pct:  {timing_stats['p99']:8.3f} ms")
    print(f"  Throughput: {1000.0 / timing_stats['mean']:.2f} samples/sec")
    
    if memory_stats:
        print("\n[Memory Usage]")
        print(f"  Peak Allocated:      {memory_stats['peak_allocated_mb']:8.2f} MB")
        print(f"  Activation Memory:   {memory_stats['activation_memory_mb']:8.2f} MB")
    
    print("\n" + "="*80 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Benchmark FMT model runtime on GPU')
    parser.add_argument('--batch_size', type=int, default=1, help='Batch size for benchmarking')
    parser.add_argument('--warmup_runs', type=int, default=10, help='Number of warmup iterations')
    parser.add_argument('--benchmark_runs', type=int, default=50, help='Number of benchmark iterations')
    parser.add_argument('--num_prev_frames', type=int, default=None, help='Number of previous frames (default: use model default)')
    parser.add_argument('--wav2vec_sec', type=float, default=None, help='Window length in seconds (default: use model default)')
    parser.add_argument('--save_results', type=str, default=None, help='Path to save detailed results (JSON)')
    
    args = parser.parse_args()
    
    # Setup device
    if not torch.cuda.is_available():
        logger.error("CUDA is not available! This benchmark requires GPU.")
        sys.exit(1)
    
    device = torch.device('cuda')
    logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
    logger.info(f"CUDA Version: {torch.version.cuda}")
    
    # Create benchmark config
    config = BenchmarkConfig()
    config.warmup_runs = args.warmup_runs
    config.benchmark_runs = args.benchmark_runs
    config.batch_size = args.batch_size
    config.device = device
    
    # Create model options using BaseOptions with default settings
    logger.info("Creating model configuration...")
    opt_parser = BaseOptions()
    opt_args = []
    
    if args.num_prev_frames is not None:
        opt_args.extend(['--num_prev_frames', str(args.num_prev_frames)])
        logger.info(f"Using num_prev_frames: {args.num_prev_frames}")
    
    if args.wav2vec_sec is not None:
        opt_args.extend(['--wav2vec_sec', str(args.wav2vec_sec)])
        logger.info(f"Using wav2vec_sec: {args.wav2vec_sec}")
    
    opt = opt_parser.parse(args=opt_args)
    
    # Add rank for device compatibility
    opt.rank = device
    
    # Create model
    logger.info("Initializing FMT model...")
    model = FlowMatchingTransformer(opt)
    model = model.to(device)
    model.eval()
    
    # Create dummy inputs
    logger.info("Creating dummy inputs...")
    inputs = create_dummy_inputs(opt, batch_size=args.batch_size, device=device)
    
    # Benchmark timing
    logger.info("Benchmarking forward pass timing...")
    timing_stats = benchmark_forward_pass(
        model, 
        inputs, 
        warmup_runs=config.warmup_runs,
        benchmark_runs=config.benchmark_runs
    )
    
    # Benchmark memory
    memory_stats = {}
    if device.type == 'cuda':
        logger.info("Benchmarking memory usage...")
        memory_stats = benchmark_memory_usage(model, inputs)
    
    # Prepare model info for print
    model_info = {
        'wav2vec_sec': opt.wav2vec_sec,
        'num_frames': int(opt.wav2vec_sec * opt.fps),
        'num_prev_frames': opt.num_prev_frames,
    }
    
    # Print results
    print_results(timing_stats, memory_stats, model_info, config)
    
    # Save results if requested
    if args.save_results:
        import json
        results = {
            'config': {
                'batch_size': args.batch_size,
                'wav2vec_sec': opt.wav2vec_sec,
                'num_frames': int(opt.wav2vec_sec * opt.fps),
                'num_prev_frames': opt.num_prev_frames,
                'warmup_runs': args.warmup_runs,
                'benchmark_runs': args.benchmark_runs,
            },
            'timing_stats': {
                'mean_ms': float(timing_stats['mean']),
                'std_ms': float(timing_stats['std']),
                'min_ms': float(timing_stats['min']),
                'max_ms': float(timing_stats['max']),
                'median_ms': float(timing_stats['median']),
                'p95_ms': float(timing_stats['p95']),
                'p99_ms': float(timing_stats['p99']),
                'throughput_samples_per_sec': float(1000.0 / timing_stats['mean']),
            },
            'memory_stats': memory_stats,
        }
        
        with open(args.save_results, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {args.save_results}")


if __name__ == '__main__':
    main()

