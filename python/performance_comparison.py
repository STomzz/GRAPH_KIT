#!/usr/bin/env python3

import os
import subprocess
import sys

# TensorRT paths
TENSORRT_ROOT = "/home/tom/TensorRT-10.4.0.26"
TRTEXEC_PATH = os.path.join(TENSORRT_ROOT, "targets", "x86_64-linux-gnu", "bin", "trtexec")

def run_performance_test(engine_path, model_name, precision):
    """
    Run performance test for a given engine
    """
    cmd = [
        TRTEXEC_PATH,
        f"--loadEngine={engine_path}",
        "--duration=10000",   # Run for 10 seconds
        "--warmUp=2000",     # Warmup for 2 seconds
        "--avgRuns=10",      # Average over 10 runs
        "--exportTimes=/tmp/perf_results.json"  # Export timing results
    ]
    
    print(f"Running performance test for {model_name} ({precision})...")
    print(f"Command: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(f"Performance test completed for {model_name} ({precision})")
        
        # Extract performance metrics from output
        output_lines = result.stdout.split('\n')
        gpu_latency = None
        host_latency = None
        
        for line in output_lines:
            if "GPU latency:" in line and "Host latency:" in line:
                # Extract GPU and Host latency values
                parts = line.split()
                for i, part in enumerate(parts):
                    if part == "GPU":
                        gpu_latency = parts[i+2]  # GPU latency value
                    elif part == "Host":
                        host_latency = parts[i+2]  # Host latency value
        
        return gpu_latency, host_latency
    except subprocess.CalledProcessError as e:
        print(f"Error running performance test for {model_name} ({precision}): {e}")
        print(f"stderr: {e.stderr}")
        return None, None

def compare_performance():
    """
    Compare performance between FP32 and INT8 models
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    engine_dir = os.path.join(project_root, "engine")
    
    models = ["model1", "model2", "model3"]
    
    results = {}
    
    for model in models:
        print(f"\n{'='*60}")
        print(f"Testing {model}")
        print(f"{'='*60}")
        
        # Test FP32 model
        fp32_engine_path = os.path.join(engine_dir, f"{model}.engine")
        if os.path.exists(fp32_engine_path):
            fp32_gpu, fp32_host = run_performance_test(fp32_engine_path, model, "FP32")
        else:
            print(f"FP32 engine not found: {fp32_engine_path}")
            fp32_gpu, fp32_host = None, None
            
        # Test INT8 model
        int8_engine_path = os.path.join(engine_dir, f"{model}_int8.engine")
        if os.path.exists(int8_engine_path):
            int8_gpu, int8_host = run_performance_test(int8_engine_path, model, "INT8")
        else:
            print(f"INT8 engine not found: {int8_engine_path}")
            int8_gpu, int8_host = None, None
            
        # Store results
        results[model] = {
            "FP32": {"GPU": fp32_gpu, "Host": fp32_host},
            "INT8": {"GPU": int8_gpu, "Host": int8_host}
        }
        
        # Calculate speedup if both results are available
        if fp32_gpu and int8_gpu:
            try:
                fp32_ms = float(fp32_gpu.replace('ms', ''))
                int8_ms = float(int8_gpu.replace('ms', ''))
                speedup = fp32_ms / int8_ms if int8_ms > 0 else 0
                print(f"Speedup: {speedup:.2f}x (FP32: {fp32_ms}ms -> INT8: {int8_ms}ms)")
            except ValueError:
                print("Could not calculate speedup due to parsing error")
    
    # Print summary
    print(f"\n{'='*60}")
    print("PERFORMANCE COMPARISON SUMMARY")
    print(f"{'='*60}")
    
    for model, data in results.items():
        print(f"\n{model}:")
        print(f"  FP32 - GPU: {data['FP32']['GPU']}, Host: {data['FP32']['Host']}")
        print(f"  INT8 - GPU: {data['INT8']['GPU']}, Host: {data['INT8']['Host']}")
        
        # Calculate speedup if both results are available
        if data['FP32']['GPU'] and data['INT8']['GPU']:
            try:
                fp32_ms = float(data['FP32']['GPU'].replace('ms', ''))
                int8_ms = float(data['INT8']['GPU'].replace('ms', ''))
                speedup = fp32_ms / int8_ms if int8_ms > 0 else 0
                print(f"  Speedup: {speedup:.2f}x")
            except ValueError:
                print("  Could not calculate speedup due to parsing error")

if __name__ == "__main__":
    compare_performance()