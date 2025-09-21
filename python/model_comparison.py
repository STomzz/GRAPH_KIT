#!/usr/bin/env python3

import os
import subprocess
import sys

# TensorRT paths
TENSORRT_ROOT = "/home/tom/TensorRT-10.4.0.26"
TRTEXEC_PATH = os.path.join(TENSORRT_ROOT, "targets", "x86_64-linux-gnu", "bin", "trtexec")

def get_engine_size(engine_path):
    """
    Get the size of the engine file in MB
    """
    if os.path.exists(engine_path):
        size_bytes = os.path.getsize(engine_path)
        size_mb = size_bytes / (1024 * 1024)
        return size_mb
    return None

def get_model_info(engine_path):
    """
    Get model information using trtexec
    """
    cmd = [
        TRTEXEC_PATH,
        f"--loadEngine={engine_path}",
        "--verbose"
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        output_lines = result.stdout.split('\n')
        
        # Look for key information in the output
        layers = None
        weights_mem = None
        
        for line in output_lines:
            if "Total Weights Memory" in line:
                weights_mem = line.split(":")[-1].strip()
            elif "layers" in line.lower() and "total" in line.lower():
                layers = line.strip()
                
        return layers, weights_mem
    except subprocess.TimeoutExpired:
        return None, None
    except subprocess.CalledProcessError as e:
        return None, None

def compare_models():
    """
    Compare FP32 and INT8 models
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    engine_dir = os.path.join(project_root, "engine")
    
    models = ["model1", "model2", "model3"]
    
    print(f"{'='*80}")
    print("MODEL COMPARISON: FP32 vs INT8")
    print(f"{'='*80}")
    print(f"{'Model':<10} {'Precision':<10} {'Size (MB)':<12} {'Notes'}")
    print(f"{'-'*80}")
    
    for model in models:
        # FP32 model
        fp32_engine_path = os.path.join(engine_dir, f"{model}.engine")
        fp32_size = get_engine_size(fp32_engine_path) if os.path.exists(fp32_engine_path) else None
        
        # INT8 model
        int8_engine_path = os.path.join(engine_dir, f"{model}_int8.engine")
        int8_size = get_engine_size(int8_engine_path) if os.path.exists(int8_engine_path) else None
        
        # Display results
        if fp32_size:
            print(f"{model:<10} {'FP32':<10} {fp32_size:<12.2f} ")
        if int8_size:
            print(f"{model:<10} {'INT8':<10} {int8_size:<12.2f} ", end="")
            if fp32_size:
                reduction = ((fp32_size - int8_size) / fp32_size) * 100
                print(f"Size reduction: {reduction:.1f}%")
            else:
                print()

if __name__ == "__main__":
    compare_models()