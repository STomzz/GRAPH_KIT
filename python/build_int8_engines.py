#!/usr/bin/env python3

import os
import subprocess
import sys

# TensorRT paths
TENSORRT_ROOT = "/home/tom/TensorRT-10.4.0.26"
TRTEXEC_PATH = os.path.join(TENSORRT_ROOT, "targets", "x86_64-linux-gnu", "bin", "trtexec")

def build_int8_engine(onnx_path, engine_path, calib_cache_path=None):
    """
    Build INT8 TensorRT engine from ONNX model
    """
    cmd = [
        TRTEXEC_PATH,
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        "--int8",
        "--memPoolSize=workspace:4096M",  # 4GB workspace
        "--avgTiming=10",    # Average 10 times for kernel selection
        "--warmUp=500",      # Warmup for 500ms
        "--iterations=100"   # Run 100 iterations for timing
    ]
    
    # If calibration cache exists, use it
    if calib_cache_path and os.path.exists(calib_cache_path):
        cmd.append(f"--calib={calib_cache_path}")
    
    print(f"Building INT8 engine for {onnx_path}...")
    print(f"Command: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(f"Successfully built INT8 engine: {engine_path}")
        print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error building INT8 engine: {e}")
        print(f"stderr: {e.stderr}")
        print(f"stdout: {e.stdout}")
        return False

def build_all_int8_engines():
    """
    Build INT8 engines for all models
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    onnx_dir = os.path.join(project_root, "onnx")
    engine_dir = os.path.join(project_root, "engine")
    calib_dir = os.path.join(project_root, "calib")
    
    # Create directories if they don't exist
    os.makedirs(engine_dir, exist_ok=True)
    os.makedirs(calib_dir, exist_ok=True)
    
    models = ["model1", "model2", "model3"]
    
    for model in models:
        onnx_path = os.path.join(onnx_dir, f"{model}.onnx")
        engine_path = os.path.join(engine_dir, f"{model}_int8.engine")
        calib_cache_path = os.path.join(calib_dir, f"{model}_calib.cache")
        
        if not os.path.exists(onnx_path):
            print(f"ONNX model not found: {onnx_path}")
            continue
            
        print(f"\nBuilding INT8 engine for {model}...")
        build_int8_engine(onnx_path, engine_path, calib_cache_path)

if __name__ == "__main__":
    build_all_int8_engines()