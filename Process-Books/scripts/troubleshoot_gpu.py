#!/usr/bin/env python3
"""
GPU Troubleshooting Script for Marker PDF Processing.
Comprehensive diagnostics for GPU detection issues.
"""

import subprocess
import sys
import os
from pathlib import Path

def print_header(title):
    """Print a formatted header."""
    print("\n" + "=" * 60)
    print(f"🔍 {title}")
    print("=" * 60)

def run_command(cmd, description):
    """Run a command and return the result."""
    print(f"\n📋 {description}")
    print(f"Command: {cmd}")
    print("-" * 40)
    
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
        if result.returncode == 0:
            print("✅ Success")
            print(result.stdout)
        else:
            print("❌ Failed")
            print(f"Error: {result.stderr}")
        return result
    except subprocess.TimeoutExpired:
        print("⏰ Timeout")
        return None
    except Exception as e:
        print(f"❌ Exception: {e}")
        return None

def check_nvidia_drivers():
    """Check NVIDIA driver installation."""
    print_header("NVIDIA Driver Check")
    
    # Check nvidia-smi
    result = run_command("nvidia-smi", "NVIDIA System Management Interface")
    
    if result and result.returncode == 0:
        print("✅ NVIDIA drivers are installed and working")
        return True
    else:
        print("❌ NVIDIA drivers not found or not working")
        return False

def check_cuda_installation():
    """Check CUDA installation."""
    print_header("CUDA Installation Check")
    
    # Check nvcc
    result = run_command("nvcc --version", "CUDA Compiler Version")
    
    if result and result.returncode == 0:
        print("✅ CUDA toolkit is installed")
        return True
    else:
        print("❌ CUDA toolkit not found")
        return False

def check_pytorch_installation():
    """Check PyTorch installation and CUDA support."""
    print_header("PyTorch Installation Check")
    
    # Check if PyTorch is installed
    try:
        import torch
        print(f"✅ PyTorch version: {torch.__version__}")
        
        # Check CUDA availability
        if torch.cuda.is_available():
            print("✅ CUDA is available in PyTorch")
            print(f"   CUDA version: {torch.version.cuda}")
            print(f"   Number of GPUs: {torch.cuda.device_count()}")
            
            for i in range(torch.cuda.device_count()):
                gpu_name = torch.cuda.get_device_name(i)
                gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
                print(f"   GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
            
            return True
        else:
            print("❌ CUDA is not available in PyTorch")
            print("   This could mean:")
            print("   - PyTorch was installed without CUDA support")
            print("   - CUDA version mismatch")
            print("   - GPU drivers not properly installed")
            return False
            
    except ImportError:
        print("❌ PyTorch is not installed")
        return False
    except Exception as e:
        print(f"❌ Error checking PyTorch: {e}")
        return False

def check_environment_variables():
    """Check relevant environment variables."""
    print_header("Environment Variables Check")
    
    env_vars = [
        'CUDA_VISIBLE_DEVICES',
        'CUDA_HOME',
        'CUDA_PATH',
        'PATH'
    ]
    
    for var in env_vars:
        value = os.environ.get(var, 'Not set')
        if var == 'PATH':
            # Check if CUDA is in PATH
            cuda_in_path = any('cuda' in path.lower() for path in value.split(os.pathsep))
            print(f"   {var}: {'✅ CUDA found in PATH' if cuda_in_path else '❌ CUDA not in PATH'}")
        else:
            print(f"   {var}: {value}")

def check_python_packages():
    """Check relevant Python packages."""
    print_header("Python Packages Check")
    
    packages = [
        'torch',
        'torchvision',
        'torchaudio',
        'numpy'
    ]
    
    for package in packages:
        try:
            module = __import__(package)
            version = getattr(module, '__version__', 'Unknown')
            print(f"✅ {package}: {version}")
        except ImportError:
            print(f"❌ {package}: Not installed")

def check_system_info():
    """Check system information."""
    print_header("System Information")
    
    # Check OS
    import platform
    print(f"   OS: {platform.system()} {platform.release()}")
    print(f"   Architecture: {platform.machine()}")
    print(f"   Python: {sys.version}")
    
    # Check if running in virtual environment
    venv = os.environ.get('VIRTUAL_ENV', None)
    if venv:
        print(f"   Virtual Environment: {venv}")
    else:
        print("   Virtual Environment: Not detected")

def provide_solutions():
    """Provide solutions for common issues."""
    print_header("Solutions for Common Issues")
    
    print("🔧 If NVIDIA drivers are not working:")
    print("   1. Download and install latest NVIDIA drivers from nvidia.com")
    print("   2. Restart your computer after installation")
    print("   3. Run 'nvidia-smi' to verify installation")
    
    print("\n🔧 If CUDA is not available in PyTorch:")
    print("   1. Uninstall current PyTorch: pip uninstall torch torchvision torchaudio")
    print("   2. Install PyTorch with CUDA support:")
    print("      pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
    print("   3. Verify installation: python -c 'import torch; print(torch.cuda.is_available())'")
    
    print("\n🔧 For RTX 4070 Ti specifically:")
    print("   1. Ensure you have NVIDIA driver version 535.23 or later")
    print("   2. Install CUDA 11.8 or 12.1")
    print("   3. Use PyTorch with CUDA 12.1 support")
    
    print("\n🔧 If running in a virtual environment:")
    print("   1. Ensure the virtual environment has PyTorch with CUDA support")
    print("   2. Activate the environment before running GPU scripts")
    print("   3. Check that all dependencies are installed in the environment")

def main():
    """Run all GPU diagnostics."""
    print("🚀 GPU Troubleshooting for Marker PDF Processing")
    print("This script will help diagnose why your RTX 4070 Ti isn't being detected.")
    
    # Run all checks
    nvidia_ok = check_nvidia_drivers()
    cuda_ok = check_cuda_installation()
    pytorch_ok = check_pytorch_installation()
    check_environment_variables()
    check_python_packages()
    check_system_info()
    
    # Summary
    print_header("Diagnostic Summary")
    
    if nvidia_ok and cuda_ok and pytorch_ok:
        print("✅ All checks passed! Your GPU should be working.")
        print("   Try running the GPU optimization script again:")
        print("   python scripts/optimize_marker_gpu.py")
    else:
        print("❌ Some issues detected. See solutions below.")
        provide_solutions()
    
    print("\n" + "=" * 60)
    print("🔧 For additional help:")
    print("   - Check NVIDIA driver compatibility with your GPU")
    print("   - Verify PyTorch CUDA installation")
    print("   - Ensure virtual environment has correct packages")
    print("=" * 60)

if __name__ == '__main__':
    main()











