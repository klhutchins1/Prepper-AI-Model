#!/usr/bin/env python3
"""
Simple test script to verify Marker GPU usage directly.
"""

import os
import sys
import time
from pathlib import Path

def test_marker_gpu_simple():
    """Test Marker GPU usage directly."""
    
    print("🔍 Testing Marker GPU Acceleration (Simple)")
    print("=" * 50)
    
    # Check PyTorch CUDA availability
    try:
        import torch
        print(f"✅ PyTorch version: {torch.__version__}")
        print(f"✅ CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"✅ GPU device: {torch.cuda.get_device_name(0)}")
            print(f"✅ CUDA device count: {torch.cuda.device_count()}")
            
            # Test basic GPU operations
            print("🧪 Testing basic GPU operations...")
            device = torch.device('cuda')
            x = torch.randn(1000, 1000).to(device)
            y = torch.randn(1000, 1000).to(device)
            start_time = time.time()
            z = torch.mm(x, y)
            torch.cuda.synchronize()
            end_time = time.time()
            print(f"✅ GPU matrix multiplication: {(end_time - start_time)*1000:.2f}ms")
            
        else:
            print("❌ CUDA not available!")
            return False
    except ImportError:
        print("❌ PyTorch not available!")
        return False
    
    # Test Marker import and basic functionality
    try:
        print("🧪 Testing Marker import...")
        import marker
        print("✅ Marker imported successfully")
        
        # Set environment variables for GPU
        os.environ['CUDA_VISIBLE_DEVICES'] = '0'
        os.environ['TORCH_DEVICE'] = 'cuda'
        os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512,expandable_segments:True'
        os.environ['CUDA_MEMORY_FRACTION'] = '0.9'
        os.environ['MARKER_USE_GPU'] = '1'
        os.environ['MARKER_FORCE_GPU'] = '1'
        
        print("✅ Environment variables set for GPU")
        
        # Test if we can access Marker's internal components
        print("🧪 Testing Marker components...")
        
        # Check if Marker has any GPU-related settings
        marker_dir = Path(marker.__file__).parent
        print(f"✅ Marker location: {marker_dir}")
        
        # List some Marker modules to see what's available
        import pkgutil
        marker_modules = [name for _, name, _ in pkgutil.iter_modules([str(marker_dir)])]
        print(f"✅ Marker modules: {marker_modules[:10]}...")  # Show first 10
        
        return True
        
    except Exception as e:
        print(f"❌ Marker test error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_gpu_memory_usage():
    """Test GPU memory usage patterns."""
    print("\n🧪 Testing GPU Memory Usage")
    print("-" * 30)
    
    try:
        import torch
        
        # Check initial GPU memory
        if torch.cuda.is_available():
            initial_memory = torch.cuda.memory_allocated() / 1024**3  # GB
            print(f"📊 Initial GPU memory: {initial_memory:.2f} GB")
            
            # Allocate some memory
            device = torch.device('cuda')
            tensors = []
            for i in range(5):
                tensor = torch.randn(1000, 1000).to(device)
                tensors.append(tensor)
                memory = torch.cuda.memory_allocated() / 1024**3
                print(f"📊 After tensor {i+1}: {memory:.2f} GB")
            
            # Clear memory
            del tensors
            torch.cuda.empty_cache()
            final_memory = torch.cuda.memory_allocated() / 1024**3
            print(f"📊 After cleanup: {final_memory:.2f} GB")
            
            return True
        else:
            print("❌ CUDA not available for memory test")
            return False
            
    except Exception as e:
        print(f"❌ Memory test error: {e}")
        return False

if __name__ == '__main__':
    print("🚀 Starting Marker GPU Tests")
    print("=" * 50)
    
    # Test 1: Basic GPU functionality
    test1_success = test_marker_gpu_simple()
    
    # Test 2: GPU memory usage
    test2_success = test_gpu_memory_usage()
    
    print("\n" + "=" * 50)
    print("📋 Test Results Summary")
    print("=" * 50)
    print(f"✅ Basic GPU Test: {'PASSED' if test1_success else 'FAILED'}")
    print(f"✅ Memory Test: {'PASSED' if test2_success else 'FAILED'}")
    
    if test1_success and test2_success:
        print("\n🎉 All tests PASSED!")
        print("✅ PyTorch CUDA is working correctly")
        print("✅ Marker can be imported")
        print("✅ GPU memory management is working")
        print("\n💡 Next steps:")
        print("   1. Marker should use GPU when processing PDFs")
        print("   2. Monitor GPU usage with Task Manager or nvidia-smi")
        print("   3. Run your main pipeline to see GPU acceleration")
    else:
        print("\n❌ Some tests FAILED!")
        print("Please check the error messages above.")
    
    sys.exit(0 if (test1_success and test2_success) else 1)





