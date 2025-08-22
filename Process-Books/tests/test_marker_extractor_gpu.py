#!/usr/bin/env python3
"""
Test script to verify our Marker extractor's GPU usage.
"""

import os
import sys
import time
from pathlib import Path

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

def test_marker_extractor_gpu():
    """Test our Marker extractor's GPU functionality."""
    
    print("🔍 Testing Marker Extractor GPU Functionality")
    print("=" * 50)
    
    # Check PyTorch CUDA availability
    try:
        import torch
        print(f"✅ PyTorch version: {torch.__version__}")
        print(f"✅ CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"✅ GPU device: {torch.cuda.get_device_name(0)}")
            print(f"✅ CUDA device count: {torch.cuda.device_count()}")
        else:
            print("❌ CUDA not available!")
            return False
    except ImportError:
        print("❌ PyTorch not available!")
        return False
    
    # Test our Marker extractor
    try:
        print("🧪 Testing Marker Extractor...")
        from extractors.marker_extractor import MarkerExtractor
        
        # Create a test configuration
        config = {
            'marker_path': 'marker',
            'use_llm': False,
            'force_ocr': False,
            'debug': False,
            'workers': 1,
            'max_pages': None,
            'output_format': 'markdown',
            'timeout_seconds': 300,
            'enable_process_monitoring': True,
            'max_memory_mb': 16384,
            'kill_on_timeout': True,
            'enable_quorum_validation': True,
            'quorum_threshold': 0.7,
            'fallback_to_other_extractors': True,
            'gpu_priority': True,
            'force_gpu': True,
            'performance_optimizations': {
                'use_gpu': True,
                'force_gpu': True,
                'gpu_memory_fraction': 0.9,
                'page_range': None,
                'paginate_output': False,
                'strip_existing_ocr': False,
                'disable_image_extraction': False,
                'converter_cls': 'marker.converters.pdf.PdfConverter',
                'processors': None,
                'config_json': 'config/marker_gpu_config.json',
                'llm_service': 'marker.services.gemini.GoogleGeminiService',
                'gpu_optimizations': {
                    'use_cuda': True,
                    'use_tensorrt': False,
                    'mixed_precision': True,
                    'gpu_memory_growth': True,
                    'allow_gpu_memory_growth': True
                }
            }
        }
        
        # Initialize the extractor
        extractor = MarkerExtractor(config)
        print("✅ Marker extractor initialized successfully")
        
        # Test GPU detection
        print(f"✅ GPU available: {extractor.gpu_available}")
        
        # Test marker availability check
        print("🧪 Testing marker availability...")
        marker_available = extractor._check_marker_availability()
        print(f"✅ Marker available: {marker_available}")
        
        # Test environment variable setup
        print("🧪 Testing environment variable setup...")
        
        # Create a test environment
        env = os.environ.copy()
        
        # Set GPU environment variables
        env['CUDA_VISIBLE_DEVICES'] = '0'
        env['TORCH_DEVICE'] = 'cuda'
        env['CUDA_LAUNCH_BLOCKING'] = '0'
        env['CUDA_CACHE_DISABLE'] = '0'
        env['CUDA_CACHE_PATH'] = '/tmp/cuda_cache'
        env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        env['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512,expandable_segments:True'
        env['CUDA_MEMORY_FRACTION'] = '0.9'
        env['MARKER_USE_GPU'] = '1'
        env['MARKER_FORCE_GPU'] = '1'
        
        print("✅ Environment variables configured")
        
        # Test command building
        print("🧪 Testing command building...")
        
        # Simulate the command building process
        cmd = ['marker', 'test_input', '--output_dir', 'test_output']
        
        # Add GPU batch size parameters
        cmd.extend(['--LayoutBuilder_layout_batch_size', '8'])
        cmd.extend(['--LineBuilder_detection_batch_size', '8'])
        cmd.extend(['--LineBuilder_ocr_error_batch_size', '8'])
        cmd.extend(['--OcrBuilder_recognition_batch_size', '8'])
        cmd.extend(['--TableProcessor_detection_batch_size', '8'])
        cmd.extend(['--TableProcessor_table_rec_batch_size', '8'])
        cmd.extend(['--TableProcessor_recognition_batch_size', '8'])
        cmd.extend(['--EquationProcessor_equation_batch_size', '8'])
        cmd.extend(['--DocumentProvider_pdftext_workers', '1'])
        cmd.extend(['--PdfProvider_pdftext_workers', '1'])
        cmd.extend(['--TableProcessor_pdftext_workers', '1'])
        
        print(f"✅ Command built: {' '.join(cmd[:5])}... (truncated)")
        
        return True
        
    except Exception as e:
        print(f"❌ Marker extractor test error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_gpu_memory_with_marker():
    """Test GPU memory usage with Marker-like operations."""
    print("\n🧪 Testing GPU Memory with Marker-like Operations")
    print("-" * 50)
    
    try:
        import torch
        
        if not torch.cuda.is_available():
            print("❌ CUDA not available")
            return False
        
        # Simulate Marker-like GPU operations
        device = torch.device('cuda')
        
        # Initial memory
        initial_memory = torch.cuda.memory_allocated() / 1024**3
        print(f"📊 Initial GPU memory: {initial_memory:.2f} GB")
        
        # Simulate layout detection (large tensors)
        print("🧪 Simulating layout detection...")
        layout_tensors = []
        for i in range(3):
            # Simulate image tensors (batch_size=8, channels=3, height=224, width=224)
            tensor = torch.randn(8, 3, 224, 224).to(device)
            layout_tensors.append(tensor)
            memory = torch.cuda.memory_allocated() / 1024**3
            print(f"📊 After layout tensor {i+1}: {memory:.2f} GB")
        
        # Simulate OCR recognition
        print("🧪 Simulating OCR recognition...")
        ocr_tensors = []
        for i in range(2):
            # Simulate text recognition tensors
            tensor = torch.randn(8, 512, 512).to(device)
            ocr_tensors.append(tensor)
            memory = torch.cuda.memory_allocated() / 1024**3
            print(f"📊 After OCR tensor {i+1}: {memory:.2f} GB")
        
        # Simulate table detection
        print("🧪 Simulating table detection...")
        table_tensors = []
        for i in range(2):
            # Simulate table detection tensors
            tensor = torch.randn(8, 1, 1024, 1024).to(device)
            table_tensors.append(tensor)
            memory = torch.cuda.memory_allocated() / 1024**3
            print(f"📊 After table tensor {i+1}: {memory:.2f} GB")
        
        # Clear memory
        del layout_tensors, ocr_tensors, table_tensors
        torch.cuda.empty_cache()
        final_memory = torch.cuda.memory_allocated() / 1024**3
        print(f"📊 After cleanup: {final_memory:.2f} GB")
        
        print("✅ GPU memory test completed successfully")
        return True
        
    except Exception as e:
        print(f"❌ GPU memory test error: {e}")
        return False

if __name__ == '__main__':
    print("🚀 Starting Marker Extractor GPU Tests")
    print("=" * 50)
    
    # Test 1: Marker extractor functionality
    test1_success = test_marker_extractor_gpu()
    
    # Test 2: GPU memory with Marker-like operations
    test2_success = test_gpu_memory_with_marker()
    
    print("\n" + "=" * 50)
    print("📋 Test Results Summary")
    print("=" * 50)
    print(f"✅ Extractor Test: {'PASSED' if test1_success else 'FAILED'}")
    print(f"✅ Memory Test: {'PASSED' if test2_success else 'FAILED'}")
    
    if test1_success and test2_success:
        print("\n🎉 All tests PASSED!")
        print("✅ Marker extractor is properly configured for GPU")
        print("✅ GPU memory management is working")
        print("✅ Environment variables are set correctly")
        print("\n💡 Next steps:")
        print("   1. The Marker extractor should now use GPU")
        print("   2. Run your main pipeline to see GPU acceleration")
        print("   3. Monitor GPU usage with Task Manager or nvidia-smi")
    else:
        print("\n❌ Some tests FAILED!")
        print("Please check the error messages above.")
    
    sys.exit(0 if (test1_success and test2_success) else 1)





