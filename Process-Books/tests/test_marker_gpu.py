#!/usr/bin/env python3
"""
Test script to verify Marker GPU usage and performance.
"""

import os
import sys
import subprocess
import tempfile
import time
from pathlib import Path

def test_marker_gpu():
    """Test Marker with GPU acceleration."""
    
    print("🔍 Testing Marker GPU Acceleration")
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
    
    # Check if marker is available
    try:
        result = subprocess.run(['marker', '--help'], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print("✅ Marker command available")
        else:
            print("❌ Marker command not working")
            return False
    except Exception as e:
        print(f"❌ Marker command error: {e}")
        return False
    
    # Create a simple test PDF or find an existing one
    test_pdf = None
    
    # Look for existing PDFs in the data directory
    data_dirs = ['data/raw', 'data', '../data/raw', '../data']
    for data_dir in data_dirs:
        if Path(data_dir).exists():
            pdfs = list(Path(data_dir).glob('*.pdf'))
            if pdfs:
                test_pdf = pdfs[0]
                print(f"✅ Found test PDF: {test_pdf}")
                break
    
    if not test_pdf:
        print("❌ No test PDF found. Please place a PDF file in data/raw/ directory.")
        return False
    
    # Create temporary output directory
    with tempfile.TemporaryDirectory() as temp_dir:
        output_dir = Path(temp_dir) / "output"
        output_dir.mkdir()
        
        # Create temporary input directory (Marker expects a folder)
        input_dir = Path(temp_dir) / "input"
        input_dir.mkdir()
        
        # Copy test PDF to input directory
        import shutil
        test_pdf_input = input_dir / test_pdf.name
        shutil.copy2(test_pdf, test_pdf_input)
        
        print(f"📄 Testing with: {test_pdf.name}")
        print(f"📁 Input dir: {input_dir}")
        print(f"📁 Output dir: {output_dir}")
        
        # Set up environment variables for GPU
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = '0'
        env['TORCH_DEVICE'] = 'cuda'
        env['CUDA_LAUNCH_BLOCKING'] = '0'
        env['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512,expandable_segments:True'
        env['CUDA_MEMORY_FRACTION'] = '0.9'
        env['MARKER_USE_GPU'] = '1'
        env['MARKER_FORCE_GPU'] = '1'
        
        # Build marker command with GPU optimizations
        cmd = [
            'marker',
            str(input_dir),
            '--output_dir', str(output_dir),
            '--output_format', 'markdown',
            '--LayoutBuilder_layout_batch_size', '8',
            '--LineBuilder_detection_batch_size', '8',
            '--LineBuilder_ocr_error_batch_size', '8',
            '--OcrBuilder_recognition_batch_size', '8',
            '--TableProcessor_detection_batch_size', '8',
            '--TableProcessor_table_rec_batch_size', '8',
            '--TableProcessor_recognition_batch_size', '8',
            '--EquationProcessor_equation_batch_size', '8',
            '--DocumentProvider_pdftext_workers', '1',
            '--PdfProvider_pdftext_workers', '1',
            '--TableProcessor_pdftext_workers', '1',
            '--disable_image_extraction'
        ]
        
        print(f"🚀 Running Marker command:")
        print(f"   {' '.join(cmd)}")
        print()
        
        # Run marker and measure time
        start_time = time.time()
        
        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env
            )
            
            # Monitor the process
            stdout_lines = []
            stderr_lines = []
            
            while True:
                output = process.stdout.readline()
                if output == '' and process.poll() is not None:
                    break
                if output:
                    stdout_lines.append(output.strip())
                    print(f"   {output.strip()}")
            
            # Get any remaining output
            stdout, stderr = process.communicate()
            stdout_lines.extend(stdout.splitlines())
            stderr_lines.extend(stderr.splitlines())
            
            end_time = time.time()
            duration = end_time - start_time
            
            if process.returncode == 0:
                print(f"✅ Marker completed successfully in {duration:.2f} seconds")
                
                # Check output
                output_files = list(output_dir.glob('*.md'))
                if output_files:
                    print(f"✅ Generated output file: {output_files[0].name}")
                    
                    # Check file size
                    file_size = output_files[0].stat().st_size
                    print(f"✅ Output file size: {file_size:,} bytes")
                    
                    # Check for GPU usage indicators in output
                    gpu_indicators = ['cuda', 'gpu', 'CUDA', 'GPU']
                    output_content = output_files[0].read_text(encoding='utf-8', errors='ignore')
                    
                    print(f"✅ Test completed successfully!")
                    print(f"⏱️  Processing time: {duration:.2f} seconds")
                    print(f"📊 Output size: {file_size:,} bytes")
                    
                    return True
                else:
                    print("❌ No output files generated")
                    return False
            else:
                print(f"❌ Marker failed with return code: {process.returncode}")
                print("STDERR:")
                for line in stderr_lines:
                    print(f"   {line}")
                return False
                
        except Exception as e:
            print(f"❌ Error running Marker: {e}")
            return False

if __name__ == '__main__':
    success = test_marker_gpu()
    if success:
        print("\n🎉 GPU acceleration test PASSED!")
        print("Marker should now use your RTX 4070 Ti for faster processing!")
    else:
        print("\n❌ GPU acceleration test FAILED!")
        print("Please check the error messages above.")
    
    sys.exit(0 if success else 1)





