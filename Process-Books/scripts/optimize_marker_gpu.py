#!/usr/bin/env python3
"""
GPU optimization script for Marker PDF processing.
Detects available GPUs and optimizes settings for maximum performance.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def detect_gpu():
    """Detect available GPU and return optimization settings."""
    gpu_info = {
        'available': False,
        'name': None,
        'memory_gb': 0,
        'cuda_version': None,
        'optimization_level': 'cpu'
    }
    
    try:
        import torch
        if torch.cuda.is_available():
            gpu_info['available'] = True
            gpu_info['name'] = torch.cuda.get_device_name(0)
            gpu_info['memory_gb'] = torch.cuda.get_device_properties(0).total_memory / 1024**3
            gpu_info['cuda_version'] = torch.version.cuda
            
            # Determine optimization level based on GPU memory
            if gpu_info['memory_gb'] >= 16:
                gpu_info['optimization_level'] = 'high'
            elif gpu_info['memory_gb'] >= 8:
                gpu_info['optimization_level'] = 'medium'
            else:
                gpu_info['optimization_level'] = 'low'
                
            logger.info(f"GPU detected: {gpu_info['name']}")
            logger.info(f"GPU memory: {gpu_info['memory_gb']:.1f} GB")
            logger.info(f"CUDA version: {gpu_info['cuda_version']}")
            
        else:
            logger.warning("No CUDA-capable GPU detected")
            
    except ImportError:
        logger.warning("PyTorch not available - cannot detect GPU")
    except Exception as e:
        logger.error(f"Error detecting GPU: {e}")
    
    return gpu_info


def get_optimized_config(gpu_info, config_type='balanced'):
    """Generate optimized configuration based on GPU info."""
    
    base_config = {
        "input_dir": "data/raw",
        "output_dir": "data/processed",
        "metadata_dir": "data/metadata",
        "suppress_pytorch_warnings": True,
        "use_quorum_for_pdfs": False,
        "extractors": {
            "marker": {
                "marker_path": "auto",
                "use_llm": False,
                "force_ocr": False,
                "debug": False,
                "workers": 1,
                "max_pages": None,
                "output_format": "markdown",
                "timeout_seconds": 3600,
                "enable_process_monitoring": True,
                "max_memory_mb": 4096,
                "kill_on_timeout": True,
                "enable_quorum_validation": False,
                "quorum_threshold": 0.7,
                "fallback_to_other_extractors": True,
                "performance_optimizations": {
                    "use_gpu": gpu_info['available'],
                    "page_range": None,
                    "paginate_output": False,
                    "strip_existing_ocr": False,
                    "disable_image_extraction": True,
                    "converter_cls": "marker.converters.pdf.PdfConverter",
                    "processors": None,
                    "config_json": None,
                    "llm_service": "marker.services.gemini.GoogleGeminiService"
                }
            }
        }
    }
    
    # Adjust settings based on GPU optimization level
    if gpu_info['available']:
        if gpu_info['optimization_level'] == 'high':
            # High-end GPU optimization
            base_config['max_workers'] = 1
            base_config['batch_size'] = 5
            base_config['extractors']['marker']['max_memory_mb'] = int(gpu_info['memory_gb'] * 1024 * 0.8)  # 80% of GPU memory
            base_config['extractors']['marker']['timeout_seconds'] = 7200  # 2 hours
            base_config['extractors']['marker']['performance_optimizations']['use_llm'] = True
            
        elif gpu_info['optimization_level'] == 'medium':
            # Medium GPU optimization
            base_config['max_workers'] = 1
            base_config['batch_size'] = 3
            base_config['extractors']['marker']['max_memory_mb'] = int(gpu_info['memory_gb'] * 1024 * 0.7)  # 70% of GPU memory
            base_config['extractors']['marker']['timeout_seconds'] = 5400  # 1.5 hours
            
        else:  # low
            # Low-end GPU optimization
            base_config['max_workers'] = 1
            base_config['batch_size'] = 2
            base_config['extractors']['marker']['max_memory_mb'] = int(gpu_info['memory_gb'] * 1024 * 0.6)  # 60% of GPU memory
            base_config['extractors']['marker']['timeout_seconds'] = 3600  # 1 hour
            base_config['extractors']['marker']['performance_optimizations']['disable_image_extraction'] = True
    else:
        # CPU-only optimization
        base_config['max_workers'] = 2
        base_config['batch_size'] = 3
        base_config['extractors']['marker']['max_memory_mb'] = 4096
        base_config['extractors']['marker']['timeout_seconds'] = 1800  # 30 minutes
        base_config['extractors']['marker']['performance_optimizations']['use_gpu'] = False
    
    # Apply config type specific settings
    if config_type == 'fast':
        base_config['extractors']['marker']['max_pages'] = 50
        base_config['extractors']['marker']['timeout_seconds'] = 1800
        base_config['extractors']['marker']['performance_optimizations']['page_range'] = "0-49"
        
    elif config_type == 'test':
        base_config['max_workers'] = 1
        base_config['batch_size'] = 1
        base_config['extractors']['marker']['max_pages'] = 5
        base_config['extractors']['marker']['timeout_seconds'] = 300
        base_config['extractors']['marker']['debug'] = True
        base_config['extractors']['marker']['performance_optimizations']['page_range'] = "0-4"
        
    elif config_type == 'production':
        base_config['extractors']['marker']['use_llm'] = True
        base_config['extractors']['marker']['timeout_seconds'] = 7200
        if gpu_info['available']:
            base_config['extractors']['marker']['max_memory_mb'] = int(gpu_info['memory_gb'] * 1024 * 0.9)
    
    return base_config


def save_config(config, output_path):
    """Save configuration to file."""
    try:
        with open(output_path, 'w') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        logger.info(f"Configuration saved to: {output_path}")
        return True
    except Exception as e:
        logger.error(f"Error saving configuration: {e}")
        return False


def print_optimization_summary(gpu_info, config=None):
    """Print optimization summary."""
    print("\n" + "=" * 60)
    print("Marker GPU Optimization Summary")
    print("=" * 60)
    
    if gpu_info['available']:
        print(f"✅ GPU: {gpu_info['name']}")
        print(f"✅ Memory: {gpu_info['memory_gb']:.1f} GB")
        print(f"✅ CUDA: {gpu_info['cuda_version']}")
        print(f"✅ Optimization Level: {gpu_info['optimization_level']}")
    else:
        print("⚠️  No GPU detected - using CPU optimization")
    
    if config:
        print(f"\n📊 Performance Settings:")
        print(f"   Max Workers: {config.get('max_workers', 'N/A')}")
        print(f"   Batch Size: {config.get('batch_size', 'N/A')}")
        
        if 'extractors' in config and 'marker' in config['extractors']:
            marker_config = config['extractors']['marker']
            print(f"   Memory Limit: {marker_config.get('max_memory_mb', 'N/A')} MB")
            print(f"   Timeout: {marker_config.get('timeout_seconds', 'N/A')} seconds")
            
            perf_opts = marker_config.get('performance_optimizations', {})
            print(f"   GPU Enabled: {perf_opts.get('use_gpu', 'N/A')}")
            print(f"   LLM Enabled: {marker_config.get('use_llm', 'N/A')}")
            
            if perf_opts.get('page_range'):
                print(f"   Page Range: {perf_opts['page_range']}")
    
    print("\n🚀 Expected Performance:")
    if gpu_info['available']:
        if gpu_info['optimization_level'] == 'high':
            print("   High-end GPU: 8-15x faster than CPU")
        elif gpu_info['optimization_level'] == 'medium':
            print("   Medium GPU: 4-8x faster than CPU")
        else:
            print("   Low-end GPU: 2-4x faster than CPU")
    else:
        print("   CPU-only: Standard performance")


def main():
    parser = argparse.ArgumentParser(description='Optimize Marker settings for GPU acceleration')
    parser.add_argument('--type', choices=['balanced', 'fast', 'test', 'production'], 
                       default='balanced', help='Configuration type')
    parser.add_argument('--output', type=Path, default='config/marker_gpu_optimized.json',
                       help='Output configuration file path')
    parser.add_argument('--detect-only', action='store_true', 
                       help='Only detect GPU and print info, don\'t generate config')
    
    args = parser.parse_args()
    
    print("🔍 Detecting GPU capabilities...")
    gpu_info = detect_gpu()
    
    if args.detect_only:
        print_optimization_summary(gpu_info, {})
        return
    
    print(f"⚙️  Generating {args.type} configuration...")
    config = get_optimized_config(gpu_info, args.type)
    
    # Ensure output directory exists
    args.output.parent.mkdir(parents=True, exist_ok=True)
    
    # Save configuration
    if save_config(config, args.output):
        print_optimization_summary(gpu_info, config)
        
        print(f"\n📝 Usage:")
        print(f"   python src/main.py --config {args.output}")
        print(f"   python scripts/manage_marker_processes.py --monitor")
        
        if gpu_info['available']:
            print(f"\n💡 Tips for GPU optimization:")
            print(f"   - Close other GPU applications")
            print(f"   - Monitor GPU temperature")
            print(f"   - Use --page_range for large documents")
            print(f"   - Enable --use_llm for highest quality")
    else:
        print("❌ Failed to save configuration")
        return 1
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
