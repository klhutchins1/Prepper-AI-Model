"""
Marker PDF extractor for high-quality PDF text extraction.
Integrates with the existing quorum system for accuracy validation.
"""

import subprocess
import json
import tempfile
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import logging
import os
import sys
import signal
import threading
import time
import psutil

from .base_extractor import BaseExtractor

# Import exit manager for process registration
try:
    from ..exit_manager import exit_manager
except ImportError:
    # Fallback for direct execution
    try:
        from exit_manager import exit_manager
    except ImportError:
        exit_manager = None

logger = logging.getLogger(__name__)


class MarkerExtractor(BaseExtractor):
    """High-quality PDF extractor using Marker library."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.supported_extensions = ['.pdf']
        
        # Marker-specific configuration
        # Use absolute path to marker executable
        import os
        # Handle "auto" path configuration
        if self.config.get('marker_path') == 'auto':
            # Get the project root directory (two levels up from src/extractors/)
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
            marker_path = os.path.join(project_root, 'venv', 'Scripts', 'marker.exe')
            # Verify the path exists
            if not os.path.exists(marker_path):
                # Try alternative path from current working directory
                marker_path = os.path.join(os.getcwd(), '..', 'venv', 'Scripts', 'marker.exe')
                marker_path = os.path.abspath(marker_path)
            self.config['marker_path'] = marker_path
        else:
            # Use the provided path or default
            self.config.setdefault('marker_path', 'marker')
        self.config.setdefault('use_llm', False)
        self.config.setdefault('force_ocr', False)
        self.config.setdefault('debug', False)
        self.config.setdefault('workers', 1)
        self.config.setdefault('max_pages', None)
        self.config.setdefault('output_format', 'markdown')
        
        # Enhanced timeout and process management
        self.config.setdefault('timeout_seconds', 1800)  # 30 minutes default
        self.config.setdefault('enable_process_monitoring', True)
        self.config.setdefault('max_memory_mb', 4096)  # 4GB memory limit
        self.config.setdefault('kill_on_timeout', True)
        
        # Performance optimizations with GPU prioritization
        self.config.setdefault('performance_optimizations', {
            'use_gpu': True,
            'force_gpu': True,
            'gpu_memory_fraction': 0.9,
            'page_range': None,
            'paginate_output': False,
            'strip_existing_ocr': False,
            'disable_image_extraction': False,
            'converter_cls': 'marker.converters.pdf.PdfConverter',
            'processors': None,
            'config_json': 'config/marker_gpu_config.json',  # Use our custom GPU config
            'llm_service': 'marker.services.gemini.GoogleGeminiService',
            'gpu_optimizations': {
                'use_cuda': True,
                'use_tensorrt': False,
                'mixed_precision': True,
                'gpu_memory_growth': True,
                'allow_gpu_memory_growth': True
            }
        })
        
        # GPU detection and configuration
        self.gpu_available = self._detect_gpu_availability()
        if self.gpu_available:
            logger.info("[SUCCESS] GPU detected - Marker will use GPU acceleration")
        else:
            logger.warning("[WARNING] No GPU detected - Marker will use CPU fallback")
        
        # Quorum integration settings
        self.config.setdefault('enable_quorum_validation', True)
        self.config.setdefault('quorum_threshold', 0.7)
        
        # Process tracking
        self.current_process = None
        self.process_monitor_thread = None
        self.shutdown_event = threading.Event()
    
    def _detect_gpu_availability(self) -> bool:
        """Detect if GPU is available for Marker."""
        try:
            # Try to import torch and check CUDA
            import torch
            if torch.cuda.is_available():
                gpu_count = torch.cuda.device_count()
                gpu_name = torch.cuda.get_device_name(0) if gpu_count > 0 else "Unknown"
                logger.info(f"[GPU_DETECTED] {gpu_count} GPU(s) available: {gpu_name}")
                return True
        except ImportError:
            pass
        
        try:
            # Try to check CUDA via nvidia-smi
            result = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader,nounits'], 
                                  capture_output=True, text=True, timeout=5)
            if result.returncode == 0 and result.stdout.strip():
                gpu_name = result.stdout.strip()
                logger.info(f"[GPU_DETECTED] NVIDIA GPU detected: {gpu_name}")
                return True
        except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
            pass
        
        return False

    def _check_marker_availability(self) -> bool:
        """Check if Marker is available and working."""
        try:
            result = subprocess.run(
                [self.config['marker_path'], '--help'],
                capture_output=True,
                text=True,
                timeout=60
            )
            return result.returncode == 0
        except Exception as e:
            logger.warning(f"Marker availability check failed: {e}")
            return False

    def can_extract(self, file_path: Path) -> bool:
        """Check if this extractor can handle the given PDF file."""
        if not self.validate_file(file_path):
            return False
        
        if file_path.suffix.lower() not in self.supported_extensions:
            return False
        
        # Check if marker is available
        return self._check_marker_availability()
    
    def extract_text(self, file_path: Path) -> str:
        """Extract text from PDF using Marker."""
        if not self._check_marker_availability():
            logger.warning("Marker not available, using fallback extraction")
            return self._fallback_extraction(file_path)
        
        try:
            # Create temporary output directory
            with tempfile.TemporaryDirectory() as temp_output_dir:
                output_dir = Path(temp_output_dir)
                
                # Run Marker extraction
                result = self._run_marker_extraction(file_path, output_dir)
                
                if result['success']:
                    # Read the extracted content
                    text = self._read_marker_output(output_dir, file_path)
                    if text:
                        return text
                    else:
                        logger.warning("Marker extraction succeeded but no text found")
                        return self._fallback_extraction(file_path)
                else:
                    logger.error(f"Marker extraction failed: {result.get('error', 'Unknown error')}")
                    return self._fallback_extraction(file_path)
                    
        except Exception as e:
            logger.error(f"Marker extraction error: {e}")
            return self._fallback_extraction(file_path)
    
    def _run_marker_extraction(self, file_path: Path, output_dir: Path) -> Dict[str, Any]:
        """Run Marker extraction command with enhanced timeout and process management."""
        temp_input_dir = None
        process = None
        
        try:
            # Build marker command
            # Marker expects a folder, so we need to create a temporary folder with the PDF
            import tempfile
            import shutil
            
            # Create a temporary directory and copy the PDF there
            # Use a regular temporary directory that won't be auto-deleted
            temp_input_dir = tempfile.mkdtemp()
            temp_input_path = Path(temp_input_dir) / file_path.name
            shutil.copy2(file_path, temp_input_path)
            
            cmd = [
                self.config['marker_path'],
                str(temp_input_dir),
                '--output_dir', str(output_dir)
            ]
            
            # Add performance optimization flags
            perf_opts = self.config.get('performance_optimizations', {})
            
            # Prepare environment variables for GPU acceleration
            env = os.environ.copy()
            
            # GPU acceleration with enhanced configuration
            if perf_opts.get('use_gpu', True) and self.gpu_available:
                # Force GPU usage with environment variables
                env['CUDA_VISIBLE_DEVICES'] = '0'  # Use first GPU
                env['TORCH_DEVICE'] = 'cuda'
                env['CUDA_LAUNCH_BLOCKING'] = '0'  # Non-blocking CUDA operations
                env['CUDA_CACHE_DISABLE'] = '0'  # Enable CUDA cache
                env['CUDA_CACHE_PATH'] = '/tmp/cuda_cache'  # Set cache path
                env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
                
                # Force PyTorch to use GPU with optimized memory allocation
                env['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512,expandable_segments:True'
                env['CUDA_MEMORY_FRACTION'] = str(perf_opts.get('gpu_memory_fraction', 0.9))
                
                # GPU optimizations
                gpu_opts = perf_opts.get('gpu_optimizations', {})
                if gpu_opts.get('mixed_precision', True):
                    env['TORCH_AMP_ENABLED'] = '1'
                
                # Force Marker to use GPU via environment variables
                env['MARKER_USE_GPU'] = '1'
                env['MARKER_FORCE_GPU'] = '1'
                env['MARKER_GPU_DEVICE'] = '0'
                
                # Set PyTorch to use CUDA
                env['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512'
                env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
                
                logger.info("[GPU_MODE] Marker configured for GPU acceleration with optimizations")
            else:
                logger.info("[CPU_MODE] Marker configured for CPU processing")
            
            # Page range optimization
            if perf_opts.get('page_range'):
                cmd.extend(['--page_range', str(perf_opts['page_range'])])
            
            # Output format
            if self.config.get('output_format'):
                cmd.extend(['--output_format', self.config['output_format']])
            
            # Paginate output
            if perf_opts.get('paginate_output', False):
                cmd.append('--paginate_output')
            
            # LLM enhancement
            if self.config.get('use_llm', False):
                cmd.append('--use_llm')
                if perf_opts.get('llm_service'):
                    cmd.extend(['--llm_service', perf_opts['llm_service']])
            
            # OCR optimization
            if self.config.get('force_ocr', False):
                cmd.append('--force_ocr')
            
            # Strip existing OCR
            if perf_opts.get('strip_existing_ocr', False):
                cmd.append('--strip_existing_ocr')
            
            # Disable image extraction for performance (if configured)
            if perf_opts.get('disable_image_extraction', False):
                cmd.append('--disable_image_extraction')
            
            # Converter class
            if perf_opts.get('converter_cls'):
                cmd.extend(['--converter_cls', perf_opts['converter_cls']])
            
            # Custom processors
            if perf_opts.get('processors'):
                cmd.extend(['--processors', perf_opts['processors']])
            
            # Config JSON
            if perf_opts.get('config_json'):
                cmd.extend(['--config_json', perf_opts['config_json']])
            
            # Add explicit batch size parameters for GPU optimization
            if perf_opts.get('use_gpu', True) and self.gpu_available:
                # Force batch sizes for GPU utilization
                cmd.extend(['--LayoutBuilder_layout_batch_size', '8'])
                cmd.extend(['--LineBuilder_detection_batch_size', '8'])
                cmd.extend(['--LineBuilder_ocr_error_batch_size', '8'])
                cmd.extend(['--OcrBuilder_recognition_batch_size', '8'])
                cmd.extend(['--TableProcessor_detection_batch_size', '8'])
                cmd.extend(['--TableProcessor_table_rec_batch_size', '8'])
                cmd.extend(['--TableProcessor_recognition_batch_size', '8'])
                cmd.extend(['--EquationProcessor_equation_batch_size', '8'])
                
                # Reduce workers to avoid CPU bottlenecks
                cmd.extend(['--DocumentProvider_pdftext_workers', '1'])
                cmd.extend(['--PdfProvider_pdftext_workers', '1'])
                cmd.extend(['--TableProcessor_pdftext_workers', '1'])
                
                logger.info("[GPU_BATCH_SIZES] Added explicit batch sizes for GPU optimization")
            
            # Debug mode
            if self.config.get('debug', False):
                cmd.append('--debug')
            
            # Workers (keep single worker for GPU optimization)
            if self.config.get('workers', 1) > 1 and not perf_opts.get('use_gpu', True):
                cmd.extend(['--workers', str(self.config['workers'])])
            
            # Note: Marker doesn't have --max_files flag
            # Page limits are handled internally by Marker
            
            logger.info(f"Running Marker command: {' '.join(cmd)}")
            logger.info(f"Timeout set to {self.config['timeout_seconds']} seconds")
            
            # Start process with enhanced monitoring and environment variables
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding='utf-8',
                errors='replace',
                env=env  # Pass the environment variables to the subprocess
            )
            
            self.current_process = process
            
            # Register with exit manager for cleanup
            if exit_manager:
                exit_manager.register_subprocess(process)
            
            # Start process monitoring if enabled
            if self.config.get('enable_process_monitoring', True):
                self._start_process_monitoring(process, file_path)
            
            # Wait for completion with timeout
            try:
                stdout, stderr = process.communicate(timeout=self.config['timeout_seconds'])
                
                if process.returncode == 0:
                    logger.info("[SUCCESS] Marker extraction completed successfully")
                    return {
                        'success': True,
                        'output': stdout,
                        'output_dir': output_dir
                    }
                else:
                    logger.error(f"[ERROR] Marker extraction failed: {stderr}")
                    return {
                        'success': False,
                        'error': stderr,
                        'output': stdout
                    }
                    
            except subprocess.TimeoutExpired:
                error_msg = f"Marker extraction timed out after {self.config['timeout_seconds']} seconds"
                logger.error(f"[ERROR] {error_msg}")
                
                # Kill the process if configured
                if self.config.get('kill_on_timeout', True):
                    self._kill_process_tree(process)
                
                return {'success': False, 'error': error_msg}
                
        except Exception as e:
            error_msg = f"Marker extraction error: {str(e)}"
            logger.error(f"[ERROR] {error_msg}")
            return {'success': False, 'error': error_msg}
            
        finally:
            # Clean up
            if self.current_process and exit_manager:
                exit_manager.unregister_subprocess(self.current_process)
            self.current_process = None
            if self.process_monitor_thread and self.process_monitor_thread.is_alive():
                self.shutdown_event.set()
                self.process_monitor_thread.join(timeout=5)
            
            # Clean up temporary directory
            if temp_input_dir:
                try:
                    shutil.rmtree(temp_input_dir)
                except Exception as e:
                    logger.warning(f"Failed to clean up temporary directory {temp_input_dir}: {e}")

    def _start_process_monitoring(self, process: subprocess.Popen, file_path: Path):
        """Start monitoring the Marker process for resource usage and potential issues."""
        def monitor_process():
            start_time = time.time()
            max_memory = self.config.get('max_memory_mb', 4096)
            
            while process.poll() is None and not self.shutdown_event.is_set():
                try:
                    # Check memory usage
                    if hasattr(process, 'pid') and process.pid:
                        try:
                            proc = psutil.Process(process.pid)
                            memory_mb = proc.memory_info().rss / 1024 / 1024
                            
                            if memory_mb > max_memory:
                                logger.warning(f"Marker process exceeded memory limit ({memory_mb:.1f}MB > {max_memory}MB)")
                                if self.config.get('kill_on_timeout', True):
                                    logger.warning("Killing Marker process due to memory limit")
                                    self._kill_process_tree(process)
                                    break
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            pass
                    
                    # Log progress every 30 seconds
                    elapsed = time.time() - start_time
                    if elapsed > 30 and int(elapsed) % 30 == 0:
                        logger.info(f"Marker processing {file_path.name} - elapsed: {elapsed:.0f}s")
                    
                    time.sleep(5)  # Check every 5 seconds
                    
                except Exception as e:
                    logger.debug(f"Process monitoring error: {e}")
                    break
        
        self.process_monitor_thread = threading.Thread(target=monitor_process, daemon=True)
        self.process_monitor_thread.start()

    def _kill_process_tree(self, process: subprocess.Popen):
        """Kill the Marker process and all its child processes."""
        try:
            if hasattr(process, 'pid') and process.pid:
                # Kill the entire process tree
                parent = psutil.Process(process.pid)
                children = parent.children(recursive=True)
                
                # Kill children first
                for child in children:
                    try:
                        child.terminate()
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                
                # Kill parent
                try:
                    parent.terminate()
                    parent.wait(timeout=10)  # Wait for graceful termination
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.TimeoutExpired):
                    try:
                        parent.kill()  # Force kill if terminate fails
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                
                logger.info("Marker process tree terminated")
                
        except Exception as e:
            logger.warning(f"Error killing process tree: {e}")
            # Fallback: try to kill the main process
            try:
                process.terminate()
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()

    def shutdown(self):
        """Shutdown the extractor and kill any running processes."""
        logger.info("Shutting down Marker extractor...")
        self.shutdown_event.set()
        
        if self.current_process:
            self._kill_process_tree(self.current_process)
            self.current_process = None
        
        if self.process_monitor_thread and self.process_monitor_thread.is_alive():
            self.process_monitor_thread.join(timeout=5)
    
    def _read_marker_output(self, output_dir: Path, original_file: Path) -> str:
        """Read the extracted content from Marker output."""
        try:
            # Marker typically creates a directory with the same name as the PDF
            pdf_name = original_file.stem
            marker_output_dir = output_dir / pdf_name
            
            if not marker_output_dir.exists():
                # Try alternative output structure
                marker_output_dir = output_dir
            
            # Look for markdown files
            markdown_files = list(marker_output_dir.glob("*.md"))
            
            if markdown_files:
                # Combine all markdown files
                combined_text = []
                for md_file in sorted(markdown_files):
                    with open(md_file, 'r', encoding='utf-8') as f:
                        content = f.read()
                        combined_text.append(content)
                
                return '\n\n'.join(combined_text)
            
            # Fallback: look for any text files
            text_files = list(marker_output_dir.glob("*.txt"))
            if text_files:
                combined_text = []
                for txt_file in sorted(text_files):
                    with open(txt_file, 'r', encoding='utf-8') as f:
                        content = f.read()
                        combined_text.append(content)
                
                return '\n\n'.join(combined_text)
            
            # If no files found, check for JSON output
            json_files = list(marker_output_dir.glob("*.json"))
            if json_files:
                return self._extract_text_from_json(json_files[0])
            
            logger.warning(f"No output files found in {marker_output_dir}")
            return ""
            
        except Exception as e:
            logger.error(f"Error reading Marker output: {e}")
            return ""
    
    def _extract_text_from_json(self, json_file: Path) -> str:
        """Extract text content from Marker's JSON output."""
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Extract text from JSON structure
            if isinstance(data, dict):
                if 'text' in data:
                    return data['text']
                elif 'content' in data:
                    return data['content']
                elif 'pages' in data:
                    # Extract text from pages
                    text_parts = []
                    for page in data['pages']:
                        if isinstance(page, dict) and 'text' in page:
                            text_parts.append(page['text'])
                    return '\n\n'.join(text_parts)
            
            logger.warning(f"Unexpected JSON structure in {json_file}")
            return ""
            
        except Exception as e:
            logger.error(f"Error parsing JSON output: {e}")
            return ""
    
    def _validate_with_quorum(self, file_path: Path, marker_text: str) -> str:
        """
        Validate Marker extraction results using quorum system.
        
        Args:
            file_path: Path to the original PDF file
            marker_text: Text extracted by Marker
            
        Returns:
            Validated text content
        """
        try:
            # Import here to avoid circular imports
            from ..text_processor.text_quality_processor import TextQualityProcessor
            
            # Initialize quality processor
            quality_processor = TextQualityProcessor(self.config)
            
            # Assess Marker text quality
            quality_report = quality_processor._assess_text_quality(marker_text)
            
            logger.info(f"Marker text quality assessment:")
            logger.info(f"  - Readability score: {quality_report.readability_score:.3f}")
            logger.info(f"  - Spelling score: {quality_report.spelling_score:.3f}")
            logger.info(f"  - Overall quality: {quality_report.overall_score:.3f}")
            
            # If quality is above threshold, use Marker text
            if quality_report.overall_score >= self.config.get('quorum_threshold', 0.7):
                logger.info("[SUCCESS] Marker extraction passed quorum validation")
                return marker_text
            
            # If quality is below threshold, try fallback extraction
            logger.warning("[WARNING] Marker extraction quality below threshold, trying fallback")
            fallback_text = self._fallback_extraction(file_path)
            
            # Compare quality of both extractions
            fallback_quality = quality_processor._assess_text_quality(fallback_text)
            
            logger.info(f"Fallback text quality assessment:")
            logger.info(f"  - Readability score: {fallback_quality.readability_score:.3f}")
            logger.info(f"  - Spelling score: {fallback_quality.spelling_score:.3f}")
            logger.info(f"  - Overall quality: {fallback_quality.overall_score:.3f}")
            
            # Choose the better quality text
            if fallback_quality.overall_score > quality_report.overall_score:
                logger.info("[SUCCESS] Using fallback extraction (higher quality)")
                return fallback_text
            else:
                logger.info("[SUCCESS] Using Marker extraction (higher quality)")
                return marker_text
                
        except Exception as e:
            logger.error(f"Error in quorum validation: {e}")
            return marker_text
    
    def _fallback_extraction(self, file_path: Path) -> str:
        """Fallback to other PDF extractors if Marker fails."""
        try:
            # Import other extractors
            from .pdf_extractor import PDFExtractor
            
            # Use the standard PDF extractor as fallback
            fallback_extractor = PDFExtractor(self.config)
            return fallback_extractor.extract_text(file_path)
            
        except Exception as e:
            logger.error(f"Fallback extraction failed: {e}")
            return ""
    
    def extract_images(self, file_path: Path, output_dir: Path) -> List[Path]:
        """
        Extract images from PDF using Marker.
        
        Args:
            file_path: Path to the PDF file
            output_dir: Directory to save extracted images
            
        Returns:
            List of paths to extracted image files
        """
        # Marker doesn't directly extract images, so we'll use the standard PDF extractor
        try:
            from .pdf_extractor import PDFExtractor
            fallback_extractor = PDFExtractor(self.config)
            return fallback_extractor.extract_images(file_path, output_dir)
        except Exception as e:
            logger.error(f"Image extraction failed: {e}")
            return []
    
    def extract_metadata(self, file_path: Path) -> Dict[str, Any]:
        """
        Extract metadata from PDF using Marker.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            Dictionary containing document metadata
        """
        try:
            # Try to get metadata from Marker output first
            with tempfile.TemporaryDirectory() as temp_dir:
                temp_output_dir = Path(temp_dir)
                result = self._run_marker_extraction(file_path, temp_output_dir)
                
                if result['success']:
                    metadata = self._extract_metadata_from_marker_output(temp_output_dir, file_path)
                    if metadata:
                        return metadata
            
            # Fallback to standard PDF extractor
            from .pdf_extractor import PDFExtractor
            fallback_extractor = PDFExtractor(self.config)
            return fallback_extractor.extract_metadata(file_path)
            
        except Exception as e:
            logger.error(f"Metadata extraction failed: {e}")
            return {}
    
    def _extract_metadata_from_marker_output(self, output_dir: Path, original_file: Path) -> Dict[str, Any]:
        """Extract metadata from Marker output files."""
        try:
            pdf_name = original_file.stem
            marker_output_dir = output_dir / pdf_name
            
            if not marker_output_dir.exists():
                marker_output_dir = output_dir
            
            # Look for metadata in JSON files
            json_files = list(marker_output_dir.glob("*.json"))
            if json_files:
                with open(json_files[0], 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                if isinstance(data, dict) and 'metadata' in data:
                    return data['metadata']
            
            return {}
            
        except Exception as e:
            logger.error(f"Error extracting metadata from Marker output: {e}")
            return {}
    
    def get_extraction_quality_metrics(self, file_path: Path) -> Dict[str, float]:
        """
        Get quality metrics for the extraction process.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            Dictionary containing quality metrics
        """
        try:
            # Extract text and assess quality
            extracted_text = self.extract_text(file_path)
            
            if not extracted_text:
                return {
                    'text_length': 0,
                    'word_count': 0,
                    'quality_score': 0.0,
                    'confidence': 0.0
                }
            
            # Import quality processor
            from ..text_processor.text_quality_processor import TextQualityProcessor
            quality_processor = TextQualityProcessor(self.config)
            
            # Assess quality
            quality_report = quality_processor._assess_text_quality(extracted_text)
            
            return {
                'text_length': len(extracted_text),
                'word_count': len(extracted_text.split()),
                'quality_score': quality_report.overall_score,
                'confidence': quality_report.confidence,
                'readability_score': quality_report.readability_score,
                'spelling_score': quality_report.spelling_score
            }
            
        except Exception as e:
            logger.error(f"Error getting quality metrics: {e}")
            return {
                'text_length': 0,
                'word_count': 0,
                'quality_score': 0.0,
                'confidence': 0.0
            }
