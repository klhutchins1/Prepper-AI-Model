"""
Enhanced Document processor for extracting text and images from various document formats.
Includes the complete pipeline: text extraction, image extraction, image combination, OCR on combined images.
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import warnings
import os

# Suppress PyTorch warnings about pin_memory
warnings.filterwarnings("ignore", message=".*pin_memory.*")
warnings.filterwarnings("ignore", message=".*CUDA.*")

# Configure PyTorch for CPU-only operation
os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Disable GPU
os.environ['OMP_NUM_THREADS'] = '1'  # Limit OpenMP threads

try:
    import torch
    # Configure torch for CPU-only operation
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
except ImportError:
    pass

try:
    from .extractors import PDFExtractor, EPUBExtractor, MarkerExtractor
    from .ocr.optimized_ocr_processor import OptimizedOCRProcessor
    from .text_processor.text_quality_processor import TextQualityProcessor
    from .image_processor.image_processor import ImageProcessor
    from .config_manager import ConfigManager
    from .ocr.page_combiner import PageCombiner
    from .utils.processing_cache import ProcessingCache
    from .quorum_document_processor import QuorumDocumentProcessor
except ImportError:
    # Fallback for direct execution
    from extractors import PDFExtractor, EPUBExtractor, MarkerExtractor
    from ocr.optimized_ocr_processor import OptimizedOCRProcessor
    from text_processor.text_quality_processor import TextQualityProcessor
    from image_processor.image_processor import ImageProcessor
    from config_manager import ConfigManager
    from ocr.page_combiner import PageCombiner
    from utils.processing_cache import ProcessingCache
    from quorum_document_processor import QuorumDocumentProcessor

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Enhanced document processor for handling various document formats with complete pipeline."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize document processor.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Processing settings
        self.max_workers = self.config.get('max_workers', 4)
        self.batch_size = self.config.get('batch_size', 10)
        self.suppress_warnings = self.config.get('suppress_pytorch_warnings', True)
        self.force_reprocess = self.config.get('force_reprocess', False)
        
        # Initialize components
        self.extractors = self._initialize_extractors()
        self.ocr_processor = OptimizedOCRProcessor(self.config)
        self.text_processor = TextQualityProcessor(self.config)
        self.image_processor = ImageProcessor(self.config)
        self.page_combiner = PageCombiner(self.config)
        
        # Initialize quorum processor for immediate processing
        try:
            self.quorum_processor = QuorumDocumentProcessor(self.config)
            logger.info("[SUCCESS] Quorum processor initialized for immediate processing")
        except Exception as e:
            logger.warning(f"[WARNING] Quorum processor initialization failed: {e}")
            self.quorum_processor = None
        
        # Initialize cache (will be set up when processing starts)
        self.cache = None
        
        logger.info("Enhanced document processor initialized successfully")
    
    def _initialize_extractors(self) -> Dict[str, Any]:
        """Initialize available document extractors."""
        extractors = {}
        
        # Initialize PDF extractor
        try:
            extractors['pdf'] = PDFExtractor(self.config.get('extractors', {}).get('pdf', {}))
            logger.info("[SUCCESS] PDF extractor initialized")
        except Exception as e:
            logger.warning(f"[WARNING] PDF extractor initialization failed: {e}")
        
        # Initialize EPUB extractor
        try:
            extractors['epub'] = EPUBExtractor(self.config.get('extractors', {}).get('epub', {}))
            logger.info("[SUCCESS] EPUB extractor initialized")
        except Exception as e:
            logger.warning(f"[WARNING] EPUB extractor initialization failed: {e}")
        
        # Initialize Marker extractor
        try:
            extractors['marker'] = MarkerExtractor(self.config.get('extractors', {}).get('marker', {}))
            logger.info("[SUCCESS] Marker extractor initialized")
        except Exception as e:
            logger.warning(f"[WARNING] Marker extractor initialization failed: {e}")
        
        return extractors
    
    def process_document(self, file_path: Path, output_dir: Path) -> Dict[str, Any]:
        """
        Process a single document with the complete pipeline.
        
        Args:
            file_path: Path to the document to process
            output_dir: Directory to save processed content
            
        Returns:
            Dictionary containing processing results
        """
        start_time = time.time()
        results = {
            'file_path': str(file_path),
            'file_name': file_path.name,
            'extraction_method': 'enhanced',
            'extracted_text': '',
            'extracted_images': [],
            'combined_images': [],
            'ocr_text': '',
            'marker_text': '',
            'pdf_text': '',
            'errors': [],
            'processing_steps': [],
            'success': False,
            'processing_time': 0
        }
        
        try:
            # Initialize cache if not already done
            if self.cache is None:
                cache_dir = output_dir / "cache"
                self.cache = ProcessingCache(cache_dir)
            
            # Create output directory for this document
            doc_output_dir = output_dir / file_path.stem
            doc_output_dir.mkdir(parents=True, exist_ok=True)
            
            # Check if document is already fully processed (unless force reprocess is enabled)
            if not self.force_reprocess and self.cache.is_step_completed(file_path, 'complete_pipeline'):
                logger.info(f"[CACHE] Document {file_path.name} already processed, skipping")
                results['success'] = True
                results['processing_time'] = 0
                results['processing_steps'] = ['cached']
                return results
            
            logger.info(f"[PROCESSING] Starting enhanced processing for {file_path.name}")
            
            # Step 1: Extract initial text using PDF/EPUB extractor
            logger.info(f"[STEP 1] Extracting initial text from {file_path.name}")
            results['processing_steps'].append('initial_text_extraction')
            
            pdf_text = self._extract_initial_text(file_path)
            if pdf_text:
                results['pdf_text'] = pdf_text
                # Save PDF extracted text
                pdf_output_path = doc_output_dir / f"{file_path.stem}_pdf_extractor.txt"
                with open(pdf_output_path, 'w', encoding='utf-8') as f:
                    f.write(pdf_text)
                logger.info(f"[SUCCESS] PDF text extraction: {len(pdf_text)} characters")
            else:
                logger.warning(f"[WARNING] No text extracted by PDF extractor from {file_path.name}")
            
            # Step 2: Extract images
            logger.info(f"[STEP 2] Extracting images from {file_path.name}")
            results['processing_steps'].append('image_extraction')
            
            images_output_dir = doc_output_dir / "images"
            extracted_images = self._extract_images(file_path, images_output_dir)
            results['extracted_images'] = extracted_images
            logger.info(f"[SUCCESS] Image extraction: {len(extracted_images)} images")
            
            # Step 3: Combine images by page if multiple images exist
            if len(extracted_images) > 1:
                logger.info(f"[STEP 3] Combining images by page for {file_path.name}")
                results['processing_steps'].append('image_combination')
                
                combined_images = self._combine_images_by_page(extracted_images, doc_output_dir)
                results['combined_images'] = combined_images
                logger.info(f"[SUCCESS] Image combination: {len(combined_images)} combined images")
                
                # Step 4: Run OCR on combined images
                if combined_images:
                    logger.info(f"[STEP 4] Running OCR on combined images for {file_path.name}")
                    results['processing_steps'].append('ocr_on_combined_images')
                    
                    ocr_text = self._run_ocr_on_combined_images(combined_images, doc_output_dir)
                    if ocr_text:
                        results['ocr_text'] = ocr_text
                        # Save OCR text
                        ocr_output_path = doc_output_dir / f"{file_path.stem}_ocr_extractor.txt"
                        with open(ocr_output_path, 'w', encoding='utf-8') as f:
                            f.write(ocr_text)
                        logger.info(f"[SUCCESS] OCR on combined images: {len(ocr_text)} characters")
                    else:
                        logger.warning(f"[WARNING] No text extracted by OCR from combined images")
            else:
                logger.info(f"[SKIP] Skipping image combination (only {len(extracted_images)} image)")
            
            # Step 5: Run Marker extraction
            logger.info(f"[STEP 5] Running Marker extraction on {file_path.name}")
            results['processing_steps'].append('marker_extraction')
            
            marker_text = self._extract_with_marker(file_path)
            if marker_text:
                results['marker_text'] = marker_text
                # Save Marker text
                marker_output_path = doc_output_dir / f"{file_path.stem}_marker.txt"
                with open(marker_output_path, 'w', encoding='utf-8') as f:
                    f.write(marker_text)
                logger.info(f"[SUCCESS] Marker extraction: {len(marker_text)} characters")
            else:
                logger.warning(f"[WARNING] No text extracted by Marker from {file_path.name}")
            
            # Step 6: Save all extracted text for quorum processing
            logger.info(f"[STEP 6] Saving extracted text files for quorum processing")
            results['processing_steps'].append('save_for_quorum')
            
            self._save_extracted_texts_for_quorum(file_path, doc_output_dir, results)
            
            # Step 7: Run quorum processing immediately
            if self.quorum_processor:
                logger.info(f"[STEP 7] Running quorum processing on {file_path.name}")
                results['processing_steps'].append('quorum_processing')
                
                try:
                    quorum_decision = self.quorum_processor.evaluate_and_select_best_text(file_path, doc_output_dir)
                    
                    # Save the final result for RAG
                    self.quorum_processor._save_final_result_for_rag(file_path, doc_output_dir, quorum_decision)
                    
                    results['quorum_decision'] = {
                        'selected_method': quorum_decision.selected_method,
                        'confidence': quorum_decision.confidence,
                        'agreement_ratio': quorum_decision.agreement_ratio,
                        'selected_text_length': len(quorum_decision.selected_text),
                        'rag_ready': True
                    }
                    
                    logger.info(f"[SUCCESS] Quorum processing completed for {file_path.name}")
                    logger.info(f"   Selected method: {quorum_decision.selected_method}")
                    logger.info(f"   Confidence: {quorum_decision.confidence:.3f}")
                    logger.info(f"   Final text length: {len(quorum_decision.selected_text)} characters")
                    logger.info(f"   RAG-ready file saved: {file_path.stem}_RAG_READY.txt")
                    
                except Exception as e:
                    logger.error(f"[ERROR] Quorum processing failed for {file_path.name}: {e}")
                    results['quorum_decision'] = {
                        'selected_method': 'error',
                        'confidence': 0.0,
                        'agreement_ratio': 0.0,
                        'selected_text_length': 0,
                        'rag_ready': False,
                        'error': str(e)
                    }
            else:
                logger.warning(f"[WARNING] Quorum processor not available, skipping quorum processing for {file_path.name}")
                results['quorum_decision'] = {
                    'selected_method': 'none',
                    'confidence': 0.0,
                    'agreement_ratio': 0.0,
                    'selected_text_length': 0,
                    'rag_ready': False
                }
            
            results['success'] = True
            results['processing_time'] = time.time() - start_time
            
            # Mark document as fully processed in cache
            self.cache.mark_step_completed(file_path, 'complete_pipeline', {
                'processing_time': results['processing_time'],
                'steps_completed': results['processing_steps'],
                'text_lengths': {
                    'pdf': len(results['pdf_text']),
                    'ocr': len(results['ocr_text']),
                    'marker': len(results['marker_text'])
                }
            })
            
            logger.info(f"[SUCCESS] Enhanced document processing completed in {results['processing_time']:.2f}s")
            
        except Exception as e:
            logger.error(f"[ERROR] Enhanced document processing failed: {e}")
            results['errors'].append(str(e))
            results['processing_time'] = time.time() - start_time
        
        return results
    
    def _extract_initial_text(self, file_path: Path) -> str:
        """Extract initial text using PDF/EPUB extractor."""
        try:
            extractor = self._select_extractor(file_path)
            if extractor:
                return extractor.extract_text(file_path) or ""
        except Exception as e:
            logger.error(f"Initial text extraction failed: {e}")
        return ""
    
    def _extract_images(self, file_path: Path, output_dir: Path) -> List[str]:
        """Extract images from document."""
        try:
            extractor = self._select_extractor(file_path)
            if extractor and hasattr(extractor, 'extract_images'):
                images = extractor.extract_images(file_path, output_dir)
                return [str(img) for img in images] if images else []
        except Exception as e:
            logger.error(f"Image extraction failed: {e}")
        return []
    
    def _combine_images_by_page(self, image_paths: List[str], output_dir: Path) -> List[str]:
        """Combine images by page using PageCombiner."""
        try:
            # Create a temporary directory for the images
            temp_image_dir = output_dir / "temp_images"
            temp_image_dir.mkdir(exist_ok=True)
            
            # Copy images to temp directory with proper naming
            for i, image_path in enumerate(image_paths):
                if Path(image_path).exists():
                    # Create a simple naming pattern that PageCombiner can understand
                    new_name = f"page_001_img_{i:03d}_temp.png"
                    import shutil
                    shutil.copy2(image_path, temp_image_dir / new_name)
            
            # Use PageCombiner's combine_page_fragments method
            combined_pages = self.page_combiner.combine_page_fragments(temp_image_dir)
            
            # Convert the result to a list of paths
            combined_images = []
            for page_num, combined_path in combined_pages.items():
                if combined_path.exists():
                    combined_images.append(str(combined_path))
            
            # Clean up temp directory
            import shutil
            shutil.rmtree(temp_image_dir, ignore_errors=True)
            
            return combined_images
        except Exception as e:
            logger.error(f"Image combination failed: {e}")
            return []
    
    def _run_ocr_on_combined_images(self, combined_images: List[str], output_dir: Path) -> str:
        """Run OCR on combined images."""
        try:
            all_ocr_text = []
            for image_path in combined_images:
                ocr_text = self.ocr_processor.extract_text(Path(image_path))
                if ocr_text:
                    all_ocr_text.append(ocr_text)
            
            return "\n\n".join(all_ocr_text) if all_ocr_text else ""
        except Exception as e:
            logger.error(f"OCR on combined images failed: {e}")
            return ""
    
    def _extract_with_marker(self, file_path: Path) -> str:
        """Extract text using Marker."""
        try:
            if 'marker' in self.extractors:
                return self.extractors['marker'].extract_text(file_path) or ""
        except Exception as e:
            logger.error(f"Marker extraction failed: {e}")
        return ""
    
    def _save_extracted_texts_for_quorum(self, file_path: Path, output_dir: Path, results: Dict[str, Any]):
        """Save all extracted texts in the format expected by quorum processor."""
        try:
            # Save PDF extracted text
            if results['pdf_text']:
                pdf_path = output_dir / f"{file_path.stem}_pdf_extractor.txt"
                with open(pdf_path, 'w', encoding='utf-8') as f:
                    f.write(results['pdf_text'])
            
            # Save OCR extracted text
            if results['ocr_text']:
                ocr_path = output_dir / f"{file_path.stem}_ocr_extractor.txt"
                with open(ocr_path, 'w', encoding='utf-8') as f:
                    f.write(results['ocr_text'])
            
            # Save Marker extracted text
            if results['marker_text']:
                marker_path = output_dir / f"{file_path.stem}_marker.txt"
                with open(marker_path, 'w', encoding='utf-8') as f:
                    f.write(results['marker_text'])
            
            logger.info(f"[SAVED] All extracted texts saved for quorum processing")
            
        except Exception as e:
            logger.error(f"Failed to save extracted texts for quorum: {e}")
    
    def _select_extractor(self, file_path: Path) -> Optional[Any]:
        """Select appropriate extractor for the file type."""
        file_extension = file_path.suffix.lower()
        
        if file_extension == '.pdf':
            # Prefer PDF extractor for initial text extraction
            if 'pdf' in self.extractors:
                return self.extractors['pdf']
        elif file_extension == '.epub':
            if 'epub' in self.extractors:
                return self.extractors['epub']
        
        return None
    
    def process_batch(self, input_dir: Path, output_dir: Path) -> List[Dict[str, Any]]:
        """
        Process a batch of documents.
        
        Args:
            input_dir: Directory containing documents to process
            output_dir: Directory to save processed content
            
        Returns:
            List of processing results
        """
        logger.info(f"[BATCH] Starting enhanced batch processing: {input_dir}")
        
        # Find all supported files
        supported_extensions = ['.pdf', '.epub']
        documents = []
        
        for ext in supported_extensions:
            documents.extend(input_dir.glob(f"*{ext}"))
        
        if not documents:
            logger.warning(f"[WARNING] No documents found in {input_dir}")
            return []
        
        logger.info(f"[BATCH] Found {len(documents)} documents to process")
        
        # Process documents
        results = []
        successful_count = 0
        rag_ready_count = 0
        
        for i, doc_path in enumerate(documents, 1):
            logger.info(f"[BATCH] Processing {i}/{len(documents)}: {doc_path.name}")
            
            try:
                result = self.process_document(doc_path, output_dir)
                results.append(result)
                
                if result['success']:
                    successful_count += 1
                    logger.info(f"[SUCCESS] {doc_path.name} processed successfully")
                    
                    # Check if RAG-ready
                    if result.get('quorum_decision', {}).get('rag_ready', False):
                        rag_ready_count += 1
                        logger.info(f"[RAG-READY] {doc_path.name} is now RAG-ready (method: {result['quorum_decision']['selected_method']})")
                    else:
                        logger.warning(f"[NOT-RAG-READY] {doc_path.name} processing completed but not RAG-ready")
                else:
                    logger.error(f"[FAILED] {doc_path.name} processing failed")
                    
            except Exception as e:
                logger.error(f"[ERROR] Failed to process {doc_path.name}: {e}")
                results.append({
                    'file_path': str(doc_path),
                    'file_name': doc_path.name,
                    'success': False,
                    'errors': [str(e)],
                    'processing_time': 0
                })
        
        # Log batch completion summary
        logger.info(f"[BATCH_SUMMARY] Processing completed:")
        logger.info(f"   Total documents: {len(documents)}")
        logger.info(f"   Successfully processed: {successful_count}")
        logger.info(f"   RAG-ready documents: {rag_ready_count}")
        logger.info(f"   Failed: {len(documents) - successful_count}")
        
        # Save batch summary
        self._save_batch_summary(results, output_dir)
        
        logger.info(f"[BATCH] Enhanced batch processing completed: {len(results)} documents")
        return results
    
    def _save_batch_summary(self, results: List[Dict[str, Any]], output_dir: Path):
        """Save batch processing summary."""
        try:
            summary = {
                'total_files': len(results),
                'successful': sum(1 for r in results if r.get('success', False)),
                'failed': sum(1 for r in results if not r.get('success', False)),
                'total_processing_time': sum(r.get('processing_time', 0) for r in results),
                'total_text_length': sum(len(r.get('pdf_text', '')) + len(r.get('ocr_text', '')) + len(r.get('marker_text', '')) for r in results),
                'total_images': sum(len(r.get('extracted_images', [])) for r in results),
                'total_combined_images': sum(len(r.get('combined_images', [])) for r in results),
                'enhanced_processing': True,
                'processing_steps_summary': {},
                'quorum_processing': {
                    'rag_ready_documents': sum(1 for r in results if r.get('quorum_decision', {}).get('rag_ready', False)),
                    'total_final_text_length': sum(r.get('quorum_decision', {}).get('selected_text_length', 0) for r in results),
                    'method_selections': {},
                    'average_confidence': 0.0
                }
            }
            
            # Count processing steps
            step_counts = {}
            for result in results:
                for step in result.get('processing_steps', []):
                    step_counts[step] = step_counts.get(step, 0) + 1
            
            summary['processing_steps_summary'] = step_counts
            
            # Count quorum method selections
            method_counts = {}
            confidences = []
            for result in results:
                quorum_decision = result.get('quorum_decision', {})
                if quorum_decision:
                    method = quorum_decision.get('selected_method', 'unknown')
                    method_counts[method] = method_counts.get(method, 0) + 1
                    confidence = quorum_decision.get('confidence', 0.0)
                    if confidence > 0:
                        confidences.append(confidence)
            
            summary['quorum_processing']['method_selections'] = method_counts
            summary['quorum_processing']['average_confidence'] = sum(confidences) / len(confidences) if confidences else 0.0
            
            # Save summary
            summary_path = output_dir / "enhanced_batch_summary.json"
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            
            logger.info(f"[SAVED] Enhanced batch summary saved to {summary_path}")
            
        except Exception as e:
            logger.error(f"Failed to save batch summary: {e}")
