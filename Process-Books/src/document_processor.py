"""
Main document processing pipeline for Prepper-AI-Model.
"""

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed, CancelledError, TimeoutError
from tqdm import tqdm

from exit_manager import exit_manager, GracefulExit
from config_manager import ConfigManager

from extractors.pdf_extractor import PDFExtractor
from extractors.epub_extractor import EPUBExtractor
from text_processor.text_cleaner import EnhancedTextCleaner
from text_processor.simple_text_quality_processor import SimpleTextQualityProcessor
from ocr.ocr_processor import OCRProcessor
from ocr.multi_ocr_processor import MultiOCRProcessor
from ocr.page_combiner import PageCombiner
from image_processor.image_processor import ImageProcessor

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Main document processing pipeline."""
    
    def __init__(self, config_path: Optional[Path] = None):
        """
        Initialize the document processor.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = ConfigManager.load_config(config_path)
        
        # Validate configuration
        if not ConfigManager.validate_config(self.config):
            raise ValueError("Invalid configuration")
        
        # Suppress PyTorch RNN warnings if configured
        if self.config.get('suppress_pytorch_warnings', True):
            import warnings
            warnings.filterwarnings("ignore", message="RNN module weights are not part of single contiguous chunk of memory")
        
        self.extractors = self._initialize_extractors()
        self.text_cleaner = EnhancedTextCleaner(self.config.get('text_processing', {}))
        
        # Initialize text quality processor
        text_quality_config = self.config.get('text_quality', {})
        self.text_quality_processor = SimpleTextQualityProcessor(text_quality_config)
        logger.info("Text quality processor initialized")
        
        # Initialize OCR processor (multi-OCR or single)
        ocr_config = self.config.get('ocr', {})
        if ocr_config.get('use_multi_ocr', False):
            self.ocr_processor = MultiOCRProcessor(ocr_config)
            logger.info("Multi-OCR processor initialized")
        else:
            self.ocr_processor = OCRProcessor(ocr_config)
            logger.info("Single OCR processor initialized")
        
        self.page_combiner = PageCombiner(self.config.get('page_combination', {'vertical_margin': 0}))
        
        # Initialize image processor
        self.image_processor = ImageProcessor(self.config.get('image_processing', {}))
        
        # Register cleanup handler
        exit_manager.register_cleanup_handler(self._cleanup_processor)
        
        # Verify OCR processor initialization
        try:
            ocr_status = self.ocr_processor.get_engine_status()
            logger.info(f"OCR processor initialized successfully")
        except Exception as e:
            logger.warning(f"OCR processor initialization warning: {e}")
        
        # Verify page combiner initialization
        try:
            logger.info(f"Page combiner initialized successfully")
        except Exception as e:
            logger.warning(f"Page combiner initialization warning: {e}")
        
        # Verify text cleaner initialization
        try:
            logger.info(f"Text cleaner initialized successfully")
        except Exception as e:
            logger.warning(f"Text cleaner initialization warning: {e}")
        
        # Verify extractors initialization
        try:
            logger.info(f"Extractors initialized: {list(self.extractors.keys())}")
        except Exception as e:
            logger.warning(f"Extractors initialization warning: {e}")
    
    def _cleanup_processor(self):
        """Cleanup processor resources."""
        try:
            # Cleanup OCR processor if it has cleanup method
            if hasattr(self.ocr_processor, 'cleanup'):
                self.ocr_processor.cleanup()
        except Exception as e:
            logger.debug(f"Error cleaning up processor: {e}")
    
    def _initialize_extractors(self) -> Dict:
        """Initialize all available extractors."""
        extractors = {}
        
        # PDF extractor
        pdf_config = self.config.get('extractors', {}).get('pdf', {})
        extractors['.pdf'] = PDFExtractor(pdf_config)
        
        # EPUB extractor
        epub_config = self.config.get('extractors', {}).get('epub', {})
        extractors['.epub'] = EPUBExtractor(epub_config)
        
        # TODO: Add more extractors (DOCX, MOBI, HTML, etc.)
        
        return extractors
    
    def find_documents(self, input_dir: Path, force_reprocess: bool = False) -> List[Path]:
        """
        Find all supported documents in the input directory with resume functionality.
        
        Args:
            input_dir: Directory to search for documents
            force_reprocess: If True, ignore already processed documents
            
        Returns:
            List of document file paths (excluding already processed ones unless force_reprocess)
        """
        documents = []
        
        if not input_dir.exists():
            logger.error(f"Input directory does not exist: {input_dir}")
            return documents
        
        # Search for supported file types
        supported_extensions = list(self.extractors.keys())
        logger.info(f"Searching for documents with extensions: {supported_extensions}")
        
        # Get list of already processed documents (unless force reprocessing)
        processed_docs = set() if force_reprocess else self._get_processed_documents()
        if not force_reprocess:
            logger.info(f"Found {len(processed_docs)} already processed documents")
        else:
            logger.info("Force reprocessing enabled - will process all documents")
        
        for extension in supported_extensions:
            # Search in current directory only (not recursively)
            current_files = list(input_dir.glob(f"*{extension}"))
            current_files.extend(input_dir.glob(f"*{extension.upper()}"))
            
            # Remove duplicates (in case same file exists with different case)
            unique_files = []
            seen_names = set()
            for file in current_files:
                if file.name not in seen_names:
                    unique_files.append(file)
                    seen_names.add(file.name)
            
            # Filter out already processed documents (unless force reprocessing)
            if force_reprocess:
                new_files = unique_files
            else:
                new_files = [f for f in unique_files if f.name not in processed_docs]
            
            documents.extend(new_files)
            
            if current_files:
                logger.info(f"Found {len(current_files)} {extension} files total")
                if not force_reprocess:
                    logger.info(f"  - Already processed: {len(current_files) - len(new_files)}")
                    logger.info(f"  - Remaining to process: {len(new_files)}")
                else:
                    logger.info(f"  - Will process all: {len(new_files)}")
        
        documents = sorted(documents)
        
        if not documents:
            logger.warning(f"No documents found to process in {input_dir}")
            logger.info("Supported formats: " + ", ".join(supported_extensions))
        
        return documents
    
    def _get_processed_documents(self) -> set:
        """Get set of already processed document names."""
        processed = set()
        
        # Check processed directories
        processed_dir = Path(self.config['output_dir'])
        if processed_dir.exists():
            for item in processed_dir.iterdir():
                if item.is_dir():
                    # Check if this directory has a text file (indicating completion)
                    text_files = list(item.glob("*_text.txt"))
                    if text_files:
                        # Extract original filename from directory name
                        # Directory name is usually the original filename without extension
                        processed.add(item.name + ".pdf")  # Assume PDF for now
        
        # Check metadata files
        metadata_dir = Path(self.config['metadata_dir'])
        if metadata_dir.exists():
            for metadata_file in metadata_dir.glob("*_metadata.json"):
                # Extract original filename from metadata filename
                original_name = metadata_file.stem.replace("_metadata", "")
                processed.add(original_name + ".pdf")  # Assume PDF for now
        
        return processed
    
    def _check_processing_status(self, output_dir: Path) -> Dict[str, bool]:
        """
        Check the processing status of a document to determine what steps need to be done.
        
        Args:
            output_dir: Directory containing processed document files
            
        Returns:
            Dictionary with status flags for each processing step
        """
        status = {
            'extraction_done': False,
            'combination_done': False,
            'ocr_done': False,
            'text_saved': False,
            'enhanced_text_processing_done': False,
            'image_processing_done': False
        }
        
        if not output_dir.exists():
            return status
        
        # Check if extraction is done (images exist)
        image_files = list(output_dir.glob("*.png")) + list(output_dir.glob("*.jpg"))
        status['extraction_done'] = len(image_files) > 0
        
        # Check if combination is done (combined images exist)
        combined_files = list(output_dir.glob("*_combined.png"))
        status['combination_done'] = len(combined_files) > 0
        
        # Check if OCR is done (OCR results exist and are not empty)
        ocr_files = list(output_dir.glob("*_ocr.txt")) + list(output_dir.glob("*_ocr_results.json"))
        status['ocr_done'] = False
        for ocr_file in ocr_files:
            try:
                if ocr_file.stat().st_size > 0:  # Check if file is not empty
                    status['ocr_done'] = True
                    break
            except Exception:
                continue
        
        # Check if text is saved
        text_files = list(output_dir.glob("*_text.txt"))
        status['text_saved'] = len(text_files) > 0
        
        # Check if enhanced text processing is done
        processed_files = list(output_dir.glob("*_processed.txt")) + list(output_dir.glob("*_processed.json"))
        status['enhanced_text_processing_done'] = len(processed_files) > 0
        
        # Check if image processing is done
        optimized_images = list(output_dir.glob("*_optimized.*"))
        image_metadata = list(output_dir.glob("*_metadata.json"))
        status['image_processing_done'] = len(optimized_images) > 0 and len(image_metadata) > 0
        
        return status
    
    def _cleanup_individual_fragments(self, output_dir: Path, combined_pages: Dict[str, Path]) -> None:
        """
        Remove individual page fragments after successful combination to save space.
        
        Args:
            output_dir: Directory containing the document files
            combined_pages: Dictionary of combined page files
        """
        if not combined_pages:
            return
        
        try:
            # Get all individual fragment files (not combined ones)
            fragment_files = []
            for file_path in output_dir.glob("*.png"):
                if not file_path.name.endswith("_combined.png"):
                    fragment_files.append(file_path)
            
            # Remove individual fragments
            removed_count = 0
            for fragment_file in fragment_files:
                try:
                    fragment_file.unlink()
                    removed_count += 1
                except Exception as e:
                    logger.warning(f"Failed to remove fragment {fragment_file.name}: {e}")
            
            if removed_count > 0:
                logger.info(f"Cleaned up {removed_count} individual fragments for {output_dir.name}")
                
        except Exception as e:
            logger.warning(f"Cleanup of individual fragments failed: {e}")
    
    def process_document(self, file_path: Path) -> Dict:
        """
        Process a single document with enhanced error handling, timeout protection, and resumption.
        
        Args:
            file_path: Path to the document to process
            
        Returns:
            Processing results dictionary
        """
        start_time = time.time()
        
        try:
            # Check for exit request before starting
            if exit_manager.is_exit_requested():
                raise GracefulExit("Exit requested before processing started")
            
            logger.info(f"Processing document: {file_path.name}")
            
            # Find appropriate extractor
            extension = file_path.suffix.lower()
            if extension not in self.extractors:
                raise ValueError(f"No extractor available for file type: {extension}")
            
            extractor = self.extractors[extension]
            
            # Create output directories
            output_dir = Path(self.config['output_dir']) / file_path.stem
            metadata_dir = Path(self.config['metadata_dir'])
            
            # Ensure directories exist
            output_dir.mkdir(parents=True, exist_ok=True)
            metadata_dir.mkdir(parents=True, exist_ok=True)
            
            # Check current processing status
            status = self._check_processing_status(output_dir)
            logger.info(f"Processing status for {file_path.name}: {status}")
            
            # Initialize result
            extraction_result = {
                'text': '',
                'images': [],
                'combined_pages': {},
                'ocr_results': [],
                'processing_steps': []
            }
            
            # Step 1: Extract content (if not already done)
            if not status['extraction_done']:
                # Check for exit request before extraction
                if exit_manager.is_exit_requested():
                    raise GracefulExit("Exit requested during extraction")
                
                logger.info(f"Starting extraction for: {file_path.name}")
                extraction_start = time.time()
                
                try:
                    extracted_data = extractor.extract_all(file_path, output_dir)
                    # Merge extracted data with initialized result
                    extraction_result.update(extracted_data)
                    # Ensure all required keys exist
                    if 'combined_pages' not in extraction_result:
                        extraction_result['combined_pages'] = {}
                    if 'ocr_results' not in extraction_result:
                        extraction_result['ocr_results'] = []
                    if 'processing_steps' not in extraction_result:
                        extraction_result['processing_steps'] = []
                    extraction_result['processing_steps'].append('extraction')
                    
                    extraction_time = time.time() - extraction_start
                    logger.info(f"Extraction completed for {file_path.name} in {extraction_time:.2f}s")
                except Exception as e:
                    logger.error(f"Extraction failed for {file_path.name}: {e}")
                    raise
            else:
                logger.info(f"Extraction already completed for {file_path.name} - skipping")
                # Load existing extraction results
                extraction_result['images'] = list(output_dir.glob("*.png")) + list(output_dir.glob("*.jpg"))
                # Try to load existing text
                text_files = list(output_dir.glob("*_text.txt"))
                if text_files:
                    try:
                        with open(text_files[0], 'r', encoding='utf-8') as f:
                            extraction_result['text'] = f.read()
                    except Exception as e:
                        logger.warning(f"Failed to load existing text for {file_path.name}: {e}")
                # Ensure all required keys exist
                if 'combined_pages' not in extraction_result:
                    extraction_result['combined_pages'] = {}
                if 'ocr_results' not in extraction_result:
                    extraction_result['ocr_results'] = []
                if 'processing_steps' not in extraction_result:
                    extraction_result['processing_steps'] = []
            
            # Step 2: Process text through enhanced pipeline (if we have text and not already done)
            if extraction_result['text'] and not status['enhanced_text_processing_done']:
                try:
                    logger.info(f"Processing text through enhanced pipeline for {file_path.name}")
                    processed_data = self.text_cleaner.process_text(
                        extraction_result['text'], str(file_path.name)
                    )
                    
                    # Save processed text and metadata
                    output_path = output_dir / f"{file_path.stem}_processed"
                    text_path, metadata_path = self.text_cleaner.save_processed_text(processed_data, output_path)
                    
                    # Update extraction result with processed text
                    extraction_result['text'] = processed_data['cleaned_text']
                    extraction_result['metadata'] = processed_data['metadata']
                    extraction_result['structure'] = processed_data['structure']
                    extraction_result['categories'] = processed_data['categories']
                    extraction_result['statistics'] = processed_data['statistics']
                    extraction_result['processing_steps'].append('enhanced_text_processing')
                    
                    # Log processing results
                    stats = processed_data['statistics']
                    logger.info(f"Enhanced text processing completed for {file_path.name}")
                    logger.info(f"  - Words: {stats['word_count']}")
                    logger.info(f"  - Chapters: {stats['chapter_count']}")
                    logger.info(f"  - Sections: {stats['section_count']}")
                    logger.info(f"  - Categories: {stats['category_count']}")
                    
                    if processed_data['metadata']:
                        metadata = processed_data['metadata']
                        if metadata.title:
                            logger.info(f"  - Title: {metadata.title}")
                        if metadata.author:
                            logger.info(f"  - Author: {metadata.author}")
                        if metadata.isbn:
                            logger.info(f"  - ISBN: {metadata.isbn}")
                    
                    if processed_data['categories']:
                        categories = list(processed_data['categories'].keys())
                        logger.info(f"  - Categories: {', '.join(categories)}")
                        
                except Exception as e:
                    logger.warning(f"Enhanced text processing failed for {file_path.name}: {e}")
                    # Fall back to basic text cleaning
                    try:
                        extraction_result['text'] = self.text_cleaner._clean_text(extraction_result['text'])
                        extraction_result['processing_steps'].append('basic_text_cleaning')
                    except Exception as e2:
                        logger.warning(f"Basic text cleaning also failed for {file_path.name}: {e2}")
                        # Continue with uncleaned text
            elif status['enhanced_text_processing_done']:
                logger.info(f"Enhanced text processing already completed for {file_path.name} - skipping")
                # Load existing processed data
                processed_text_files = list(output_dir.glob("*_processed.txt"))
                processed_metadata_files = list(output_dir.glob("*_processed.json"))
                
                if processed_text_files:
                    try:
                        with open(processed_text_files[0], 'r', encoding='utf-8') as f:
                            extraction_result['text'] = f.read()
                    except Exception as e:
                        logger.warning(f"Failed to load existing processed text for {file_path.name}: {e}")
                
                if processed_metadata_files:
                    try:
                        import json
                        with open(processed_metadata_files[0], 'r', encoding='utf-8') as f:
                            metadata_data = json.load(f)
                            extraction_result['metadata'] = metadata_data.get('metadata')
                            extraction_result['structure'] = metadata_data.get('structure')
                            extraction_result['categories'] = metadata_data.get('categories')
                            extraction_result['statistics'] = metadata_data.get('statistics')
                    except Exception as e:
                        logger.warning(f"Failed to load existing processed metadata for {file_path.name}: {e}")
            
            # Step 3: Combine page fragments (if not already done and we have images)
            if extraction_result['images'] and not status['combination_done']:
                logger.info(f"Combining page fragments for {file_path.name}")
                combine_start = time.time()
                
                try:
                    combined_pages = self.page_combiner.combine_page_fragments(output_dir)
                    if combined_pages:
                        logger.info(f"Successfully combined {len(combined_pages)} pages for {file_path.name}")
                        extraction_result['combined_pages'] = combined_pages
                        extraction_result['processing_steps'].append('page_combination')
                        
                        # Clean up individual fragments to save space
                        self._cleanup_individual_fragments(output_dir, combined_pages)
                    else:
                        logger.info(f"No page fragments to combine for {file_path.name}")
                except Exception as e:
                    logger.warning(f"Page combination failed for {file_path.name}: {e}")
                    combined_pages = {}
                
                combine_time = time.time() - combine_start
            elif status['combination_done']:
                logger.info(f"Page combination already completed for {file_path.name} - skipping")
                # Load existing combined pages
                combined_files = list(output_dir.glob("*_combined.png"))
                extraction_result['combined_pages'] = {f.stem: f for f in combined_files}
                # Ensure processing_steps is initialized
                if 'processing_steps' not in extraction_result:
                    extraction_result['processing_steps'] = []
            
            # Step 4: Process images with OCR (if not already done and OCR is enabled)
            if self.config.get('ocr', {}).get('enabled', True) and not status['ocr_done']:
                # Check for exit request before OCR
                if exit_manager.is_exit_requested():
                    raise GracefulExit("Exit requested during OCR processing")
                
                logger.info(f"Processing images with OCR for {file_path.name}")
                ocr_start = time.time()
                ocr_results = []
                
                # Use combined pages if available, otherwise use individual images
                images_to_process = []
                if extraction_result['combined_pages']:
                    # Use combined pages for better text flow
                    images_to_process = list(extraction_result['combined_pages'].values())
                    logger.info(f"Using {len(images_to_process)} combined pages for OCR")
                elif extraction_result['images']:
                    # Use individual images (no combination needed)
                    images_to_process = extraction_result['images']
                    logger.info(f"Using {len(images_to_process)} individual images for OCR (no combination needed)")
                
                if not images_to_process:
                    logger.warning(f"No images available for OCR processing for {file_path.name}")
                
                # Process images with progress bar and exit checking
                pbar = tqdm(total=len(images_to_process), desc=f"OCR Processing {file_path.name}", unit="image")
                exit_manager.register_progress_bar(pbar)
                
                try:
                    for i, img_path in enumerate(images_to_process):
                        # Check for exit request before each image
                        if exit_manager.is_exit_requested():
                            logger.info(f"Exit requested during OCR processing of {file_path.name}")
                            break
                        
                        try:
                            pbar.set_postfix({'Current': img_path.name})
                            
                            # Use timeout for OCR processing
                            ocr_timeout = self.config.get('ocr', {}).get('timeout_seconds', 30)
                            ocr_result = self._extract_text_with_timeout(img_path, ocr_timeout)
                            
                            # Handle both single OCR (string) and multi-OCR (dict) results
                            if isinstance(ocr_result, dict):
                                # Multi-OCR result
                                ocr_text = ocr_result.get('final_text', '')
                                confidence = ocr_result.get('confidence', 0.0)
                                engine_results = ocr_result.get('engine_results', {})
                                consensus_method = ocr_result.get('consensus_method', 'unknown')
                                
                                if ocr_text:
                                    ocr_results.append({
                                        'image_path': str(img_path),
                                        'ocr_text': ocr_text,
                                        'confidence': confidence,
                                        'consensus_method': consensus_method,
                                        'engine_results': engine_results
                                    })
                                    pbar.set_postfix({
                                        'Success': f"{len(ocr_results)}/{i+1}", 
                                        'Chars': len(ocr_text),
                                        'Conf': f"{confidence:.2f}",
                                        'Method': consensus_method
                                    })
                                else:
                                    pbar.set_postfix({'Success': f"{len(ocr_results)}/{i+1}", 'No Text': True})
                            else:
                                # Single OCR result (string)
                                ocr_text = ocr_result
                                if ocr_text:
                                    ocr_results.append({
                                        'image_path': str(img_path),
                                        'ocr_text': ocr_text
                                    })
                                    pbar.set_postfix({'Success': f"{len(ocr_results)}/{i+1}", 'Chars': len(ocr_text)})
                                else:
                                    pbar.set_postfix({'Success': f"{len(ocr_results)}/{i+1}", 'No Text': True})
                        except TimeoutError:
                            logger.warning(f"OCR timeout for {img_path.name}")
                            pbar.set_postfix({'Timeout': True})
                        except Exception as e:
                            logger.warning(f"OCR failed for {img_path.name}: {e}")
                            pbar.set_postfix({'Error': True})
                        finally:
                            pbar.update(1)
                finally:
                    pbar.close()
                
                ocr_time = time.time() - ocr_start
                extraction_result['ocr_results'] = ocr_results
                extraction_result['processing_steps'].append('ocr')
                logger.info(f"OCR completed for {file_path.name}: {len(ocr_results)}/{len(images_to_process)} images processed in {ocr_time:.2f}s")
                
                # Save OCR results
                ocr_results_path = output_dir / f"{file_path.stem}_ocr_results.json"
                try:
                    import json
                    with open(ocr_results_path, 'w', encoding='utf-8') as f:
                        json.dump(ocr_results, f, indent=2, ensure_ascii=False)
                    logger.info(f"OCR processing completed: {len(ocr_results)} results saved")
                except Exception as e:
                    logger.warning(f"Failed to save OCR results: {e}")
            elif status['ocr_done']:
                logger.info(f"OCR already completed for {file_path.name} - skipping")
                # Load existing OCR results
                ocr_files = list(output_dir.glob("*_ocr_results.json"))
                if ocr_files:
                    try:
                        import json
                        with open(ocr_files[0], 'r', encoding='utf-8') as f:
                            loaded_results = json.load(f)
                            extraction_result['ocr_results'] = loaded_results
                            logger.info(f"Loaded {len(loaded_results)} existing OCR results for {file_path.name}")
                    except Exception as e:
                        logger.warning(f"Failed to load existing OCR results for {file_path.name}: {e}")
                        extraction_result['ocr_results'] = []
                else:
                    extraction_result['ocr_results'] = []
                    logger.warning(f"No OCR results file found for {file_path.name} despite OCR being marked as done")
                
                # Ensure processing_steps is initialized
                if 'processing_steps' not in extraction_result:
                    extraction_result['processing_steps'] = []
                
                # Ensure OCR results are saved (in case file was empty or missing)
                if extraction_result.get('ocr_results'):
                    ocr_results_path = output_dir / f"{file_path.stem}_ocr_results.json"
                    try:
                        with open(ocr_results_path, 'w', encoding='utf-8') as f:
                            json.dump(extraction_result['ocr_results'], f, indent=2, ensure_ascii=False)
                        logger.info(f"Ensured OCR results are saved: {len(extraction_result['ocr_results'])} results")
                    except Exception as e:
                        logger.warning(f"Failed to save OCR results for {file_path.name}: {e}")
            
            # Step 5: Process images (if we have images and image processing is enabled)
            if (extraction_result.get('images') and 
                self.config.get('image_processing', {}).get('extract_images', True)):
                try:
                    logger.info(f"Processing images for {file_path.name}")
                    image_start = time.time()
                    
                    # Process images through the image processor
                    processed_images = self.image_processor.process_images(
                        extraction_result['images'], output_dir
                    )
                    
                    # Add processed images to extraction result
                    extraction_result['processed_images'] = processed_images
                    extraction_result['processing_steps'].append('image_processing')
                    
                    # Log image processing results
                    if processed_images:
                        summary = self.image_processor.get_processing_summary(processed_images)
                        logger.info(f"Image processing completed for {file_path.name}")
                        logger.info(f"  - Processed: {summary.get('total_images', 0)} images")
                        logger.info(f"  - Compression: {summary.get('compression_ratio', 0):.1%}")
                        logger.info(f"  - Categories: {list(summary.get('categories', {}).keys())}")
                        logger.info(f"  - Average quality: {summary.get('average_quality_score', 0):.2f}")
                    
                    image_time = time.time() - image_start
                    logger.info(f"Image processing completed in {image_time:.2f}s")
                    
                except Exception as e:
                    logger.warning(f"Image processing failed for {file_path.name}: {e}")
            
            # Step 6: Save final text with quality processing (if not already done)
            if not status['text_saved']:
                # Combine extracted text and OCR results
                final_text = extraction_result['text'] or ""
                
                if extraction_result['ocr_results']:
                    ocr_text = "\n\n".join([result['ocr_text'] for result in extraction_result['ocr_results']])
                    if final_text:
                        final_text += "\n\n" + ocr_text
                    else:
                        final_text = ocr_text
                
                if final_text:
                    # Apply text quality processing
                    logger.info(f"Applying text quality processing to {file_path.name}")
                    try:
                        improved_text, quality_score = self.text_quality_processor.process_text_quality(final_text, "combined")
                        
                        # Log quality assessment results
                        logger.info(f"Text quality assessment for {file_path.name}:")
                        logger.info(f"  - Overall score: {quality_score.overall_score:.3f}")
                        logger.info(f"  - Readability: {quality_score.readability_score:.3f}")
                        logger.info(f"  - Spelling: {quality_score.spelling_score:.3f}")
                        logger.info(f"  - Grammar: {quality_score.grammar_score:.3f}")
                        logger.info(f"  - Coherence: {quality_score.coherence_score:.3f}")
                        logger.info(f"  - Word quality: {quality_score.word_quality_score:.3f}")
                        logger.info(f"  - Corrections applied: {len(quality_score.corrections_applied)}")
                        
                        # Save original text
                        text_path = output_dir / f"{file_path.stem}_text.txt"
                        try:
                            with open(text_path, 'w', encoding='utf-8') as f:
                                f.write(final_text)
                            logger.info(f"Saved original text to {text_path} ({len(final_text)} chars)")
                        except Exception as e:
                            logger.error(f"Failed to save original text: {e}")
                        
                        # Save improved text
                        improved_text_path = output_dir / f"{file_path.stem}_processed.txt"
                        try:
                            with open(improved_text_path, 'w', encoding='utf-8') as f:
                                f.write(improved_text)
                            logger.info(f"Saved improved text to {improved_text_path} ({len(improved_text)} chars)")
                        except Exception as e:
                            logger.error(f"Failed to save improved text: {e}")
                        
                        # Save quality assessment results
                        quality_path = output_dir / f"{file_path.stem}_quality_assessment.json"
                        try:
                            quality_data = {
                                'overall_score': quality_score.overall_score,
                                'readability_score': quality_score.readability_score,
                                'spelling_score': quality_score.spelling_score,
                                'grammar_score': quality_score.grammar_score,
                                'coherence_score': quality_score.coherence_score,
                                'word_quality_score': quality_score.word_quality_score,
                                'confidence': quality_score.confidence,
                                'issues': quality_score.issues,
                                'corrections_applied': quality_score.corrections_applied,
                                'should_use_text': self.text_quality_processor.should_use_text(quality_score)
                            }
                            with open(quality_path, 'w', encoding='utf-8') as f:
                                json.dump(quality_data, f, indent=2, ensure_ascii=False)
                            logger.info(f"Saved quality assessment to {quality_path}")
                        except Exception as e:
                            logger.error(f"Failed to save quality assessment: {e}")
                        
                        # Update extraction result with quality information
                        extraction_result['quality_assessment'] = quality_data
                        extraction_result['processing_steps'].append('text_quality_processing')
                        extraction_result['processing_steps'].append('text_saving')
                        
                    except Exception as e:
                        logger.warning(f"Text quality processing failed for {file_path.name}: {e}")
                        # Fallback to saving original text without quality processing
                        text_path = output_dir / f"{file_path.stem}_text.txt"
                        try:
                            with open(text_path, 'w', encoding='utf-8') as f:
                                f.write(final_text)
                            logger.info(f"Saved text without quality processing to {text_path} ({len(final_text)} chars)")
                            extraction_result['processing_steps'].append('text_saving')
                        except Exception as save_error:
                            logger.error(f"Failed to save text: {save_error}")
                else:
                    logger.warning(f"No text content to save for {file_path.name}")
            
            # Save metadata
            metadata_path = metadata_dir / f"{file_path.stem}_metadata.json"
            metadata = {
                'file_path': str(file_path),
                'processing_time': time.time() - start_time,
                'text_length': len(extraction_result.get('text', '')),
                'images_count': len(extraction_result.get('images', [])),
                'combined_pages_count': len(extraction_result.get('combined_pages', {})),
                'ocr_results_count': len(extraction_result.get('ocr_results', [])),
                'processing_steps': extraction_result.get('processing_steps', []),
                'quality_assessment': extraction_result.get('quality_assessment', {})
            }
            try:
                import json
                with open(metadata_path, 'w') as f:
                    json.dump(metadata, f, indent=2)
            except Exception as e:
                logger.warning(f"Failed to save metadata for {file_path.name}: {e}")
            
            processing_time = time.time() - start_time
            
            # Ensure processing_steps is always initialized
            if 'processing_steps' not in extraction_result:
                extraction_result['processing_steps'] = []
            
            result = {
                'file_path': str(file_path),
                'success': True,
                'processing_time': processing_time,
                'text_length': len(extraction_result.get('text', '')),
                'images_count': len(extraction_result.get('images', [])),
                'combined_pages_count': len(extraction_result.get('combined_pages', {})),
                'ocr_results_count': len(extraction_result.get('ocr_results', [])),
                'output_dir': str(output_dir),
                'metadata_path': str(metadata_path),
                'quality_assessment': extraction_result.get('quality_assessment', {})
            }
            
            logger.info(f"Successfully processed {file_path.name} in {processing_time:.2f}s")
            return result
            
        except GracefulExit as e:
            processing_time = time.time() - start_time
            logger.info(f"Graceful exit during processing of {file_path.name} after {processing_time:.2f}s: {e}")
            return {
                'file_path': str(file_path),
                'success': False,
                'error': 'Graceful exit requested',
                'processing_time': processing_time,
                'graceful_exit': True
            }
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"Error processing {file_path.name} after {processing_time:.2f}s: {e}")
            
            # Get OCR engine status for debugging
            try:
                ocr_status = self.ocr_processor.get_engine_status()
                logger.debug(f"OCR engine status: {ocr_status}")
            except Exception as status_error:
                logger.debug(f"Could not get OCR status: {status_error}")
            
            return {
                'file_path': str(file_path),
                'success': False,
                'error': str(e),
                'processing_time': processing_time
            }
    
    def _extract_text_with_timeout(self, image_path: Path, timeout_seconds: int) -> str:
        """
        Extract text from image with timeout protection.
        
        Args:
            image_path: Path to the image
            timeout_seconds: Timeout in seconds
            
        Returns:
            Extracted text or empty string on timeout
        """
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(self.ocr_processor.extract_text, image_path)
                return future.result(timeout=timeout_seconds)
        except TimeoutError:
            logger.warning(f"OCR timeout after {timeout_seconds}s for {image_path.name}")
            raise TimeoutError(f"OCR processing timed out after {timeout_seconds} seconds")
        except Exception as e:
            logger.warning(f"OCR error for {image_path.name}: {e}")
            raise
    
    def process_batch(self, documents: List[Path]) -> List[Dict]:
        """
        Process a batch of documents in parallel.
        
        Args:
            documents: List of document paths to process
            
        Returns:
            List of processing results
        """
        max_workers = self.config.get('max_workers', 4)
        results = []
        
        logger.info(f"Processing batch of {len(documents)} documents with {max_workers} workers")
        
        executor = ThreadPoolExecutor(max_workers=max_workers)
        exit_manager.register_executor(executor)
        
        try:
            # Submit all tasks
            future_to_doc = {
                executor.submit(self.process_document, doc): doc 
                for doc in documents
            }
            
            # Process completed tasks with progress bar
            pbar = tqdm(total=len(documents), desc="Processing documents")
            exit_manager.register_progress_bar(pbar)
            
            try:
                for future in as_completed(future_to_doc):
                    # Check for exit request
                    if exit_manager.is_exit_requested():
                        logger.info("Exit requested during batch processing")
                        # Cancel remaining futures
                        for f in future_to_doc:
                            if not f.done():
                                f.cancel()
                        break
                    
                    try:
                        result = future.result(timeout=1.0)  # Short timeout to check exit
                        results.append(result)
                        pbar.update(1)
                        
                        # Update progress bar description
                        if result['success']:
                            pbar.set_postfix({
                                'Success': f"{sum(1 for r in results if r['success'])}/{len(results)}"
                            })
                        else:
                            pbar.set_postfix({
                                'Failed': f"{sum(1 for r in results if not r['success'])}/{len(results)}"
                            })
                    except CancelledError:
                        logger.info("Task cancelled due to exit request")
                        break
                    except TimeoutError:
                        # Continue checking for exit
                        continue
                    except Exception as e:
                        logger.error(f"Error getting future result: {e}")
                        results.append({
                            'file_path': str(future_to_doc[future]),
                            'success': False,
                            'error': str(e)
                        })
                        pbar.update(1)
            finally:
                pbar.close()
        
        finally:
            # Shutdown executor
            executor.shutdown(wait=False, cancel_futures=True)
        
        return results
    
    def run(self, input_dir: Optional[Path] = None, force_reprocess: bool = False) -> Dict:
        """
        Run the complete document processing pipeline.
        
        Args:
            input_dir: Input directory (overrides config)
            force_reprocess: If True, reprocess all documents
            
        Returns:
            Summary of processing results
        """
        # Determine input directory
        if input_dir is None:
            input_dir = Path(self.config['input_dir'])
        
        logger.info(f"Starting document processing from: {input_dir}")
        if force_reprocess:
            logger.info("Force reprocessing enabled - will process all documents")
        
        # Validate input directory
        if not input_dir.exists():
            logger.error(f"Input directory does not exist: {input_dir}")
            logger.error("Please check your configuration or use the setup script:")
            logger.error("  python setup_custom_path.py setup")
            return {
                'total_documents': 0,
                'processed': 0,
                'failed': 0,
                'total_time': 0,
                'error': f"Input directory not found: {input_dir}"
            }
        
        if not input_dir.is_dir():
            logger.error(f"Input path is not a directory: {input_dir}")
            return {
                'total_documents': 0,
                'processed': 0,
                'failed': 0,
                'total_time': 0,
                'error': f"Input path is not a directory: {input_dir}"
            }
        
        # Test directory access
        try:
            test_file = next(input_dir.iterdir(), None)
            if test_file is None:
                logger.warning(f"Input directory is empty: {input_dir}")
        except PermissionError:
            logger.error(f"Permission denied accessing directory: {input_dir}")
            return {
                'total_documents': 0,
                'processed': 0,
                'failed': 0,
                'total_time': 0,
                'error': f"Permission denied: {input_dir}"
            }
        except Exception as e:
            logger.error(f"Error accessing directory {input_dir}: {e}")
            return {
                'total_documents': 0,
                'processed': 0,
                'failed': 0,
                'total_time': 0,
                'error': f"Access error: {e}"
            }
        
        # Find documents
        documents = self.find_documents(input_dir, force_reprocess)
        logger.info(f"Found {len(documents)} documents to process")
        
        if not documents:
            logger.warning("No documents found to process")
            return {
                'total_documents': 0,
                'processed': 0,
                'failed': 0,
                'total_time': 0
            }
        
        # Process documents in batches
        batch_size = self.config.get('batch_size', 10)
        all_results = []
        start_time = time.time()
        
        for i in range(0, len(documents), batch_size):
            # Check for exit request before starting new batch
            if exit_manager.is_exit_requested():
                logger.info("Exit requested before starting new batch")
                break
            
            batch = documents[i:i + batch_size]
            logger.info(f"Processing batch {i//batch_size + 1}/{(len(documents) + batch_size - 1)//batch_size}")
            
            batch_results = self.process_batch(batch)
            all_results.extend(batch_results)
            
            # Check if any documents had graceful exits
            graceful_exits = [r for r in batch_results if r.get('graceful_exit', False)]
            if graceful_exits:
                logger.info(f"Graceful exit detected in batch, stopping processing")
                break
        
        total_time = time.time() - start_time
        
        # Generate summary
        successful = [r for r in all_results if r['success']]
        failed = [r for r in all_results if not r['success']]
        
        summary = {
            'total_documents': len(documents),
            'processed': len(successful),
            'failed': len(failed),
            'total_time': total_time,
            'average_time_per_document': total_time / len(documents) if documents else 0,
            'success_rate': len(successful) / len(documents) if documents else 0,
            'failed_files': [r['file_path'] for r in failed],
            'total_text_length': sum(r.get('text_length', 0) for r in successful),
            'total_images': sum(r.get('images_count', 0) for r in successful)
        }
        
        logger.info(f"Processing complete. Summary: {summary}")
        return summary
