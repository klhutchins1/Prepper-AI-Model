"""
Quorum Document Processor - Makes decisions about which extraction method is best.
This processor only handles quorum decisions, not the full document processing pipeline.
"""

import logging
import time
import json
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import warnings
import os

# Suppress PyTorch warnings
warnings.filterwarnings("ignore", message=".*pin_memory.*")
warnings.filterwarnings("ignore", message=".*CUDA.*")

logger = logging.getLogger(__name__)


class QuorumDecision:
    """Represents the quorum decision with selected text and metadata."""
    
    def __init__(self, selected_text: str, selected_method: str, confidence: float, 
                 agreement_ratio: float, method_results: Dict[str, Any], 
                 consensus_reasoning: str, quality_metrics: Dict[str, float]):
        self.selected_text = selected_text
        self.selected_method = selected_method
        self.confidence = confidence
        self.agreement_ratio = agreement_ratio
        self.method_results = method_results
        self.consensus_reasoning = consensus_reasoning
        self.quality_metrics = quality_metrics


class ExtractionResult:
    """Represents the result of text extraction from a single method."""
    
    def __init__(self, text: str, method: str, quality_score: float, metadata: Dict[str, Any]):
        self.text = text
        self.method = method
        self.quality_score = quality_score
        self.metadata = metadata


class QuorumDocumentProcessor:
    """Quorum document processor that only makes decisions about which extraction method is best."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize quorum document processor.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Processing settings
        self.max_workers = self.config.get('max_workers', 4)
        self.batch_size = self.config.get('batch_size', 10)
        
        # Initialize text quality processor for evaluation
        try:
            from .text_processor.text_quality_processor import TextQualityProcessor
            self.text_processor = TextQualityProcessor(self.config)
        except ImportError:
            logger.warning("Text quality processor not available")
            self.text_processor = None
        
        logger.info("Quorum document processor initialized successfully")
    
    def evaluate_and_select_best_text(self, file_path: Path, output_dir: Path) -> QuorumDecision:
        """
        Evaluate existing extracted text files and select the best one.
        
        Args:
            file_path: Path to the original document
            output_dir: Directory containing extracted text files
            
        Returns:
            QuorumDecision with the best selected text
        """
        try:
            # Look for existing extracted text files
            extracted_texts = self._load_extracted_texts(output_dir)
            
            if not extracted_texts:
                logger.warning(f"No extracted text files found in {output_dir}")
                return QuorumDecision(
                    selected_text="",
                    selected_method='none',
                    confidence=0.0,
                    agreement_ratio=0.0,
                    method_results={},
                    consensus_reasoning="No extracted text files found",
                    quality_metrics={'overall_score': 0.0}
                )
            
            # Evaluate each method's text quality
            method_results = {}
            quality_scores = {}
            
            for method, text in extracted_texts.items():
                if text and len(text.strip()) > 0:
                    # Evaluate text quality
                    if self.text_processor:
                        quality_report = self.text_processor._assess_text_quality(text)
                        quality_score = quality_report.overall_score
                    else:
                        # Fallback quality assessment
                        quality_score = self._simple_quality_assessment(text)
                    
                    quality_scores[method] = quality_score
                    method_results[method] = ExtractionResult(
                    text=text,
                        method=method,
                        quality_score=quality_score,
                        metadata={
                            'text_length': len(text),
                            'word_count': len(text.split()),
                            'quality_score': quality_score
                        }
                    )
                    
                    logger.info(f"{method} quality score: {quality_score:.3f}")
            
            # Select the best method
            if not quality_scores:
                logger.warning("No valid text found from any method")
                return QuorumDecision(
                    selected_text="",
                    selected_method='none',
                    confidence=0.0,
                    agreement_ratio=0.0,
                    method_results=method_results,
                    consensus_reasoning="No valid text found from any method",
                    quality_metrics={'overall_score': 0.0}
                )
            
            # Find the method with the highest quality score
            best_method = max(quality_scores, key=quality_scores.get)
            best_score = quality_scores[best_method]
            best_text = method_results[best_method].text
            
            # Calculate confidence based on score difference
            if len(quality_scores) > 1:
                scores = list(quality_scores.values())
                scores.sort(reverse=True)
                confidence = (scores[0] - scores[1]) / max(scores[0], 0.1)  # Avoid division by zero
                confidence = min(confidence, 1.0)  # Cap at 1.0
            else:
                confidence = best_score
            
            # Calculate agreement ratio (how many methods produced similar quality results)
            agreement_threshold = 0.1  # 10% difference threshold
            agreements = 0
            for score in quality_scores.values():
                if abs(score - best_score) <= agreement_threshold:
                    agreements += 1
            agreement_ratio = agreements / len(quality_scores)
            
            logger.info(f"Quorum evaluation completed:")
            logger.info(f"   Best method: {best_method}")
            logger.info(f"   Best score: {best_score:.3f}")
            logger.info(f"   Confidence: {confidence:.3f}")
            logger.info(f"   Agreement ratio: {agreement_ratio:.3f}")
            
            return QuorumDecision(
                selected_text=best_text,
                selected_method=best_method,
                confidence=confidence,
                agreement_ratio=agreement_ratio,
                method_results=method_results,
                consensus_reasoning=f"Selected {best_method} with highest quality score ({best_score:.3f})",
                quality_metrics={'overall_score': best_score}
            )
            
        except Exception as e:
            logger.error(f"Quorum evaluation failed: {e}")
            return QuorumDecision(
                selected_text="",
                selected_method='error',
                confidence=0.0,
                agreement_ratio=0.0,
                method_results={},
                consensus_reasoning=f"Evaluation error: {e}",
                quality_metrics={'overall_score': 0.0}
            )
    
    def _load_extracted_texts(self, output_dir: Path) -> Dict[str, str]:
        """Load extracted text files from the output directory."""
        extracted_texts = {}
        
        # Look for extracted text files with various naming patterns
        # The files are named like: DocumentName_pdf_extractor.txt, DocumentName_marker.txt, etc.
        text_file_patterns = [
            ("*_pdf_extractor.txt", "pdf_extractor"),
            ("*_marker.txt", "marker"),
            ("*_ocr_extractor.txt", "ocr_extractor"),
            ("*_combined.txt", "combined"),
            ("pdf_extracted.txt", "pdf_extractor"),
            ("marker_extracted.txt", "marker"),
            ("ocr_extracted.txt", "ocr_extractor"),
            ("combined_extracted.txt", "combined")
        ]
        
        for pattern, method in text_file_patterns:
            matching_files = list(output_dir.glob(pattern))
            if matching_files:
                file_path = matching_files[0]  # Take the first match
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        text = f.read().strip()
                        if text:
                            extracted_texts[method] = text
                            logger.info(f"Loaded {method} text from {file_path.name}: {len(text)} characters")
                except Exception as e:
                    logger.warning(f"Failed to load {method} text from {file_path}: {e}")
        
        return extracted_texts
    
    def _simple_quality_assessment(self, text: str) -> float:
        """Simple quality assessment when text processor is not available."""
        if not text:
            return 0.0
        
        # Basic quality metrics
        word_count = len(text.split())
        char_count = len(text)
        sentence_count = text.count('.') + text.count('!') + text.count('?')
        
        # Calculate basic quality score
        if word_count == 0:
            return 0.0
        
        # Word length factor
        avg_word_length = char_count / word_count
        word_length_score = min(avg_word_length / 5.0, 1.0)  # Optimal around 5 chars
        
        # Sentence length factor
        if sentence_count > 0:
            avg_sentence_length = word_count / sentence_count
            sentence_length_score = min(avg_sentence_length / 20.0, 1.0)  # Optimal around 20 words
        else:
            sentence_length_score = 0.5
        
        # Text length factor
        length_score = min(word_count / 100.0, 1.0)  # Prefer longer texts
        
        # Combined score
        quality_score = (word_length_score * 0.3 + 
                        sentence_length_score * 0.3 + 
                        length_score * 0.4)
        
        return quality_score
    
    def _save_final_result_for_rag(self, file_path: Path, output_dir: Path, quorum_decision: QuorumDecision):
        """Save the final result for RAG system consumption."""
        try:
            # Save the final selected text as the main output for RAG
            final_output_path = output_dir / f"{file_path.stem}_RAG_READY.txt"
            with open(final_output_path, 'w', encoding='utf-8') as f:
                f.write(quorum_decision.selected_text)
            
            # Save processing metadata for RAG
            metadata = {
                'file_path': str(file_path),
                'selected_method': quorum_decision.selected_method,
                'confidence': quorum_decision.confidence,
                'agreement_ratio': quorum_decision.agreement_ratio,
                'consensus_reasoning': quorum_decision.consensus_reasoning,
                'quality_metrics': quorum_decision.quality_metrics,
                'method_results': {
                    method: {
                        'text_length': len(result.text),
                        'quality_score': result.quality_score,
                        'metadata': result.metadata
                    }
                    for method, result in quorum_decision.method_results.items()
                },
                'processing_timestamp': time.time(),
                'rag_ready': True
            }
            
            metadata_path = output_dir / f"{file_path.stem}_RAG_METADATA.json"
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Final result saved for RAG:")
            logger.info(f"   Main text: {final_output_path}")
            logger.info(f"   Metadata: {metadata_path}")
            logger.info(f"   Selected method: {quorum_decision.selected_method}")
            logger.info(f"   Text length: {len(quorum_decision.selected_text)} characters")
            
        except Exception as e:
            logger.error(f"Failed to save final result for RAG: {e}")
    
    def process_batch(self, input_dir: Path, output_dir: Path) -> List[QuorumDecision]:
        """
        Process a batch of documents using quorum decisions.
        
        Args:
            input_dir: Directory containing processed document subdirectories
            output_dir: Directory to save processed content
            
        Returns:
            List of quorum decisions
        """
        logger.info(f"[QUORUM_BATCH] Starting quorum batch processing of {input_dir}")
        
        # Find all subdirectories that contain processed documents
        # Each subdirectory should contain extracted text files
        subdirs_to_process = []
        
        for subdir in input_dir.iterdir():
            if subdir.is_dir() and not subdir.name.startswith('.'):
                # Check if this subdirectory contains extracted text files
                text_files = list(subdir.glob("*_pdf_extractor.txt")) + list(subdir.glob("*_marker.txt")) + list(subdir.glob("*_ocr_extractor.txt"))
                if text_files:
                    subdirs_to_process.append(subdir)
        
        logger.info(f"[FOUND] Found {len(subdirs_to_process)} processed document directories to evaluate")
        
        results = []
        
        # Process subdirectories in batches
        for i in range(0, len(subdirs_to_process), self.batch_size):
            batch = subdirs_to_process[i:i + self.batch_size]
            logger.info(f"[BATCH] Processing batch {i//self.batch_size + 1}: {len(batch)} directories")
            
            for subdir in batch:
                try:
                    # Create a dummy file path for the original document (for naming purposes)
                    # Extract the original filename from the subdirectory name
                    original_filename = subdir.name
                    if original_filename.endswith('.pdf') or original_filename.endswith('.epub'):
                        file_path = Path(original_filename)
                    else:
                        # If the subdirectory name doesn't have an extension, assume it's a PDF
                        file_path = Path(f"{original_filename}.pdf")
                    
                    # Only do quorum evaluation, not full processing
                    quorum_decision = self.evaluate_and_select_best_text(file_path, subdir)
                    
                    # Save the final result for RAG
                    self._save_final_result_for_rag(file_path, subdir, quorum_decision)
                    
                    results.append(quorum_decision)
                    
                    logger.info(f"[SUCCESS] Quorum processing completed for {subdir.name}")
                    logger.info(f"   Selected method: {quorum_decision.selected_method}")
                    logger.info(f"   Confidence: {quorum_decision.confidence:.3f}")
                    logger.info(f"   Agreement ratio: {quorum_decision.agreement_ratio:.3f}")
                    
                except Exception as e:
                    logger.error(f"[ERROR] Failed to process {subdir.name}: {e}")
                    # Add fallback result
                    results.append(QuorumDecision(
                        selected_text="",
                        selected_method='error',
                        confidence=0.0,
                        agreement_ratio=0.0,
                        method_results={},
                        consensus_reasoning=f"Processing error: {e}",
                        quality_metrics={'overall_score': 0.0}
                    ))
        
        # Save batch summary
        self._save_batch_summary(output_dir, results)
        
        logger.info(f"[SUCCESS] Quorum batch processing completed: {len(results)} files processed")
        return results
    
    def _save_batch_summary(self, output_dir: Path, results: List[QuorumDecision]):
        """Save quorum batch processing summary."""
        try:
            summary = {
                'total_files': len(results),
                'successful': sum(1 for r in results if r.selected_method not in ['error', 'none', 'fallback']),
                'failed': sum(1 for r in results if r.selected_method in ['error', 'none']),
                'method_selections': {},
                'average_confidence': sum(r.confidence for r in results) / len(results) if results else 0.0,
                'total_text_length': sum(len(r.selected_text) for r in results),
                'rag_ready_files': sum(1 for r in results if r.selected_text and r.selected_method not in ['error', 'none'])
            }
            
            # Count method selections
            method_counts = {}
            for result in results:
                method = result.selected_method
                method_counts[method] = method_counts.get(method, 0) + 1
            
            summary['method_selections'] = method_counts
            
            summary_file = output_dir / "quorum_batch_summary.json"
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            
            logger.info(f"[SAVED] Quorum batch summary saved to {summary_file}")
            
            # Log summary statistics
            logger.info(f"[SUMMARY] Quorum Batch Processing Summary:")
            logger.info(f"   Total files: {summary['total_files']}")
            logger.info(f"   Successful: {summary['successful']}")
            logger.info(f"   Failed: {summary['failed']}")
            logger.info(f"   RAG ready: {summary['rag_ready_files']}")
            logger.info(f"   Method selections: {method_counts}")
            logger.info(f"   Average confidence: {summary['average_confidence']:.3f}")
            
        except Exception as e:
            logger.error(f"Error saving quorum batch summary: {e}")
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get quorum processing statistics."""
        stats = {
            'quorum_processor': {
                'enabled': True,
                'available': True,
                'text_processor_available': self.text_processor is not None
            },
            'configuration': {
                'max_workers': self.max_workers,
                'batch_size': self.batch_size
            }
        }
        
        return stats
