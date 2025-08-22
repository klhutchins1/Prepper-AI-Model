"""
Main entry point for Prepper-AI-Model document processing.
"""

import argparse
import logging
import sys
import json
from pathlib import Path

from exit_manager import exit_manager
from document_processor import DocumentProcessor
from quorum_document_processor import QuorumDocumentProcessor
from rag_data_cleaner import RAGDataCleaner
from cli import (
    print_banner, print_configuration, print_results, print_interruption_message,
    print_cleanup_message, print_startup_messages, print_initialization_success,
    print_initialization_error, print_input_directory_error, print_no_documents_found,
    print_documents_found, print_processing_failed, print_success_message,
    print_failure_summary
)

logger = logging.getLogger(__name__)


def setup_logging(level: str = 'INFO'):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('processing.log'),
            logging.StreamHandler(sys.stdout)
        ]
    )


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Process documents for Prepper-AI-Model')
    parser.add_argument('--input-dir', type=Path, help='Input directory containing documents')
    parser.add_argument('--config', type=Path, help='Configuration file path')
    parser.add_argument('--log-level', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    parser.add_argument('--max-workers', type=int, help='Maximum number of worker threads')
    parser.add_argument('--force-reprocess', action='store_true', help='Force reprocessing of all documents')
    parser.add_argument('--recursive', action='store_true', help='Recursively search input directory for documents')
    parser.add_argument('--skip-quorum', action='store_true', help='Skip quorum decision making (only do document processing)')
    parser.add_argument('--quorum-only', action='store_true', help='Only run quorum processing on existing processed files (skip document processing)')
    parser.add_argument('--skip-rag-cleaning', action='store_true', help='Skip RAG data cleaning step')
    
    args = parser.parse_args()
    
    # Print startup banner
    print_banner()
    
    # Setup logging
    setup_logging(args.log_level)
    
    # Load configuration
    config_path = args.config or Path('../config/default_config.json')
    config = {}
    
    if config_path.exists():
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load config from {config_path}: {e}")
    
    # Override config with command line arguments
    if args.max_workers:
        config['max_workers'] = args.max_workers
    if args.force_reprocess:
        config['force_reprocess'] = True
    
    # Initialize processors
    try:
        # Stage 1: Document processor for actual document processing
        doc_processor = None
        if not args.quorum_only:
            doc_processor = DocumentProcessor(config)
            logger.info("Document processor initialized for text/image extraction")
        
        # Stage 2: Quorum processor for decision making (optional)
        quorum_processor = None
        if not args.skip_quorum or args.quorum_only:
            quorum_processor = QuorumDocumentProcessor(config)
            logger.info("Quorum processor initialized for decision making")
        
        # Stage 3: RAG data cleaner for optimizing RAG-ready documents
        rag_cleaner = None
        if not args.skip_rag_cleaning:
            rag_cleaner = RAGDataCleaner(config.get('rag_cleaning', {}))
            logger.info("RAG data cleaner initialized for document optimization")
        
        print_initialization_success()
    except Exception as e:
        print_initialization_error(str(e))
        return 1
    
    # Handle quorum-only mode
    if args.quorum_only:
        logger.info("=== QUORUM-ONLY MODE ===")
        print("Running quorum processing on existing processed files...")
        
        try:
            output_dir = Path('data/processed')
            
            # Run quorum processing on existing files
            quorum_results = quorum_processor.process_batch(output_dir, output_dir)
            
            # Create quorum-only summary
            summary = {
                'mode': 'quorum_only',
                'total_files': len(quorum_results),
                'quorum_processing': {
                    'successful': sum(1 for r in quorum_results if r.selected_method not in ['error', 'none', 'fallback']),
                    'failed': sum(1 for r in quorum_results if r.selected_method in ['error', 'none']),
                    'total_final_text_length': sum(len(r.selected_text) for r in quorum_results),
                    'method_selections': {},
                }
            }
            
            # Count quorum method selections
            method_counts = {}
            for result in quorum_results:
                method = result.selected_method
                method_counts[method] = method_counts.get(method, 0) + 1
            summary['quorum_processing']['method_selections'] = method_counts
            
            # Save summary
            summary_path = output_dir / "quorum_only_summary.json"
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            
            # Print quorum-only results
            print()
            print("=" * 60)
            print("Quorum Processing Complete")
            print("=" * 60)
            print(f"Total files evaluated: {summary['total_files']}")
            print(f"Successfully processed: {summary['quorum_processing']['successful']}")
            print(f"Failed: {summary['quorum_processing']['failed']}")
            print(f"Total final text length: {summary['quorum_processing']['total_final_text_length']} characters")
            print(f"Method selections: {summary['quorum_processing']['method_selections']}")
            print()
            print("[SUCCESS] Quorum processing completed successfully!")
            
            return 0
            
        except Exception as e:
            logger.error(f"Quorum-only processing failed: {e}")
            print_processing_failed(str(e))
            return 1
    
    # Print configuration
    print_configuration(doc_processor.config, args.input_dir, args.force_reprocess)
    
    # Check input directory
    input_dir = args.input_dir or Path(doc_processor.config.get('input_dir', 'data/raw'))
    if not input_dir.exists():
        print_input_directory_error(input_dir)
        return 1
    
    # Find documents
    print("Searching for documents...")
    
    # Find all supported files
    supported_extensions = ['.pdf', '.epub']
    documents = []
    
    for ext in supported_extensions:
        if args.recursive:
            documents.extend(input_dir.rglob(f"*{ext}"))
        else:
            documents.extend(input_dir.glob(f"*{ext}"))
    
    if not documents:
        extractor_names = list(doc_processor.extractors.keys()) if doc_processor else ['pdf', 'epub', 'marker']
        print_no_documents_found(extractor_names)
        return 1
    
    print_documents_found(len(documents))
    
    # Start processing
    print_startup_messages()
    
    try:
        output_dir = Path('data/processed')
        
        # Single Stage: Document Processing with Integrated Quorum
        logger.info("=== DOCUMENT PROCESSING WITH INTEGRATED QUORUM ===")
        print("Processing documents (extraction + quorum decision making)...")
        
        doc_results = doc_processor.process_batch(input_dir, output_dir)
        
        # Stage 4: RAG Data Cleaning (if enabled)
        rag_cleaning_results = {}
        if rag_cleaner and not args.skip_rag_cleaning:
            logger.info("=== RAG DATA CLEANING ===")
            print("Cleaning and optimizing RAG-ready documents...")
            
            try:
                # Clean the enhanced documents
                enhanced_dir = Path('data/enhanced')
                cleaned_output_dir = Path('data/cleaned_rag_ready')
                
                if enhanced_dir.exists():
                    rag_cleaning_results = rag_cleaner.process_all_enhanced_documents(
                        enhanced_dir, cleaned_output_dir
                    )
                    
                    print(f"✅ RAG data cleaning completed!")
                    print(f"   Documents processed: {rag_cleaning_results.get('total_documents_processed', 0)}")
                    print(f"   Total chunks: {rag_cleaning_results.get('total_chunks_processed', 0)}")
                    print(f"   Cleaned chunks: {rag_cleaning_results.get('total_cleaned_chunks', 0)}")
                    print(f"   Efficiency: {rag_cleaning_results.get('cleaning_efficiency', 0):.2%}")
                else:
                    logger.warning("Enhanced directory not found, skipping RAG cleaning")
                    rag_cleaning_results = {'status': 'skipped', 'reason': 'enhanced_dir_not_found'}
                    
            except Exception as e:
                logger.error(f"RAG data cleaning failed: {e}")
                rag_cleaning_results = {'status': 'failed', 'error': str(e)}
        
        # Create summary from integrated processing results
        summary = {
            'total_files': len(documents),
            'document_processing': {
                'successful': sum(1 for r in doc_results if r.get('success', False)),
                'failed': sum(1 for r in doc_results if not r.get('success', False)),
                'total_text_length': sum(len(r.get('pdf_text', '')) + len(r.get('ocr_text', '')) + len(r.get('marker_text', '')) for r in doc_results),
                'total_images': sum(len(r.get('extracted_images', [])) for r in doc_results),
            },
            'quorum_processing': {
                'enabled': True,  # Always enabled since it's integrated
                'rag_ready_documents': sum(1 for r in doc_results if r.get('quorum_decision', {}).get('rag_ready', False)),
                'total_final_text_length': sum(r.get('quorum_decision', {}).get('selected_text_length', 0) for r in doc_results),
                'method_selections': {},
                'average_confidence': 0.0
            },
            'rag_cleaning': {
                'enabled': not args.skip_rag_cleaning,
                'results': rag_cleaning_results
            }
        }
        
        # Count quorum method selections and calculate average confidence
        method_counts = {}
        confidences = []
        for result in doc_results:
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
        summary_path = Path('processing_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        # Print results
        print_results(summary)
        
        logger.info(f"Processing summary saved to: {summary_path}")
        
        # Check if processing was interrupted
        if exit_manager.is_exit_requested():
            print_interruption_message()
            return 0
        
        total_failed = summary['document_processing']['failed']
        rag_ready_count = summary['quorum_processing']['rag_ready_documents']
        
        if total_failed > 0:
            print_failure_summary(total_failed)
            return 1
        else:
            print_success_message()
            print(f"RAG-ready documents: {rag_ready_count}/{summary['total_files']}")
            return 0
            
    except KeyboardInterrupt:
        print_cleanup_message()
        return 0
    except Exception as e:
        print_processing_failed(str(e))
        logger.error(f"Processing failed: {e}")
        return 1


if __name__ == '__main__':
    sys.exit(main())
