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
    
    args = parser.parse_args()
    
    # Print startup banner
    print_banner()
    
    # Setup logging
    setup_logging(args.log_level)
    
    # Initialize processor
    try:
        processor = DocumentProcessor(args.config)
        print_initialization_success()
    except Exception as e:
        print_initialization_error(str(e))
        return 1
    
    # Override config with command line arguments
    if args.max_workers:
        processor.config['max_workers'] = args.max_workers
    
    # Print configuration
    print_configuration(processor.config, args.input_dir, args.force_reprocess)
    
    # Check input directory
    input_dir = args.input_dir or Path(processor.config['input_dir'])
    if not input_dir.exists():
        print_input_directory_error(input_dir)
        return 1
    
    # Find documents
    print("Searching for documents...")
    documents = processor.find_documents(input_dir, args.force_reprocess)
    
    if not documents:
        print_no_documents_found(list(processor.extractors.keys()))
        return 1
    
    print_documents_found(len(documents))
    
    # Start processing
    print_startup_messages()
    
    try:
        summary = processor.run(args.input_dir, args.force_reprocess)
        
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
        
        if summary['failed'] > 0:
            print_failure_summary(summary['failed'])
            return 1
        else:
            print_success_message()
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
