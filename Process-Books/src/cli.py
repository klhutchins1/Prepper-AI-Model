"""
Command-line interface and user feedback for the document processing system.
"""

import sys
import time
from pathlib import Path
from typing import Dict, Optional

from exit_manager import exit_manager


def print_banner():
    """Print startup banner."""
    print("=" * 60)
    print("Prepper-AI-Model Document Processing")
    print("=" * 60)
    print()
    print("Exit Controls:")
    print("  • Press Ctrl+C to stop processing gracefully")
    print("  • Processing will resume from where it left off")
    print("  • All resources will be cleaned up automatically")
    print()


def print_configuration(config: Dict, input_dir: Optional[Path] = None, force_reprocess: bool = False):
    """Print current processing configuration."""
    print("Processing Configuration:")
    print(f"  • Input directory: {input_dir or config.get('input_dir', 'data/raw')}")
    print(f"  • Output directory: {config.get('output_dir', 'data/processed')}")
    print(f"  • Max workers: {config.get('max_workers', 4)}")
    print(f"  • Batch size: {config.get('batch_size', 10)}")
    print(f"  • Force reprocess: {force_reprocess}")
    print(f"  • OCR timeout: {config.get('ocr', {}).get('timeout_seconds', 30)}s")
    print()


def print_results(summary: Dict):
    """Print processing results."""
    print()
    print("=" * 60)
    print("Processing Complete")
    print("=" * 60)
    print(f"Total files: {summary.get('total_files', 0)}")
    print(f"Successfully processed: {summary.get('successful', 0)}")
    print(f"Failed: {summary.get('failed', 0)}")
    print(f"Total time: {summary.get('total_processing_time', 0):.2f}s")
    
    if summary.get('total_files', 0) > 0:
        avg_time = summary.get('total_processing_time', 0) / summary.get('total_files', 1)
        success_rate = summary.get('successful', 0) / summary.get('total_files', 1)
        print(f"Average time per document: {avg_time:.2f}s")
        print(f"Success rate: {success_rate:.1%}")
    
    print(f"Total text length: {summary.get('total_text_length', 0)} characters")
    print(f"Total images extracted: {summary.get('total_images', 0)}")
    
    quorum_stats = summary.get('quorum_processing_stats', {})
    print(f"Quorum processed: {quorum_stats.get('quorum_processed', 0)}")
    print(f"Single processed: {quorum_stats.get('single_processed', 0)}")
    
    # Add RAG cleaning results
    rag_cleaning = summary.get('rag_cleaning', {})
    if rag_cleaning.get('enabled', False):
        print()
        print("RAG Data Cleaning:")
        rag_results = rag_cleaning.get('results', {})
        
        if rag_results.get('status') == 'skipped':
            print(f"  • Status: Skipped ({rag_results.get('reason', 'unknown')})")
        elif rag_results.get('status') == 'failed':
            print(f"  • Status: Failed ({rag_results.get('error', 'unknown error')})")
        else:
            print(f"  • Documents processed: {rag_results.get('total_documents_processed', 0)}")
            print(f"  • Total chunks: {rag_results.get('total_chunks_processed', 0)}")
            print(f"  • Cleaned chunks: {rag_results.get('total_cleaned_chunks', 0)}")
            print(f"  • Cleaning efficiency: {rag_results.get('cleaning_efficiency', 0):.2%}")
            
            # Show top quality documents
            documents = rag_results.get('documents', {})
            if documents:
                print(f"  • Top quality documents:")
                sorted_docs = sorted(documents.items(), 
                                   key=lambda x: x[1].get('avg_quality_score', 0), 
                                   reverse=True)[:3]
                for i, (doc_name, stats) in enumerate(sorted_docs, 1):
                    print(f"    {i}. {doc_name}: {stats.get('avg_quality_score', 0):.3f} "
                          f"({stats.get('cleaned_chunks', 0)} chunks)")
    else:
        print()
        print("RAG Data Cleaning: Disabled")


def print_interruption_message():
    """Print message when processing is interrupted."""
    print("\n[WARNING] Processing was interrupted by user")
    print("You can resume processing by running the same command again")


def print_cleanup_message():
    """Print cleanup message."""
    print("\n\n[WARNING] Processing interrupted by user")
    print("Cleaning up resources...")
    exit_manager.request_exit()
    print("[SUCCESS] Cleanup completed")
    print("You can resume processing by running the same command again")


def print_startup_messages():
    """Print startup messages."""
    print("Starting document processing...")
    print("Press Ctrl+C at any time to stop gracefully")
    print()


def print_initialization_success():
    """Print successful initialization message."""
    print("[SUCCESS] Document processor initialized successfully")


def print_initialization_error(error: str):
    """Print initialization error message."""
    print(f"[ERROR] Failed to initialize processor: {error}")


def print_input_directory_error(input_dir: Path):
    """Print input directory error message."""
    print(f"[ERROR] Input directory does not exist: {input_dir}")
    print("Please check your configuration or use the setup script:")
    print("  python setup_custom_path.py setup")


def print_no_documents_found(supported_formats: list):
    """Print message when no documents are found."""
    print("[ERROR] No documents found to process")
    print(f"Supported formats: {supported_formats}")


def print_documents_found(count: int):
    """Print message when documents are found."""
    print(f"[SUCCESS] Found {count} documents to process")
    print()


def print_processing_failed(error: str):
    """Print processing failure message."""
    print(f"\n[ERROR] Processing failed: {error}")


def print_success_message():
    """Print success message."""
    print("\n[SUCCESS] All documents processed successfully!")


def print_failure_summary(failed_count: int):
    """Print failure summary."""
    print(f"\n[WARNING] {failed_count} documents failed to process")
