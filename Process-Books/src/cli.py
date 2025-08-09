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
    print(f"  • Input directory: {input_dir or config['input_dir']}")
    print(f"  • Output directory: {config['output_dir']}")
    print(f"  • Max workers: {config['max_workers']}")
    print(f"  • Batch size: {config['batch_size']}")
    print(f"  • Force reprocess: {force_reprocess}")
    print(f"  • OCR timeout: {config.get('ocr', {}).get('timeout_seconds', 30)}s")
    print()


def print_results(summary: Dict):
    """Print processing results."""
    print()
    print("=" * 60)
    print("Processing Complete")
    print("=" * 60)
    print(f"Total documents: {summary['total_documents']}")
    print(f"Successfully processed: {summary['processed']}")
    print(f"Failed: {summary['failed']}")
    print(f"Total time: {summary['total_time']:.2f}s")
    print(f"Average time per document: {summary['average_time_per_document']:.2f}s")
    print(f"Success rate: {summary['success_rate']:.1%}")
    
    if summary['failed'] > 0:
        print(f"\nFailed files:")
        for failed_file in summary['failed_files']:
            print(f"  • {Path(failed_file).name}")


def print_interruption_message():
    """Print message when processing is interrupted."""
    print("\n⚠️  Processing was interrupted by user")
    print("You can resume processing by running the same command again")


def print_cleanup_message():
    """Print cleanup message."""
    print("\n\n⚠️  Processing interrupted by user")
    print("Cleaning up resources...")
    exit_manager.request_exit()
    print("✓ Cleanup completed")
    print("You can resume processing by running the same command again")


def print_startup_messages():
    """Print startup messages."""
    print("Starting document processing...")
    print("Press Ctrl+C at any time to stop gracefully")
    print()


def print_initialization_success():
    """Print successful initialization message."""
    print("✓ Document processor initialized successfully")


def print_initialization_error(error: str):
    """Print initialization error message."""
    print(f"✗ Failed to initialize processor: {error}")


def print_input_directory_error(input_dir: Path):
    """Print input directory error message."""
    print(f"✗ Input directory does not exist: {input_dir}")
    print("Please check your configuration or use the setup script:")
    print("  python setup_custom_path.py setup")


def print_no_documents_found(supported_formats: list):
    """Print message when no documents are found."""
    print("✗ No documents found to process")
    print(f"Supported formats: {supported_formats}")


def print_documents_found(count: int):
    """Print message when documents are found."""
    print(f"✓ Found {count} documents to process")
    print()


def print_processing_failed(error: str):
    """Print processing failure message."""
    print(f"\n✗ Processing failed: {error}")


def print_success_message():
    """Print success message."""
    print("\n✓ All documents processed successfully!")


def print_failure_summary(failed_count: int):
    """Print failure summary."""
    print(f"\n⚠️  {failed_count} documents failed to process")
