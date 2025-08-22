"""
Updated Process-Books for Prepper-AI-Model using Core Infrastructure.

This module provides the main document processing pipeline using core infrastructure.
"""

import sys
from pathlib import Path

# Add core to path
sys.path.append(str(Path(__file__).parent.parent.parent / "core"))

import json
import logging
import time
from typing import List, Dict, Optional, Any, Union
from dataclasses import dataclass

# Import core infrastructure
from utils.config_manager import ConfigManager
from utils.path_manager import PathManager
from utils.logging_config import LoggingConfig
from utils.exceptions import ProcessingError, ConfigurationError, DataError, ValidationError
from interfaces.base_pipeline import BasePipeline

# Import Process-Books components
from document_processor import DocumentProcessor
from quorum_document_processor import QuorumDocumentProcessor
from rag_data_cleaner import RAGDataCleaner


@dataclass
class ProcessingRequest:
    """Represents a document processing request."""
    input_directory: str
    output_directory: Optional[str] = None
    max_workers: int = 4
    batch_size: int = 8
    force_reprocess: bool = False
    recursive: bool = False
    skip_quorum: bool = False
    quorum_only: bool = False
    skip_rag_cleaning: bool = False


@dataclass
class ProcessingResponse:
    """Represents a document processing response."""
    success: bool
    documents_processed: int
    documents_failed: int
    processing_time: float
    output_directory: str
    errors: List[str]
    warnings: List[str]
    metadata: Dict[str, Any]


class ProcessBooksPipeline(BasePipeline):
    """Main document processing pipeline using core infrastructure."""
    
    def __init__(self, config_name: str = "process_books_config"):
        """
        Initialize the Process-Books pipeline using core infrastructure.
        
        Args:
            config_name: Name of the configuration file to load
        """
        # Initialize core infrastructure
        self.config_manager = ConfigManager()
        self.path_manager = PathManager()
        self.logging_config = LoggingConfig()
        
        # Load configuration using core infrastructure
        try:
            self.config = self.config_manager.load_config(config_name)
        except Exception as e:
            raise ConfigurationError(f"Failed to load configuration '{config_name}': {e}")
        
        # Setup logging using core infrastructure
        self.logger = self.logging_config.setup_component_logging("process_books", self.config)
        
        # Initialize core infrastructure first
        super().__init__(self.config)
        
        # Initialize processing components
        self._initialize_components()
        
        self.logger.info("Process-Books Pipeline initialized successfully using core infrastructure")
    
    def _initialize_components(self):
        """Initialize processing-specific components."""
        try:
            # Initialize document processor
            self.document_processor = DocumentProcessor(self.config)
            
            # Initialize quorum processor
            self.quorum_processor = QuorumDocumentProcessor(self.config)
            
            # Initialize RAG data cleaner
            rag_cleaning_config = self.config.get('rag_cleaning', {})
            self.rag_cleaner = RAGDataCleaner(rag_cleaning_config)
            
            # Setup output directories using core path management
            self._setup_output_directories()
            
        except Exception as e:
            raise ProcessingError(f"Failed to initialize processing components: {e}")
    
    def _setup_output_directories(self):
        """Setup output directories using core path management."""
        try:
            # Get output directories from config
            output_dir = self.config.get('output_dir', 'data/processed')
            metadata_dir = self.config.get('metadata_dir', 'data/metadata')
            
            # Resolve paths using core path management
            self.output_directory = self.path_manager.resolve_path(output_dir)
            self.metadata_directory = self.path_manager.resolve_path(metadata_dir)
            
            # Ensure directories exist
            self.path_manager.ensure_dir(self.output_directory)
            self.path_manager.ensure_dir(self.metadata_directory)
            
            self.logger.info(f"Output directory: {self.output_directory}")
            self.logger.info(f"Metadata directory: {self.metadata_directory}")
            
        except Exception as e:
            raise ProcessingError(f"Failed to setup output directories: {e}")
    
    def initialize(self) -> bool:
        """Initialize the pipeline using core infrastructure."""
        try:
            self.logger.info("Initializing Process-Books Pipeline...")
            
            # Validate configuration
            required_keys = ['input_dir', 'output_dir', 'extractors', 'text_processing']
            self.config_manager.validate_config(self.config, required_keys)
            
            # Ensure required directories exist
            self.path_manager.ensure_dir(self.output_directory)
            self.path_manager.ensure_dir(self.metadata_directory)
            
            # Initialize components
            self._initialize_components()
            
            # Validate input directory
            input_dir = Path(self.config.get('input_dir', ''))
            if not input_dir.exists():
                raise DataError(f"Input directory does not exist: {input_dir}")
            
            self.initialized = True
            self.logger.info("Process-Books Pipeline initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Process-Books Pipeline: {e}")
            return False
    
    def validate(self) -> bool:
        """Validate pipeline configuration and state."""
        try:
            # Check if components are initialized
            if not hasattr(self, 'document_processor') or not hasattr(self, 'quorum_processor'):
                return False
            
            # Check configuration
            required_keys = ['input_dir', 'output_dir', 'extractors']
            self.config_manager.validate_config(self.config, required_keys)
            
            # Check if input directory exists
            input_dir = Path(self.config.get('input_dir', ''))
            if not input_dir.exists():
                return False
            
            # Check if output directories exist
            if not self.output_directory.exists():
                return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"Validation failed: {e}")
            return False
    
    def process(self, input_data: Any) -> Any:
        """Process input data (documents) through the pipeline."""
        if not self.is_ready():
            raise ProcessingError("Process-Books Pipeline is not ready for processing")
        
        try:
            if isinstance(input_data, str):
                # Simple string path
                return self.process_documents(input_data)
            elif isinstance(input_data, ProcessingRequest):
                # Structured processing request
                return self.process_documents_from_request(input_data)
            elif isinstance(input_data, list):
                # List of document paths
                return self.process_document_list(input_data)
            else:
                raise ValueError(f"Unsupported input data type: {type(input_data)}")
                
        except Exception as e:
            self.logger.error(f"Failed to process input data: {e}")
            raise ProcessingError(f"Processing failed: {e}")
    
    def process_documents(self, input_directory: str, **kwargs) -> ProcessingResponse:
        """
        Process documents from a directory.
        
        Args:
            input_directory: Directory containing documents to process
            **kwargs: Processing parameters
            
        Returns:
            ProcessingResponse object
        """
        if not self.is_ready():
            raise ProcessingError("Process-Books Pipeline is not ready for processing")
        
        try:
            # Create processing request
            request = ProcessingRequest(
                input_directory=input_directory,
                **kwargs
            )
            
            # Process documents
            return self.process_documents_from_request(request)
            
        except Exception as e:
            self.logger.error(f"Document processing failed: {e}")
            raise ProcessingError(f"Document processing failed: {e}")
    
    def process_documents_from_request(self, request: ProcessingRequest) -> ProcessingResponse:
        """
        Process documents from a structured request.
        
        Args:
            request: ProcessingRequest object
            
        Returns:
            ProcessingResponse object
        """
        if not self.is_ready():
            raise ProcessingError("Process-Books Pipeline is not ready for processing")
        
        try:
            start_time = time.time()
            
            # Initialize response data
            documents_processed = 0
            documents_failed = 0
            errors = []
            warnings = []
            metadata = {}
            
            # Stage 1: Document Processing
            if not request.quorum_only:
                self.logger.info("Stage 1: Document Processing")
                try:
                    # Update config with request parameters
                    processing_config = self.config.copy()
                    processing_config['input_dir'] = request.input_directory
                    if request.output_directory:
                        processing_config['output_dir'] = request.output_directory
                    processing_config['max_workers'] = request.max_workers
                    processing_config['batch_size'] = request.batch_size
                    
                    # Process documents
                    doc_results = self.document_processor.process_documents(
                        input_dir=request.input_directory,
                        recursive=request.recursive,
                        force_reprocess=request.force_reprocess
                    )
                    
                    documents_processed = doc_results.get('processed', 0)
                    documents_failed = doc_results.get('failed', 0)
                    metadata['document_processing'] = doc_results
                    
                    self.logger.info(f"Document processing completed: {documents_processed} processed, {documents_failed} failed")
                    
                except Exception as e:
                    error_msg = f"Document processing failed: {e}"
                    self.logger.error(error_msg)
                    errors.append(error_msg)
            
            # Stage 2: Quorum Processing
            if not request.skip_quorum or request.quorum_only:
                self.logger.info("Stage 2: Quorum Processing")
                try:
                    quorum_results = self.quorum_processor.process_quorum()
                    
                    metadata['quorum_processing'] = quorum_results
                    self.logger.info("Quorum processing completed")
                    
                except Exception as e:
                    error_msg = f"Quorum processing failed: {e}"
                    self.logger.error(error_msg)
                    errors.append(error_msg)
            
            # Stage 3: RAG Data Cleaning
            if not request.skip_rag_cleaning:
                self.logger.info("Stage 3: RAG Data Cleaning")
                try:
                    rag_results = self.rag_cleaner.clean_rag_data()
                    
                    metadata['rag_cleaning'] = rag_results
                    self.logger.info("RAG data cleaning completed")
                    
                except Exception as e:
                    error_msg = f"RAG data cleaning failed: {e}"
                    self.logger.error(error_msg)
                    errors.append(error_msg)
            
            processing_time = time.time() - start_time
            
            # Determine success
            success = len(errors) == 0 and documents_failed == 0
            
            response = ProcessingResponse(
                success=success,
                documents_processed=documents_processed,
                documents_failed=documents_failed,
                processing_time=processing_time,
                output_directory=str(self.output_directory),
                errors=errors,
                warnings=warnings,
                metadata=metadata
            )
            
            self.logger.info(f"Processing completed in {processing_time:.2f}s")
            self.logger.info(f"Results: {documents_processed} processed, {documents_failed} failed, {len(errors)} errors")
            
            return response
            
        except Exception as e:
            self.logger.error(f"Processing from request failed: {e}")
            raise ProcessingError(f"Processing failed: {e}")
    
    def process_document_list(self, document_paths: List[str]) -> List[ProcessingResponse]:
        """
        Process a list of individual documents.
        
        Args:
            document_paths: List of document file paths
            
        Returns:
            List of ProcessingResponse objects
        """
        if not self.is_ready():
            raise ProcessingError("Process-Books Pipeline is not ready for processing")
        
        try:
            responses = []
            for doc_path in document_paths:
                try:
                    # Create a temporary directory for this document
                    doc_name = Path(doc_path).stem
                    temp_dir = self.output_directory / f"temp_{doc_name}"
                    temp_dir.mkdir(exist_ok=True)
                    
                    # Process single document
                    request = ProcessingRequest(
                        input_directory=str(Path(doc_path).parent),
                        output_directory=str(temp_dir)
                    )
                    
                    response = self.process_documents_from_request(request)
                    responses.append(response)
                    
                except Exception as e:
                    self.logger.error(f"Failed to process document {doc_path}: {e}")
                    # Create error response
                    error_response = ProcessingResponse(
                        success=False,
                        documents_processed=0,
                        documents_failed=1,
                        processing_time=0.0,
                        output_directory="",
                        errors=[f"Failed to process {doc_path}: {e}"],
                        warnings=[],
                        metadata={}
                    )
                    responses.append(error_response)
            
            self.logger.info(f"Processed {len(document_paths)} documents")
            return responses
            
        except Exception as e:
            self.logger.error(f"Document list processing failed: {e}")
            raise ProcessingError(f"Document list processing failed: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get pipeline statistics."""
        try:
            stats = {
                'initialized': self.initialized,
                'ready': self.is_ready(),
                'output_directory': str(self.output_directory),
                'metadata_directory': str(self.metadata_directory),
                'config_keys': list(self.config.keys()),
                'components': {
                    'document_processor': hasattr(self, 'document_processor'),
                    'quorum_processor': hasattr(self, 'quorum_processor'),
                    'rag_cleaner': hasattr(self, 'rag_cleaner')
                }
            }
            return stats
        except Exception as e:
            self.logger.error(f"Failed to get stats: {e}")
            return {'error': str(e)}
    
    def cleanup(self):
        """Clean up resources."""
        try:
            self.logger.info("Cleaning up Process-Books Pipeline resources")
            
            # Clean up components
            if hasattr(self, 'document_processor'):
                self.document_processor.cleanup()
            
            if hasattr(self, 'quorum_processor'):
                self.quorum_processor.cleanup()
            
            if hasattr(self, 'rag_cleaner'):
                self.rag_cleaner.cleanup()
            
            # Call parent cleanup
            super().cleanup()
            
            self.logger.info("Process-Books Pipeline cleanup completed")
            
        except Exception as e:
            self.logger.error(f"Cleanup failed: {e}")
    
    def validate_documents(self, input_directory: str) -> Dict[str, Any]:
        """
        Validate documents in the input directory.
        
        Args:
            input_directory: Directory containing documents to validate
            
        Returns:
            Validation results dictionary
        """
        try:
            self.logger.info(f"Validating documents in {input_directory}")
            
            input_path = Path(input_directory)
            if not input_path.exists():
                raise ValidationError(f"Input directory does not exist: {input_directory}")
            
            # Find all document files
            supported_extensions = ['.pdf', '.epub', '.txt', '.docx', '.doc']
            documents = []
            
            for ext in supported_extensions:
                documents.extend(input_path.glob(f"*{ext}"))
                documents.extend(input_path.glob(f"*{ext.upper()}"))
            
            validation_results = {
                'total_documents': len(documents),
                'valid_documents': 0,
                'invalid_documents': 0,
                'document_types': {},
                'errors': [],
                'warnings': []
            }
            
            for doc_path in documents:
                try:
                    # Basic validation
                    if doc_path.exists() and doc_path.stat().st_size > 0:
                        validation_results['valid_documents'] += 1
                        
                        # Count document types
                        ext = doc_path.suffix.lower()
                        validation_results['document_types'][ext] = validation_results['document_types'].get(ext, 0) + 1
                    else:
                        validation_results['invalid_documents'] += 1
                        validation_results['errors'].append(f"Invalid document: {doc_path}")
                        
                except Exception as e:
                    validation_results['invalid_documents'] += 1
                    validation_results['errors'].append(f"Error validating {doc_path}: {e}")
            
            self.logger.info(f"Validation completed: {validation_results['valid_documents']} valid, {validation_results['invalid_documents']} invalid")
            return validation_results
            
        except Exception as e:
            self.logger.error(f"Document validation failed: {e}")
            raise ValidationError(f"Document validation failed: {e}")
