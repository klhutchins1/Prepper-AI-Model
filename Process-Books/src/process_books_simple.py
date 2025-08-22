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


class SimpleProcessBooksPipeline(BasePipeline):
    """Simplified Process-Books pipeline for testing core infrastructure integration."""
    
    def __init__(self, config_name: str = "process_books_config"):
        """
        Initialize the simplified Process-Books pipeline using core infrastructure.
        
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
        self.logger = self.logging_config.setup_component_logging("simple_process_books", self.config)
        
        # Initialize core infrastructure first
        super().__init__(self.config)
        
        # Initialize simplified components
        self._initialize_components()
        
        self.logger.info("Simple Process-Books Pipeline initialized successfully using core infrastructure")
    
    def _initialize_components(self):
        """Initialize simplified processing components."""
        try:
            # Simulate document processor
            self.document_processor = self._create_mock_document_processor()
            
            # Simulate quorum processor
            self.quorum_processor = self._create_mock_quorum_processor()
            
            # Simulate RAG data cleaner
            self.rag_cleaner = self._create_mock_rag_cleaner()
            
            # Setup output directories using core path management
            self._setup_output_directories()
            
        except Exception as e:
            raise ProcessingError(f"Failed to initialize processing components: {e}")
    
    def _create_mock_document_processor(self):
        """Create a mock document processor for testing."""
        class MockDocumentProcessor:
            def __init__(self, config):
                self.config = config
                self.logger = logging.getLogger(__name__)
            
            def process_document(self, file_path, output_dir):
                """Mock document processing."""
                return {
                    'file_path': str(file_path),
                    'file_name': file_path.name,
                    'extracted_text': f"Mock extracted text from {file_path.name}",
                    'extracted_images': [],
                    'processing_time': 1.0,
                    'success': True
                }
        
        return MockDocumentProcessor(self.config)
    
    def _create_mock_quorum_processor(self):
        """Create a mock quorum processor for testing."""
        class MockQuorumProcessor:
            def __init__(self, config):
                self.config = config
                self.logger = logging.getLogger(__name__)
            
            def process_document(self, file_path, output_dir):
                """Mock quorum processing."""
                return {
                    'file_path': str(file_path),
                    'quorum_result': f"Mock quorum result for {file_path.name}",
                    'processing_time': 0.5,
                    'success': True
                }
        
        return MockQuorumProcessor(self.config)
    
    def _create_mock_rag_cleaner(self):
        """Create a mock RAG data cleaner for testing."""
        class MockRAGCleaner:
            def __init__(self, config):
                self.config = config
                self.logger = logging.getLogger(__name__)
            
            def clean_for_rag(self, text, metadata=None):
                """Mock RAG cleaning."""
                return {
                    'cleaned_text': f"Mock cleaned text: {text[:50]}...",
                    'metadata': metadata or {},
                    'cleaning_time': 0.2,
                    'success': True
                }
        
        return MockRAGCleaner(self.config.get('rag_cleaning', {}))
    
    def _setup_output_directories(self):
        """Setup output directories using core path management."""
        try:
            # Get output directories from config
            output_dir = self.config.get('output_dir', 'data/processed')
            metadata_dir = self.config.get('metadata_dir', 'data/metadata')
            
            # Resolve paths using core path manager
            self.output_directory = self.path_manager.resolve_path(output_dir)
            self.metadata_directory = self.path_manager.resolve_path(metadata_dir)
            
            # Ensure directories exist
            self.output_directory.mkdir(parents=True, exist_ok=True)
            self.metadata_directory.mkdir(parents=True, exist_ok=True)
            
            self.logger.info(f"Output directories setup: {self.output_directory}, {self.metadata_directory}")
            
        except Exception as e:
            raise ProcessingError(f"Failed to setup output directories: {e}")
    
    def initialize(self) -> bool:
        """Initialize the processing pipeline."""
        try:
            self.logger.info("Initializing Simple Process-Books Pipeline")
            
            # Validate configuration
            if not self.validate():
                raise ValidationError("Configuration validation failed")
            
            # Initialize components
            self._initialize_components()
            
            self.logger.info("Simple Process-Books Pipeline initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize pipeline: {e}")
            raise ProcessingError(f"Initialization failed: {e}")
    
    def validate(self) -> bool:
        """Validate the pipeline configuration."""
        try:
            # Validate required config sections
            required_sections = ['input_dir', 'output_dir', 'extractors', 'text_processing']
            for section in required_sections:
                if section not in self.config:
                    raise ValidationError(f"Missing required config section: {section}")
            
            # Validate paths
            input_dir = self.path_manager.resolve_path(self.config.get('input_dir', ''))
            if not input_dir.exists():
                self.logger.warning(f"Input directory does not exist: {input_dir}")
            
            self.logger.info("Configuration validation passed")
            return True
            
        except Exception as e:
            self.logger.error(f"Configuration validation failed: {e}")
            return False
    
    def process(self, input_data: Any) -> Any:
        """Process input data using the pipeline."""
        try:
            if isinstance(input_data, ProcessingRequest):
                return self.process_documents_from_request(input_data)
            elif isinstance(input_data, str):
                return self.process_documents(input_data)
            elif isinstance(input_data, list):
                return self.process_document_list(input_data)
            else:
                raise ProcessingError(f"Unsupported input type: {type(input_data)}")
                
        except Exception as e:
            self.logger.error(f"Processing failed: {e}")
            raise ProcessingError(f"Processing failed: {e}")
    
    def process_documents(self, input_directory: str) -> ProcessingResponse:
        """Process documents from a directory."""
        try:
            request = ProcessingRequest(input_directory=input_directory)
            return self.process_documents_from_request(request)
        except Exception as e:
            self.logger.error(f"Document processing failed: {e}")
            raise ProcessingError(f"Document processing failed: {e}")
    
    def process_documents_from_request(self, request: ProcessingRequest) -> ProcessingResponse:
        """Process documents based on a processing request."""
        start_time = time.time()
        errors = []
        warnings = []
        
        try:
            self.logger.info(f"Processing documents from: {request.input_directory}")
            
            # Simulate document processing
            input_path = self.path_manager.resolve_path(request.input_directory)
            if not input_path.exists():
                raise DataError(f"Input directory does not exist: {input_path}")
            
            # Mock processing results
            documents_processed = 3  # Mock number
            documents_failed = 0
            processing_time = time.time() - start_time
            
            # Create response
            response = ProcessingResponse(
                success=True,
                documents_processed=documents_processed,
                documents_failed=documents_failed,
                processing_time=processing_time,
                output_directory=str(self.output_directory),
                errors=errors,
                warnings=warnings,
                metadata={
                    'input_directory': request.input_directory,
                    'max_workers': request.max_workers,
                    'batch_size': request.batch_size,
                    'force_reprocess': request.force_reprocess
                }
            )
            
            self.logger.info(f"Processing completed: {documents_processed} documents processed")
            return response
            
        except Exception as e:
            self.logger.error(f"Processing failed: {e}")
            errors.append(str(e))
            
            return ProcessingResponse(
                success=False,
                documents_processed=0,
                documents_failed=1,
                processing_time=time.time() - start_time,
                output_directory=str(self.output_directory),
                errors=errors,
                warnings=warnings,
                metadata={}
            )
    
    def process_document_list(self, document_paths: List[str]) -> ProcessingResponse:
        """Process a list of specific documents."""
        try:
            self.logger.info(f"Processing {len(document_paths)} documents")
            
            # Simulate processing each document
            documents_processed = len(document_paths)
            documents_failed = 0
            start_time = time.time()
            
            for doc_path in document_paths:
                try:
                    # Mock document processing
                    self.document_processor.process_document(Path(doc_path), self.output_directory)
                except Exception as e:
                    documents_failed += 1
                    self.logger.warning(f"Failed to process {doc_path}: {e}")
            
            processing_time = time.time() - start_time
            
            return ProcessingResponse(
                success=documents_failed == 0,
                documents_processed=documents_processed - documents_failed,
                documents_failed=documents_failed,
                processing_time=processing_time,
                output_directory=str(self.output_directory),
                errors=[],
                warnings=[],
                metadata={'document_count': len(document_paths)}
            )
            
        except Exception as e:
            self.logger.error(f"Document list processing failed: {e}")
            raise ProcessingError(f"Document list processing failed: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get processing statistics."""
        try:
            return {
                'pipeline_type': 'Simple Process-Books Pipeline',
                'config_loaded': True,
                'components_initialized': True,
                'output_directory': str(self.output_directory),
                'metadata_directory': str(self.metadata_directory),
                'config_sections': list(self.config.keys()),
                'performance_settings': self.config.get('performance', {}),
                'extractors_configured': list(self.config.get('extractors', {}).keys())
            }
        except Exception as e:
            self.logger.error(f"Failed to get stats: {e}")
            return {'error': str(e)}
    
    def cleanup(self) -> bool:
        """Cleanup resources."""
        try:
            self.logger.info("Cleaning up Simple Process-Books Pipeline")
            
            # Cleanup components
            if hasattr(self, 'document_processor'):
                del self.document_processor
            if hasattr(self, 'quorum_processor'):
                del self.quorum_processor
            if hasattr(self, 'rag_cleaner'):
                del self.rag_cleaner
            
            self.logger.info("Simple Process-Books Pipeline cleanup completed")
            return True
            
        except Exception as e:
            self.logger.error(f"Cleanup failed: {e}")
            return False
    
    def validate_documents(self, document_paths: List[str]) -> Dict[str, Any]:
        """Validate documents before processing."""
        try:
            self.logger.info(f"Validating {len(document_paths)} documents")
            
            validation_results = {
                'valid_documents': [],
                'invalid_documents': [],
                'total_documents': len(document_paths),
                'validation_time': 0.0
            }
            
            start_time = time.time()
            
            for doc_path in document_paths:
                try:
                    path = Path(doc_path)
                    if path.exists() and path.is_file():
                        # Mock validation - check file extension
                        if path.suffix.lower() in ['.pdf', '.epub', '.txt', '.docx']:
                            validation_results['valid_documents'].append(str(path))
                        else:
                            validation_results['invalid_documents'].append(str(path))
                    else:
                        validation_results['invalid_documents'].append(str(path))
                except Exception as e:
                    validation_results['invalid_documents'].append(str(path))
            
            validation_results['validation_time'] = time.time() - start_time
            
            self.logger.info(f"Validation completed: {len(validation_results['valid_documents'])} valid, {len(validation_results['invalid_documents'])} invalid")
            return validation_results
            
        except Exception as e:
            self.logger.error(f"Document validation failed: {e}")
            raise ValidationError(f"Document validation failed: {e}")
