"""Custom exceptions for the Prepper-AI-Model system."""

class PrepperAIError(Exception):
    """Base exception for all Prepper-AI-Model errors."""
    pass

class PipelineError(PrepperAIError):
    """Exception raised for pipeline-related errors."""
    pass

class ConfigurationError(PrepperAIError):
    """Exception raised for configuration-related errors."""
    pass

class DataError(PrepperAIError):
    """Exception raised for data-related errors."""
    pass

class ValidationError(PrepperAIError):
    """Exception raised for validation errors."""
    pass

class ModelError(PrepperAIError):
    """Exception raised for model-related errors."""
    pass

class RAGError(PrepperAIError):
    """Exception raised for RAG system errors."""
    pass

class InferenceError(PrepperAIError):
    """Exception raised for inference engine errors."""
    pass

class ProcessingError(PrepperAIError):
    """Exception raised for document processing errors."""
    pass

class ResourceError(PrepperAIError):
    """Exception raised for resource-related errors (memory, disk, etc.)."""
    pass

class IntegrationError(PrepperAIError):
    """Exception raised for component integration errors."""
    pass
