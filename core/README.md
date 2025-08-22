# Core Infrastructure

This directory contains the shared infrastructure components for the Prepper-AI-Model system.

## Overview

The core infrastructure provides centralized services that are shared across all components:

- **Configuration Management**: Centralized config loading and validation
- **Path Management**: Centralized path resolution and directory management
- **Logging**: Unified logging across all components
- **Interfaces**: Abstract base classes for components
- **Error Handling**: Custom exceptions and error management

## Directory Structure

```
core/
├── config/                 # Configuration files
│   └── app_config.json    # Main application configuration
├── data/                  # Shared data storage
│   ├── vectorstore/       # Vector database storage
│   ├── cache/            # Shared caching system
│   ├── models/           # Shared model storage
│   └── knowledge_graph/  # Knowledge graph storage
├── utils/                 # Utility modules
│   ├── config_manager.py # Configuration management
│   ├── path_manager.py   # Path management
│   ├── logging_config.py # Logging configuration
│   └── exceptions.py     # Custom exceptions
├── interfaces/           # Abstract base classes
│   └── base_pipeline.py # Base pipeline interface
└── tests/               # Test infrastructure
```

## Components

### Configuration Manager (`utils/config_manager.py`)

Centralized configuration management with environment-specific overrides.

```python
from core.utils.config_manager import ConfigManager

config_manager = ConfigManager()
config = config_manager.load_config("app_config")
```

**Features:**
- Environment-specific configuration overrides
- Configuration validation
- Caching for performance
- Type-safe configuration access

### Path Manager (`utils/path_manager.py`)

Centralized path management for all components.

```python
from core.utils.path_manager import PathManager

path_manager = PathManager()
vectorstore_dir = path_manager.get_vectorstore_dir()
cache_dir = path_manager.get_cache_dir()
```

**Features:**
- Dynamic path resolution
- Automatic directory creation
- Component-specific path management
- Cross-platform compatibility

### Logging Configuration (`utils/logging_config.py`)

Unified logging across all components.

```python
from core.utils.logging_config import LoggingConfig

logging_config = LoggingConfig()
logger = logging_config.setup_logging("rag_system", "INFO", "logs/rag.log")
```

**Features:**
- Component-specific loggers
- Rotating file handlers
- Configurable log levels
- Structured logging

### Base Pipeline Interface (`interfaces/base_pipeline.py`)

Abstract base class for all pipeline components.

```python
from core.interfaces.base_pipeline import BasePipeline

class MyPipeline(BasePipeline):
    def initialize(self) -> bool:
        # Implementation
        pass
    
    def process(self, input_data: Any) -> Any:
        # Implementation
        pass
    
    def validate(self) -> bool:
        # Implementation
        pass
```

**Features:**
- Standardized pipeline interface
- Built-in validation
- Status reporting
- Resource management

### Custom Exceptions (`utils/exceptions.py`)

Custom exception hierarchy for better error handling.

```python
from core.utils.exceptions import PipelineError, ConfigurationError

try:
    # Some operation
    pass
except ConfigurationError as e:
    # Handle configuration error
    pass
except PipelineError as e:
    # Handle pipeline error
    pass
```

## Usage Examples

### Setting up a new component

```python
import sys
from pathlib import Path

# Add core to path
sys.path.append(str(Path(__file__).parent.parent / "core"))

from utils.config_manager import ConfigManager
from utils.path_manager import PathManager
from utils.logging_config import LoggingConfig
from interfaces.base_pipeline import BasePipeline

class MyComponent(BasePipeline):
    def __init__(self):
        # Load configuration
        config_manager = ConfigManager()
        config = config_manager.load_config("app_config")
        
        # Setup logging
        logging_config = LoggingConfig()
        self.logger = logging_config.setup_logging("my_component")
        
        # Setup paths
        path_manager = PathManager()
        self.data_dir = path_manager.get_data_dir("my_component")
        
        super().__init__(config)
    
    def initialize(self) -> bool:
        self.logger.info("Initializing MyComponent")
        # Implementation
        return True
    
    def process(self, input_data: Any) -> Any:
        self.logger.info("Processing data")
        # Implementation
        return result
    
    def validate(self) -> bool:
        # Validation logic
        return True
```

### Configuration Management

```python
# Load configuration with environment overrides
config = config_manager.load_config("app_config")

# Access nested configuration
log_level = config.get("logging", {}).get("level", "INFO")
vectorstore_dir = config.get("data", {}).get("vectorstore_dir")

# Validate required configuration
required_keys = ["environment", "debug", "log_level"]
config_manager.validate_config(config, required_keys)
```

### Path Management

```python
# Get component-specific directories
vectorstore_dir = path_manager.get_vectorstore_dir()
cache_dir = path_manager.get_cache_dir()
models_dir = path_manager.get_models_dir()

# Resolve relative paths
absolute_path = path_manager.resolve_path("relative/path")

# Ensure directory exists
path_manager.ensure_dir(some_path)
```

## Best Practices

1. **Always use the core infrastructure** for configuration, paths, and logging
2. **Inherit from BasePipeline** for new pipeline components
3. **Use custom exceptions** for better error handling
4. **Validate configuration** before using it
5. **Use component-specific loggers** for better debugging
6. **Follow the established patterns** for consistency

## Migration Guide

When migrating existing components to use the core infrastructure:

1. **Update imports** to use core components
2. **Replace hard-coded paths** with PathManager
3. **Replace local config loading** with ConfigManager
4. **Update logging** to use LoggingConfig
5. **Inherit from BasePipeline** if applicable
6. **Use custom exceptions** for error handling

## Testing

Run the core infrastructure tests:

```bash
python test_core_infrastructure.py
```

This will validate:
- Directory structure
- Configuration management
- Path management
- Component integration

## Contributing

When adding new core components:

1. **Follow the established patterns**
2. **Add comprehensive documentation**
3. **Include usage examples**
4. **Add tests for new functionality**
5. **Update this README** if needed
