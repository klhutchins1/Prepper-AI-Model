from pathlib import Path
from typing import Optional
import os

class PathManager:
    """Centralized path management."""
    
    def __init__(self, base_dir: Optional[Path] = None):
        self.base_dir = base_dir or Path(__file__).parent.parent.parent
        self._paths = {}
    
    def get_data_dir(self, component: str) -> Path:
        """Get data directory for component."""
        data_dir = self.base_dir / "data" / component
        data_dir.mkdir(parents=True, exist_ok=True)
        return data_dir
    
    def get_vectorstore_dir(self) -> Path:
        """Get vectorstore directory."""
        return self.get_data_dir("vectorstore")
    
    def get_cache_dir(self) -> Path:
        """Get cache directory."""
        return self.get_data_dir("cache")
    
    def get_models_dir(self) -> Path:
        """Get models directory."""
        return self.get_data_dir("models")
    
    def get_knowledge_graph_dir(self) -> Path:
        """Get knowledge graph directory."""
        return self.get_data_dir("knowledge_graph")
    
    def get_config_dir(self) -> Path:
        """Get configuration directory."""
        return self.base_dir / "core" / "config"
    
    def get_logs_dir(self) -> Path:
        """Get logs directory."""
        logs_dir = self.base_dir / "logs"
        logs_dir.mkdir(exist_ok=True)
        return logs_dir
    
    def resolve_path(self, path: str) -> Path:
        """Resolve relative path to absolute path."""
        if os.path.isabs(path):
            return Path(path)
        return self.base_dir / path
    
    def get_component_dir(self, component: str) -> Path:
        """Get directory for a specific component."""
        component_dir = self.base_dir / component
        if not component_dir.exists():
            raise FileNotFoundError(f"Component directory not found: {component_dir}")
        return component_dir
    
    def ensure_dir(self, path: Path) -> Path:
        """Ensure directory exists and return path."""
        path.mkdir(parents=True, exist_ok=True)
        return path
