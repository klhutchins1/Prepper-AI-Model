import json
import os
from pathlib import Path
from typing import Dict, Any, Optional

class ConfigManager:
    """Centralized configuration management."""
    
    def __init__(self, config_dir: Optional[Path] = None):
        self.config_dir = config_dir or Path(__file__).parent.parent / "config"
        self._configs = {}
    
    def load_config(self, config_name: str) -> Dict[str, Any]:
        """Load configuration from file."""
        config_path = self.config_dir / f"{config_name}.json"
        
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # Apply environment overrides
        config = self._apply_environment_overrides(config)
        
        self._configs[config_name] = config
        return config
    
    def _apply_environment_overrides(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Apply environment-specific overrides."""
        # Get environment-specific overrides
        env = os.getenv('ENVIRONMENT', 'development')
        
        if env in config:
            # Merge environment-specific config
            base_config = {k: v for k, v in config.items() if k != env}
            env_config = config[env]
            base_config.update(env_config)
            return base_config
        
        return config
    
    def get_config(self, config_name: str) -> Dict[str, Any]:
        """Get cached configuration."""
        if config_name not in self._configs:
            return self.load_config(config_name)
        return self._configs[config_name]
    
    def save_config(self, config_name: str, config: Dict[str, Any]):
        """Save configuration to file."""
        config_path = self.config_dir / f"{config_name}.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        self._configs[config_name] = config
    
    def validate_config(self, config: Dict[str, Any], required_keys: list) -> bool:
        """Validate configuration has required keys."""
        for key in required_keys:
            if key not in config:
                raise ValueError(f"Missing required configuration key: {key}")
        return True
