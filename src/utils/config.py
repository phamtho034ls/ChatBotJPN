"""
Configuration utilities
"""
from pathlib import Path
from typing import Dict, Any
import yaml


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """
    Load YAML configuration file
    
    Args:
        config_path: Path to YAML config file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    return config or {}