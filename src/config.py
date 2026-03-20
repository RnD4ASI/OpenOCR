"""Configuration settings for the OpenOCR module."""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from loguru import logger

# Import path constants
from .utils import PDF_INPUT_DIR, MD_OUTPUT_DIR

from .exceptions import ConfigurationError


class Config:
    """Configuration class for the OpenOCR module."""
    
    DEFAULT_CONFIG = {
        "output_dir": str(MD_OUTPUT_DIR),  # Default to the MD_OUTPUT_DIR
        "input_dir": str(PDF_INPUT_DIR),   # Default to the PDF_INPUT_DIR
        "log_level": "INFO",
        "textract": {
            "method": "pdftotext",  # Default extraction method
            "layout": True,  # Preserve layout
            "encoding": "utf-8"  # Default encoding
        },
        "markdown": {
            "strip_html": True,  # Remove HTML tags
            "heading_style": "atx",  # ATX style headings (# Heading)
            "bullets": "-",  # Bullet style
            "code_block_style": "fenced",  # ```code``` style
            "preserve_tables": True  # Preserve tables when found
        },
        "deepseekocr": {
            "model_path": None,  # None = use default local model path
            "dpi": 400,
            "base_size": 1024,
            "image_size": 768,
            "prompt": "<image>\n<|grounding|>Convert the document to markdown."
        },
        "lightonocr": {
            "model_path": None,
            "dpi": 400,
            "max_new_tokens": 4096
        },
        "glmocr": {
            "model_path": None,
            "dpi": 400,
            "max_new_tokens": 8192,
            "prompt": "Text Recognition:"
        },
        "paddleocr": {
            "model_path": None,
            "dpi": 400,
            "max_new_tokens": 4096,
            "prompt": "OCR:"
        }
    }
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize the configuration.
        
        Args:
            config_path: Path to the configuration file. If None, use default config.
        """
        self.config = self.DEFAULT_CONFIG.copy()
        
        if config_path:
            self._load_config(config_path)
        
        # Ensure input and output directories exist
        # Always use the fixed PDF_INPUT_DIR and MD_OUTPUT_DIR regardless of config
        os.makedirs(PDF_INPUT_DIR, exist_ok=True)
        os.makedirs(MD_OUTPUT_DIR, exist_ok=True)
        
        # Override any user config to ensure we use the correct directories
        self.config["output_dir"] = str(MD_OUTPUT_DIR)
        self.config["input_dir"] = str(PDF_INPUT_DIR)
        
        # Configure logger
        logger.configure(handlers=[{"sink": os.sys.stderr, "level": self.config["log_level"]}])
    
    def _load_config(self, config_path: str) -> None:
        """Load configuration from a YAML file.
        
        Args:
            config_path: Path to the configuration file.
            
        Raises:
            ConfigurationError: If there is an error loading the configuration file.
        """
        try:
            config_file = Path(config_path)
            if not config_file.exists():
                raise ConfigurationError(f"Configuration file not found: {config_path}")
            
            with open(config_file, "r") as f:
                user_config = yaml.safe_load(f)
            
            if not user_config:
                return
            
            # Update the default config with user settings
            self._update_config(self.config, user_config)
            
        except Exception as e:
            raise ConfigurationError(f"Error loading configuration: {e}")
    
    def _update_config(self, default_config: Dict[str, Any], user_config: Dict[str, Any]) -> None:
        """Recursively update the default configuration with user settings.
        
        Args:
            default_config: The default configuration dictionary.
            user_config: The user configuration dictionary.
        """
        for key, value in user_config.items():
            if key in default_config:
                if isinstance(value, dict) and isinstance(default_config[key], dict):
                    self._update_config(default_config[key], value)
                else:
                    default_config[key] = value
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get a configuration value.
        
        Args:
            key: The configuration key.
            default: The default value if the key is not found.
            
        Returns:
            The configuration value.
        """
        return self.config.get(key, default)
    
    def get_textract_options(self) -> Dict[str, Any]:
        """Get the textract options.
        
        Returns:
            The textract options as a dictionary.
        """
        return self.config.get("textract", {})
    
    def get_markdown_options(self) -> Dict[str, Any]:
        """Get the markdown options.
        
        Returns:
            The markdown options as a dictionary.
        """
        return self.config.get("markdown", {})
    
    def get_output_dir(self) -> str:
        """Get the output directory.
        
        Returns:
            The output directory path (always MD_OUTPUT_DIR).
        """
        # Always return MD_OUTPUT_DIR regardless of config settings
        return str(MD_OUTPUT_DIR)
    
    def get_input_dir(self) -> str:
        """Get the input directory.

        Returns:
            The input directory path (always PDF_INPUT_DIR).
        """
        # Always return PDF_INPUT_DIR regardless of config settings
        return str(PDF_INPUT_DIR)

    def get_deepseekocr_options(self) -> Dict[str, Any]:
        """Get the DeepSeek-OCR-2 options.

        Returns:
            The DeepSeek-OCR-2 options as a dictionary.
        """
        return self.config.get("deepseekocr", {})

    def get_lightonocr_options(self) -> Dict[str, Any]:
        """Get the LightOnOCR-2-1B options.

        Returns:
            The LightOnOCR options as a dictionary.
        """
        return self.config.get("lightonocr", {})

    def get_glmocr_options(self) -> Dict[str, Any]:
        """Get the GLM-OCR options.

        Returns:
            The GLM-OCR options as a dictionary.
        """
        return self.config.get("glmocr", {})

    def get_paddleocr_options(self) -> Dict[str, Any]:
        """Get the PaddleOCR-VL-1.5 options.

        Returns:
            The PaddleOCR-VL options as a dictionary.
        """
        return self.config.get("paddleocr", {})
