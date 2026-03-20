"""Utility functions for the OpenOCR module."""

import os
import sys
from pathlib import Path
from typing import List, Optional, Union, Tuple
from loguru import logger

# Get the project root directory
PROJECT_ROOT = Path(__file__).parent.parent.absolute()
# Define input and output directories
PDF_INPUT_DIR = PROJECT_ROOT / 'pdf'
MD_OUTPUT_DIR = PROJECT_ROOT / 'md'

# Ensure the directories exist
os.makedirs(PDF_INPUT_DIR, exist_ok=True)
os.makedirs(MD_OUTPUT_DIR, exist_ok=True)

try:
    from .exceptions import FileIOError
except ImportError:
    from src.exceptions import FileIOError


def is_valid_pdf(file_path: Union[str, Path]) -> bool:
    """Check if a file is a valid PDF.
    
    Args:
        file_path: Path to the file to check.
        
    Returns:
        True if the file is a valid PDF, False otherwise.
    """
    path = Path(file_path)
    if not path.exists():
        logger.warning(f"File does not exist: {file_path}")
        return False
    
    if not path.is_file():
        logger.warning(f"Not a file: {file_path}")
        return False
    
    if path.suffix.lower() != ".pdf":
        logger.warning(f"Not a PDF file: {file_path}")
        return False
    
    # Check if file is not empty
    if path.stat().st_size == 0:
        logger.warning(f"Empty PDF file: {file_path}")
        return False
    
    return True


def get_output_path(input_path: Union[str, Path], output_dir: Optional[Union[str, Path]] = None) -> Path:
    """Generate an output path for the markdown file.
    
    Args:
        input_path: Path to the input PDF file.
        output_dir: Directory to save the output markdown file. If None, use the MD_OUTPUT_DIR.
        
    Returns:
        Path to the output markdown file.
    """
    input_path = Path(input_path)
    
    # If no output directory is specified, use the default MD_OUTPUT_DIR
    if not output_dir:
        output_dir = MD_OUTPUT_DIR
    else:
        output_dir = Path(output_dir)
        
    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    return output_dir / f"{input_path.stem}.md"


def write_to_file(content: str, output_path: Union[str, Path]) -> None:
    """Write content to a file.
    
    Args:
        content: Content to write to the file.
        output_path: Path to the output file.
        
    Raises:
        FileIOError: If there is an error writing to the file.
    """
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(content)
        logger.info(f"Successfully wrote to file: {output_path}")
    except Exception as e:
        raise FileIOError(f"Error writing to file {output_path}: {e}")


def get_pdf_files(directory: Optional[Union[str, Path]] = None) -> List[Path]:
    """Get all PDF files in a directory.
    
    Args:
        directory: Directory to search for PDF files. If None, use the PDF_INPUT_DIR.
        
    Returns:
        List of paths to PDF files.
        
    Raises:
        FileIOError: If the directory does not exist.
    """
    # If no directory is specified, use the default PDF_INPUT_DIR
    if not directory:
        dir_path = PDF_INPUT_DIR
    else:
        dir_path = Path(directory)
    
    if not dir_path.exists():
        raise FileIOError(f"Directory does not exist: {dir_path}")
    
    if not dir_path.is_dir():
        raise FileIOError(f"Not a directory: {dir_path}")
    
    return list(dir_path.glob("*.pdf"))


def extract_filename_and_extension(file_path: Union[str, Path]) -> Tuple[str, str]:
    """Extract the filename and extension from a file path.
    
    Args:
        file_path: Path to the file.
        
    Returns:
        Tuple of (filename without extension, extension with dot).
    """
    path = Path(file_path)
    return path.stem, path.suffix


def ensure_pdf_in_input_dir(pdf_path: Union[str, Path]) -> Path:
    """Ensure that a PDF file is in the PDF_INPUT_DIR.
    If it's not, raise an error.
    
    Args:
        pdf_path: Path to the PDF file.
        
    Returns:
        Path to the PDF file in the PDF_INPUT_DIR.
        
    Raises:
        FileIOError: If the PDF file is not in the PDF_INPUT_DIR.
    """
    pdf_path = Path(pdf_path)
    
    # Check if the file is in the PDF_INPUT_DIR
    if PDF_INPUT_DIR not in pdf_path.parents and pdf_path.parent != PDF_INPUT_DIR:
        raise FileIOError(f"PDF file must be in the {PDF_INPUT_DIR} directory: {pdf_path}")
    
    return pdf_path
