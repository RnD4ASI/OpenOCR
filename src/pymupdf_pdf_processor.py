"""PDF processor module for extracting text from PDF files using PyMuPDF."""

import pymupdf4llm
from pathlib import Path
from typing import Dict, Any, Union, Optional
from loguru import logger
import inspect
from .exceptions import PDFExtractionError
from .utils import is_valid_pdf, ensure_pdf_in_input_dir, PDF_INPUT_DIR


class PyMuPDFProcessor:
    """Class for extracting text from PDF files using PyMuPDF.
    
    This class uses PyMuPDF (through pymupdf4llm) to extract text and convert PDF files
    to markdown format directly, preserving document structure better than plain
    text extraction methods.
    """
    
    def __init__(self, pymupdf_options: Optional[Dict[str, Any]] = None):
        """Initialize the PyMuPDF processor.
        
        Args:
            pymupdf_options: Options for PyMuPDF processing.
                Supported options include:
                - 'preserve_images': Whether to attempt to preserve image references (default: False).
                - 'preserve_tables': Whether to preserve table structures (default: True).
        """
        self.pymupdf_options = pymupdf_options or {}
        self.preserve_images = self.pymupdf_options.get('preserve_images', False)
        self.preserve_tables = self.pymupdf_options.get('preserve_tables', True)
        
        logger.debug(f"Initialized PyMuPDFProcessor with options: {self.pymupdf_options}")
    
    def extract_text(self, pdf_path: Union[str, Path]) -> str:
        """Extract text from a PDF file using PyMuPDF.
        
        Args:
            pdf_path: Path to the PDF file. Must be in the PDF_INPUT_DIR directory.
            
        Returns:
            Extracted text from the PDF file in markdown format.
            
        Raises:
            PDFExtractionError: If there is an error extracting text from the PDF.
            FileIOError: If the PDF file is not in the PDF_INPUT_DIR directory.
        """
        # Ensure the PDF file is in the PDF_INPUT_DIR directory
        try:
            pdf_path = ensure_pdf_in_input_dir(pdf_path)
        except Exception as e:
            raise PDFExtractionError(f"PDF file must be in the {PDF_INPUT_DIR} directory: {e}")
            
        pdf_path = Path(pdf_path)
        
        # Validate PDF file
        if not is_valid_pdf(pdf_path):
            raise PDFExtractionError(f"Invalid PDF file: {pdf_path}")
        
        try:
            logger.info(f"Extracting text from PDF using PyMuPDF: {pdf_path}")
            
            # Use pymupdf4llm to convert directly to markdown
            # Check pymupdf4llm version to see if it supports the options
            to_markdown_params = inspect.signature(pymupdf4llm.to_markdown).parameters
            
            # Prepare kwargs based on available parameters
            kwargs = {}
            
            # Add options if they are supported by the current version
            if 'preserve_images' in to_markdown_params:
                kwargs['preserve_images'] = self.preserve_images
                logger.debug(f"Setting preserve_images={self.preserve_images}")
                
            if 'preserve_tables' in to_markdown_params:
                kwargs['preserve_tables'] = self.preserve_tables
                logger.debug(f"Setting preserve_tables={self.preserve_tables}")
                
            # Call to_markdown with appropriate options
            markdown_text = pymupdf4llm.to_markdown(str(pdf_path), **kwargs)
            
            logger.debug(f"Successfully extracted {len(markdown_text)} characters from {pdf_path}")
            return markdown_text
            
        except Exception as e:
            logger.error(f"Error extracting text from PDF {pdf_path} with PyMuPDF: {e}")
            raise PDFExtractionError(f"Error extracting text from PDF {pdf_path} with PyMuPDF: {e}")
            
    def extract_with_metadata(self, pdf_path: Union[str, Path]) -> Dict[str, Any]:
        """Extract text and metadata from a PDF file.
        
        This method provides more detailed extraction including metadata.
        
        Args:
            pdf_path: Path to the PDF file. Must be in the PDF_INPUT_DIR directory.
            
        Returns:
            Dictionary containing extracted text and metadata.
            
        Raises:
            PDFExtractionError: If there is an error extracting from the PDF.
            FileIOError: If the PDF file is not in the PDF_INPUT_DIR directory.
        """
        # Ensure the PDF file is in the PDF_INPUT_DIR directory
        try:
            pdf_path = ensure_pdf_in_input_dir(pdf_path)
        except Exception as e:
            raise PDFExtractionError(f"PDF file must be in the {PDF_INPUT_DIR} directory: {e}")
            
        pdf_path = Path(pdf_path)
        
        try:
            logger.info(f"Extracting text and metadata from PDF using PyMuPDF: {pdf_path}")
            
            # Extract markdown text first
            markdown_text = self.extract_text(pdf_path)
            
            # Now extract metadata using PyMuPDF
            import fitz  # PyMuPDF
            doc = fitz.open(str(pdf_path))
            
            metadata = {
                "title": doc.metadata.get("title", ""),
                "author": doc.metadata.get("author", ""),
                "subject": doc.metadata.get("subject", ""),
                "keywords": doc.metadata.get("keywords", ""),
                "creator": doc.metadata.get("creator", ""),
                "producer": doc.metadata.get("producer", ""),
                "page_count": len(doc),
                "file_size_bytes": Path(pdf_path).stat().st_size
            }
            
            doc.close()
            
            result = {
                "text": markdown_text,
                "metadata": metadata
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error extracting from PDF {pdf_path} with PyMuPDF: {e}")
            raise PDFExtractionError(f"Error extracting from PDF {pdf_path} with PyMuPDF: {e}")
