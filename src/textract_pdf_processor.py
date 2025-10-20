"""PDF processor module for extracting text from PDF files using textract."""

import textract
from pathlib import Path
from typing import Dict, Any, Union, Optional
from loguru import logger

from .exceptions import PDFExtractionError
from .utils import is_valid_pdf, ensure_pdf_in_input_dir, PDF_INPUT_DIR


class TextractPDFProcessor:
    """Class for extracting text from PDF files using textract."""
    
    def __init__(self, textract_options: Optional[Dict[str, Any]] = None):
        """Initialize the PDF processor.
        
        Args:
            textract_options: Options to pass to textract.
        """
        self.textract_options = textract_options or {}
        logger.debug(f"Initialized TextractPDFProcessor with options: {self.textract_options}")
    
    def extract_text(self, pdf_path: Union[str, Path]) -> str:
        """Extract text from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file. Must be in the PDF_INPUT_DIR directory.
            
        Returns:
            Extracted text from the PDF file.
            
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
            logger.info(f"Extracting text from PDF: {pdf_path}")
            
            # Extract text using textract with options
            method = self.textract_options.get('method', 'pdftotext')
            encoding = self.textract_options.get('encoding', 'utf-8')
            layout = self.textract_options.get('layout', True)
            
            # Build the extraction options
            extract_kwargs = {
                'method': method,
                'encoding': encoding,
                'layout': layout
            }
            
            # Remove None values
            extract_kwargs = {k: v for k, v in extract_kwargs.items() if v is not None}
            
            # Extract text from PDF
            text = textract.process(str(pdf_path), **extract_kwargs).decode(encoding)
            
            logger.debug(f"Successfully extracted {len(text)} characters from {pdf_path}")
            return text
            
        except Exception as e:
            logger.error(f"Error extracting text from PDF {pdf_path}: {e}")
            raise PDFExtractionError(f"Error extracting text from PDF {pdf_path}: {e}")
