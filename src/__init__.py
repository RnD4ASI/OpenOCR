"""OpenOCR module for converting PDF files to Markdown format.

This module provides functionality to convert PDF files to Markdown format using
textract for PDF text extraction and markitdown for Markdown conversion.

Typical usage example:
    ```python
    from openocr import OpenOCR

    # Initialize with default settings
    ocr = OpenOCR()

    # Convert a PDF file to Markdown
    ocr.convert_pdf_to_markdown('input.pdf', 'output.md')

    # Or use the context manager
    with OpenOCR(config_path='config.yaml') as ocr:
        ocr.convert_pdf_to_markdown('input.pdf')
    ```
"""

__version__ = '1.0.0'

import os
from pathlib import Path
from typing import Dict, Any, Union, Optional, List
from loguru import logger

from .config import Config
from .textract_pdf_processor import TextractPDFProcessor
from .markitdown_pdf_processor import MarkItDownConverter
from .amazon_textract_pdf_processor import AmazonTextractProcessor
from .pymupdf_pdf_processor import PyMuPDFProcessor
from .llamaindex_pdf_processor import LlamaIndexPDFProcessor
from .deepseekocr_pdf_processor import DeepSeekOCR2Processor
from .lightonocr_pdf_processor import LightOnOCRProcessor
from .glmocr_pdf_processor import GLMOCRProcessor
from .paddleocr_pdf_processor import PaddleOCRVLProcessor
from .utils import get_output_path, write_to_file, get_pdf_files, PDF_INPUT_DIR, MD_OUTPUT_DIR
from .exceptions import OpenOCRError, PDFExtractionError, MarkdownConversionError, FileIOError


class OpenOCR:
    """Main class for the OpenOCR module.
    
    This class provides functionality to convert PDF files to Markdown format.
    It uses textract for PDF text extraction and markitdown for Markdown conversion.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize the OpenOCR module.
        
        Args:
            config_path: Path to the configuration file. If None, use default config.
        """
        self.config = Config(config_path)
        logger.info("Initializing OpenOCR module")
        
        # Initialize the PDF processors and Markdown converter
        self.pdf_processor = TextractPDFProcessor(self.config.get_textract_options())
        self.markdown_converter = MarkItDownConverter(self.config.get_markdown_options())
        
        # Initialize Amazon Textract processor if AWS credentials are available
        aws_options = self.config.get('aws_options', {})
        self.amazon_textract_processor = None
        if aws_options:
            try:
                self.amazon_textract_processor = AmazonTextractProcessor(aws_options)
                logger.info("Amazon Textract processor initialized successfully")
            except Exception as e:
                logger.warning(f"Could not initialize Amazon Textract processor: {e}")
        
        # Initialize PyMuPDF processor
        pymupdf_options = self.config.get('pymupdf_options', {})
        try:
            self.pymupdf_processor = PyMuPDFProcessor(pymupdf_options)
            logger.info("PyMuPDF processor initialized successfully")
        except Exception as e:
            self.pymupdf_processor = None
            logger.warning(f"Could not initialize PyMuPDF processor: {e}")
            
        # Initialize LlamaIndex processor
        llamaindex_options = self.config.get('llamaindex_options', {})
        try:
            self.llamaindex_processor = LlamaIndexPDFProcessor(llamaindex_options)
            logger.info("LlamaIndex processor initialized successfully")
        except Exception as e:
            self.llamaindex_processor = None
            logger.warning(f"Could not initialize LlamaIndex processor: {e}")

        # Initialize DeepSeek-OCR-2 processor
        deepseekocr_options = self.config.get('deepseekocr', {})
        self.deepseekocr_processor = None
        try:
            self.deepseekocr_processor = DeepSeekOCR2Processor(deepseekocr_options)
            logger.info("DeepSeek-OCR-2 processor initialized successfully")
        except Exception as e:
            logger.warning(f"Could not initialize DeepSeek-OCR-2 processor: {e}")

        # Initialize LightOnOCR-2-1B processor
        lightonocr_options = self.config.get('lightonocr', {})
        self.lightonocr_processor = None
        try:
            self.lightonocr_processor = LightOnOCRProcessor(lightonocr_options)
            logger.info("LightOnOCR-2-1B processor initialized successfully")
        except Exception as e:
            logger.warning(f"Could not initialize LightOnOCR-2-1B processor: {e}")

        # Initialize GLM-OCR processor
        glmocr_options = self.config.get('glmocr', {})
        self.glmocr_processor = None
        try:
            self.glmocr_processor = GLMOCRProcessor(glmocr_options)
            logger.info("GLM-OCR processor initialized successfully")
        except Exception as e:
            logger.warning(f"Could not initialize GLM-OCR processor: {e}")

        # Initialize PaddleOCR-VL-1.5 processor
        paddleocr_options = self.config.get('paddleocr', {})
        self.paddleocr_processor = None
        try:
            self.paddleocr_processor = PaddleOCRVLProcessor(paddleocr_options)
            logger.info("PaddleOCR-VL-1.5 processor initialized successfully")
        except Exception as e:
            logger.warning(f"Could not initialize PaddleOCR-VL-1.5 processor: {e}")

    def __enter__(self):
        """Context manager entry point.
        
        Returns:
            The OpenOCR instance.
        """
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit point."""
        logger.info("Exiting OpenOCR module")
    
    def convert_pdf_to_markdown_with_textract(
        self, pdf_path: Union[str, Path], output_path: Optional[Union[str, Path]] = None
    ) -> str:
        """Convert a PDF file to Markdown format using textract.
        
        Args:
            pdf_path: Path to the PDF file. Must be in the PDF_INPUT_DIR directory.
            output_path: Path to save the output Markdown file. If None, save to the MD_OUTPUT_DIR directory.
            
        Returns:
            Path to the output Markdown file.
            
        Raises:
            PDFExtractionError: If there is an error extracting text from the PDF.
            MarkdownConversionError: If there is an error converting text to Markdown.
            FileIOError: If there is an error writing to the output file or if the PDF file is not in the PDF_INPUT_DIR directory.
        """
        logger.info(f"Converting PDF to Markdown using textract: {pdf_path}")
        
        # Extract text from PDF
        extracted_text = self.pdf_processor.extract_text(pdf_path)
        
        # Convert text to Markdown
        markdown_text = self.markdown_converter.convert_to_markdown(extracted_text)
        
        # Determine output path
        if not output_path:
            output_path = get_output_path(pdf_path, self.config.get_output_dir())
        
        # Write to file
        write_to_file(markdown_text, output_path)
        
        return str(output_path)
    
    def convert_pdf_to_markdown_with_markitdown(
        self, pdf_path: Union[str, Path], output_path: Optional[Union[str, Path]] = None
    ) -> str:
        """Convert a PDF file to Markdown format using markitdown directly.
        
        This method uses textract for PDF text extraction and markitdown for conversion,
        but does not modify or pre-process the text in between.
        
        Args:
            pdf_path: Path to the PDF file. Must be in the PDF_INPUT_DIR directory.
            output_path: Path to save the output Markdown file. If None, save to the MD_OUTPUT_DIR directory.
            
        Returns:
            Path to the output Markdown file.
            
        Raises:
            PDFExtractionError: If there is an error extracting text from the PDF.
            MarkdownConversionError: If there is an error converting text to Markdown.
            FileIOError: If there is an error writing to the output file or if the PDF file is not in the PDF_INPUT_DIR directory.
        """
        logger.info(f"Converting PDF to Markdown using markitdown: {pdf_path}")
        
        # Extract text from PDF
        extracted_text = self.pdf_processor.extract_text(pdf_path)
        
        # Convert text to Markdown
        markdown_text = self.markdown_converter.convert_to_markdown(extracted_text)
        
        # Determine output path
        if not output_path:
            output_path = get_output_path(pdf_path, self.config.get_output_dir())
        
        # Write to file
        write_to_file(markdown_text, output_path)
        
        return str(output_path)
    
    def convert_pdf_to_markdown_with_amazon_textract(
        self, pdf_path: Union[str, Path], output_path: Optional[Union[str, Path]] = None
    ) -> str:
        """Convert a PDF file to Markdown format using Amazon Textract.
        
        This method uses Amazon's Textract service for text extraction and then uses
        MarkItDown for conversion to Markdown. It requires AWS credentials to be configured
        and internet access.
        
        Args:
            pdf_path: Path to the PDF file. Must be in the PDF_INPUT_DIR directory.
            output_path: Path to save the output Markdown file. If None, save to the MD_OUTPUT_DIR directory.
            
        Returns:
            Path to the output Markdown file.
            
        Raises:
            PDFExtractionError: If there is an error extracting text from the PDF.
            MarkdownConversionError: If there is an error converting text to Markdown.
            FileIOError: If there is an error writing to the output file or if the PDF file is not in the PDF_INPUT_DIR directory.
            ValueError: If Amazon Textract processor is not available.
        """
        logger.info(f"Converting PDF to Markdown using Amazon Textract: {pdf_path}")
        
        # Check if Amazon Textract processor is available
        if self.amazon_textract_processor is None:
            error_msg = "Amazon Textract processor is not available. Check AWS credentials configuration."
            logger.error(error_msg)
            raise ValueError(error_msg)
        
        # Extract text from PDF using Amazon Textract
        extracted_text = self.amazon_textract_processor.extract_text(pdf_path)
        
        # Convert text to Markdown
        markdown_text = self.markdown_converter.convert_to_markdown(extracted_text)
        
        # Determine output path
        if not output_path:
            output_path = get_output_path(pdf_path, self.config.get_output_dir())
        
        # Write to file
        write_to_file(markdown_text, output_path)
        
        return str(output_path)
        
    def convert_pdf_to_markdown_with_pymupdf(
        self, pdf_path: Union[str, Path], output_path: Optional[Union[str, Path]] = None
    ) -> str:
        """Convert a PDF file to Markdown format using PyMuPDF.
        
        This method uses PyMuPDF (through pymupdf4llm) for both text extraction and conversion
        to Markdown in a single step. It provides superior formatting by preserving document
        structure better than plain text extraction methods.
        
        Args:
            pdf_path: Path to the PDF file. Must be in the PDF_INPUT_DIR directory.
            output_path: Path to save the output Markdown file. If None, save to the MD_OUTPUT_DIR directory.
            
        Returns:
            Path to the output Markdown file.
            
        Raises:
            PDFExtractionError: If there is an error extracting text from the PDF.
            MarkdownConversionError: If there is an error converting text to Markdown.
            FileIOError: If there is an error writing to the output file or if the PDF file is not in the PDF_INPUT_DIR directory.
            ValueError: If PyMuPDF processor is not available.
        """
        logger.info(f"Converting PDF to Markdown using PyMuPDF: {pdf_path}")
        
        # Check if PyMuPDF processor is available
        if self.pymupdf_processor is None:
            error_msg = "PyMuPDF processor is not available. Ensure pymupdf and pymupdf4llm are installed."
            logger.error(error_msg)
            raise ValueError(error_msg)
        
        # Extract text in markdown format directly from PDF using PyMuPDF
        markdown_text = self.pymupdf_processor.extract_text(pdf_path)
        
        # Determine output path
        if not output_path:
            output_path = get_output_path(pdf_path, self.config.get_output_dir())
        
        # Write to file
        write_to_file(markdown_text, output_path)
        
        return str(output_path)
        
    def convert_pdf_to_markdown_with_llamaindex(
        self, pdf_path: Union[str, Path], output_path: Optional[Union[str, Path]] = None
    ) -> str:
        """Convert a PDF file to Markdown format using LlamaIndex.
        
        This method uses LlamaIndex's document loading capabilities via pymupdf4llm
        to extract and convert PDF to Markdown with advanced document understanding.
        It provides superior structure preservation and semantic awareness.
        
        Args:
            pdf_path: Path to the PDF file. Must be in the PDF_INPUT_DIR directory.
            output_path: Path to save the output Markdown file. If None, save to the MD_OUTPUT_DIR directory.
            
        Returns:
            Path to the output Markdown file.
            
        Raises:
            PDFExtractionError: If there is an error extracting text from the PDF.
            MarkdownConversionError: If there is an error converting text to Markdown.
            FileIOError: If there is an error writing to the output file or if the PDF file is not in the PDF_INPUT_DIR directory.
            ValueError: If LlamaIndex processor is not available.
        """
        logger.info(f"Converting PDF to Markdown using LlamaIndex: {pdf_path}")
        
        # Check if LlamaIndex processor is available
        if self.llamaindex_processor is None:
            error_msg = "LlamaIndex processor is not available. Ensure llama-index and pymupdf4llm are installed."
            logger.error(error_msg)
            raise ValueError(error_msg)
        
        # Extract text in markdown format using LlamaIndex
        markdown_text = self.llamaindex_processor.extract_text(pdf_path)
        
        # Determine output path
        if not output_path:
            output_path = get_output_path(pdf_path, self.config.get_output_dir())
        
        # Write to file
        write_to_file(markdown_text, output_path)
        
        return str(output_path)

    def convert_pdf_to_markdown_with_deepseekocr(
        self, pdf_path: Union[str, Path], output_path: Optional[Union[str, Path]] = None
    ) -> str:
        """Convert a PDF file to Markdown format using DeepSeek-OCR-2.

        This method uses the DeepSeek-OCR-2 vision-language model to convert
        document pages to markdown. Requires CUDA GPU and transformers==4.46.3.

        Args:
            pdf_path: Path to the PDF file. Must be in the PDF_INPUT_DIR directory.
            output_path: Path to save the output Markdown file. If None, save to the MD_OUTPUT_DIR directory.

        Returns:
            Path to the output Markdown file.

        Raises:
            PDFExtractionError: If there is an error extracting text from the PDF.
            FileIOError: If there is an error writing to the output file.
            ValueError: If DeepSeek-OCR-2 processor is not available.
        """
        logger.info(f"Converting PDF to Markdown using DeepSeek-OCR-2: {pdf_path}")

        if self.deepseekocr_processor is None:
            error_msg = (
                "DeepSeek-OCR-2 processor is not available. "
                "Requires: CUDA GPU, transformers==4.46.3, flash-attn, einops, addict, easydict."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)

        markdown_text = self.deepseekocr_processor.extract_text(pdf_path)

        if not output_path:
            output_path = get_output_path(pdf_path, self.config.get_output_dir())

        write_to_file(markdown_text, output_path)
        return str(output_path)

    def convert_pdf_to_markdown_with_lightonocr(
        self, pdf_path: Union[str, Path], output_path: Optional[Union[str, Path]] = None
    ) -> str:
        """Convert a PDF file to Markdown format using LightOnOCR-2-1B.

        This method uses the LightOnOCR-2-1B vision-language model for
        end-to-end OCR. Supports MPS, CUDA, and CPU.
        Requires transformers>=5.0.0.

        Args:
            pdf_path: Path to the PDF file. Must be in the PDF_INPUT_DIR directory.
            output_path: Path to save the output Markdown file. If None, save to the MD_OUTPUT_DIR directory.

        Returns:
            Path to the output Markdown file.

        Raises:
            PDFExtractionError: If there is an error extracting text from the PDF.
            FileIOError: If there is an error writing to the output file.
            ValueError: If LightOnOCR processor is not available.
        """
        logger.info(f"Converting PDF to Markdown using LightOnOCR-2-1B: {pdf_path}")

        if self.lightonocr_processor is None:
            error_msg = (
                "LightOnOCR-2-1B processor is not available. "
                "Requires: transformers>=5.0.0 (from source), pypdfium2, pillow."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)

        markdown_text = self.lightonocr_processor.extract_text(pdf_path)

        if not output_path:
            output_path = get_output_path(pdf_path, self.config.get_output_dir())

        write_to_file(markdown_text, output_path)
        return str(output_path)

    def convert_pdf_to_markdown_with_glmocr(
        self, pdf_path: Union[str, Path], output_path: Optional[Union[str, Path]] = None
    ) -> str:
        """Convert a PDF file to Markdown format using GLM-OCR.

        This method uses the GLM-OCR vision-language model (0.9B parameters)
        for document text recognition. Requires transformers>=5.0.0.

        Args:
            pdf_path: Path to the PDF file. Must be in the PDF_INPUT_DIR directory.
            output_path: Path to save the output Markdown file. If None, save to the MD_OUTPUT_DIR directory.

        Returns:
            Path to the output Markdown file.

        Raises:
            PDFExtractionError: If there is an error extracting text from the PDF.
            FileIOError: If there is an error writing to the output file.
            ValueError: If GLM-OCR processor is not available.
        """
        logger.info(f"Converting PDF to Markdown using GLM-OCR: {pdf_path}")

        if self.glmocr_processor is None:
            error_msg = (
                "GLM-OCR processor is not available. "
                "Requires: transformers>=5.0.0 (from source)."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)

        markdown_text = self.glmocr_processor.extract_text(pdf_path)

        if not output_path:
            output_path = get_output_path(pdf_path, self.config.get_output_dir())

        write_to_file(markdown_text, output_path)
        return str(output_path)

    def convert_pdf_to_markdown_with_paddleocr(
        self, pdf_path: Union[str, Path], output_path: Optional[Union[str, Path]] = None
    ) -> str:
        """Convert a PDF file to Markdown format using PaddleOCR-VL-1.5.

        This method uses the PaddleOCR-VL-1.5 vision-language model (0.9B
        parameters) for document text recognition. Requires transformers>=5.0.0.

        Args:
            pdf_path: Path to the PDF file. Must be in the PDF_INPUT_DIR directory.
            output_path: Path to save the output Markdown file. If None, save to the MD_OUTPUT_DIR directory.

        Returns:
            Path to the output Markdown file.

        Raises:
            PDFExtractionError: If there is an error extracting text from the PDF.
            FileIOError: If there is an error writing to the output file.
            ValueError: If PaddleOCR-VL processor is not available.
        """
        logger.info(f"Converting PDF to Markdown using PaddleOCR-VL-1.5: {pdf_path}")

        if self.paddleocr_processor is None:
            error_msg = (
                "PaddleOCR-VL-1.5 processor is not available. "
                "Requires: transformers>=5.0.0 (from source)."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)

        markdown_text = self.paddleocr_processor.extract_text(pdf_path)

        if not output_path:
            output_path = get_output_path(pdf_path, self.config.get_output_dir())

        write_to_file(markdown_text, output_path)
        return str(output_path)

    def convert_pdf_to_markdown(
        self, pdf_path: Union[str, Path], output_path: Optional[Union[str, Path]] = None, method: str = "textract"
    ) -> str:
        """Convert a PDF file to Markdown format.

        Args:
            pdf_path: Path to the PDF file. Must be in the PDF_INPUT_DIR directory.
            output_path: Path to save the output Markdown file. If None, save to the MD_OUTPUT_DIR directory.
            method: Conversion method to use. Options: "textract", "markitdown",
                   "amazon-textract", "pymupdf", "llamaindex", "deepseekocr",
                   "lightonocr", or "glmocr".

        Returns:
            Path to the output Markdown file.

        Raises:
            ValueError: If an invalid method is specified.
            PDFExtractionError: If there is an error extracting text from the PDF.
            MarkdownConversionError: If there is an error converting text to Markdown.
            FileIOError: If there is an error writing to the output file or if the PDF file is not in the PDF_INPUT_DIR directory.
        """
        method = method.lower()

        if method == "textract":
            return self.convert_pdf_to_markdown_with_textract(pdf_path, output_path)
        elif method == "markitdown":
            return self.convert_pdf_to_markdown_with_markitdown(pdf_path, output_path)
        elif method in ["amazon-textract", "amazon_textract", "amazontextract"]:
            return self.convert_pdf_to_markdown_with_amazon_textract(pdf_path, output_path)
        elif method in ["pymupdf", "pymu-pdf", "pymu"]:
            return self.convert_pdf_to_markdown_with_pymupdf(pdf_path, output_path)
        elif method in ["llamaindex", "llama-index", "llama"]:
            return self.convert_pdf_to_markdown_with_llamaindex(pdf_path, output_path)
        elif method in ["deepseekocr", "deepseek-ocr2", "deepseek_ocr2", "deepseek"]:
            return self.convert_pdf_to_markdown_with_deepseekocr(pdf_path, output_path)
        elif method in ["lightonocr", "light-on-ocr", "lighton"]:
            return self.convert_pdf_to_markdown_with_lightonocr(pdf_path, output_path)
        elif method in ["glmocr", "glm-ocr", "glm_ocr", "glm"]:
            return self.convert_pdf_to_markdown_with_glmocr(pdf_path, output_path)
        elif method in ["paddleocr", "paddle", "paddleocr-vl"]:
            return self.convert_pdf_to_markdown_with_paddleocr(pdf_path, output_path)
        else:
            valid_methods = [
                "textract", "markitdown", "amazon-textract", "pymupdf",
                "llamaindex", "deepseekocr", "lightonocr", "glmocr",
                "paddleocr",
            ]
            raise ValueError(f"Invalid method: {method}. Options: {', '.join([f"'{m}'" for m in valid_methods])}.")
    
    def batch_convert(
        self, pdf_dir: Optional[Union[str, Path]] = None, output_dir: Optional[Union[str, Path]] = None, method: str = "textract"
    ) -> List[str]:
        """Convert all PDF files in a directory to Markdown format.
        
        Args:
            pdf_dir: Directory containing PDF files to convert. If None, use the PDF_INPUT_DIR directory.
            output_dir: Directory to save the output Markdown files. If None, use the MD_OUTPUT_DIR directory.
            method: Conversion method to use. Options: "textract" or "markitdown".
            
        Returns:
            List of paths to the output Markdown files.
            
        Raises:
            FileIOError: If the directory does not exist.
            ValueError: If an invalid method is specified.
            PDFExtractionError: If there is an error extracting text from the PDF.
            MarkdownConversionError: If there is an error converting text to Markdown.
        """
        # If no PDF directory is specified, use the default PDF_INPUT_DIR
        if pdf_dir is None:
            pdf_dir = PDF_INPUT_DIR
            
        logger.info(f"Batch converting PDF files in directory: {pdf_dir}")
        
        # Get all PDF files in the directory
        pdf_files = get_pdf_files(pdf_dir)
        
        if not pdf_files:
            logger.warning(f"No PDF files found in directory: {pdf_dir}")
            return []
        
        # Convert each PDF file
        output_paths = []
        for pdf_file in pdf_files:
            try:
                output_path = self.convert_pdf_to_markdown(pdf_file, output_dir=output_dir, method=method)
                output_paths.append(output_path)
            except (PDFExtractionError, MarkdownConversionError, FileIOError) as e:
                logger.error(f"Error converting {pdf_file}: {e}")
                continue
        
        return output_paths


# Provide direct access to exceptions
__all__ = [
    'OpenOCR',
    'OpenOCRError',
    'PDFExtractionError',
    'MarkdownConversionError',
    'FileIOError',
    'Config'
]
