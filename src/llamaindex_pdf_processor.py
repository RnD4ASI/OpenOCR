"""PDF processor module for extracting text from PDF files using LlamaIndex."""

import pymupdf4llm
from llama_index.core import Document
from pathlib import Path
from typing import Dict, Any, Union, Optional, List
from loguru import logger

from .exceptions import PDFExtractionError
from .utils import is_valid_pdf, ensure_pdf_in_input_dir, PDF_INPUT_DIR


class LlamaIndexPDFProcessor:
    """Class for extracting text from PDF files using LlamaIndex.
    
    This class uses LlamaIndex and pymupdf4llm to extract text from PDF files,
    with advanced document understanding capabilities that preserve structure
    and context better than simple text extraction.
    """
    
    def __init__(self, llamaindex_options: Optional[Dict[str, Any]] = None):
        """Initialize the LlamaIndex PDF processor.
        
        Args:
            llamaindex_options: Options for LlamaIndex processing.
                Supported options include:
                - 'chunk_size': Size of text chunks (default: 1000).
                - 'chunk_overlap': Overlap between chunks (default: 200).
                - 'use_chunks': Whether to chunk the document (default: False).
        """
        self.llamaindex_options = llamaindex_options or {}
        self.chunk_size = self.llamaindex_options.get('chunk_size', 1000)
        self.chunk_overlap = self.llamaindex_options.get('chunk_overlap', 200)
        self.use_chunks = self.llamaindex_options.get('use_chunks', False)
        
        logger.debug(f"Initialized LlamaIndexPDFProcessor with options: {self.llamaindex_options}")
    
    def extract_text(self, pdf_path: Union[str, Path]) -> str:
        """Extract text from a PDF file using LlamaIndex and PyMuPDF.
        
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
            logger.info(f"Extracting text from PDF using LlamaIndex: {pdf_path}")
            
            # Create a LlamaMarkdownReader with appropriate options
            # Check if the LlamaMarkdownReader constructor accepts our parameters
            import inspect
            reader_params = inspect.signature(pymupdf4llm.LlamaMarkdownReader.__init__).parameters
            
            # Prepare kwargs based on available parameters
            kwargs = {}
            
            # Add options if they are supported by the current version
            if 'chunk_size' in reader_params:
                kwargs['chunk_size'] = self.chunk_size
                logger.debug(f"Setting chunk_size={self.chunk_size}")
                
            if 'chunk_overlap' in reader_params:
                kwargs['chunk_overlap'] = self.chunk_overlap
                logger.debug(f"Setting chunk_overlap={self.chunk_overlap}")
            
            # Create reader with configured options
            llama_reader = pymupdf4llm.LlamaMarkdownReader(**kwargs)
            
            # Load and convert the PDF to LlamaIndex documents
            # Check if load_data accepts additional parameters
            load_data_params = inspect.signature(llama_reader.load_data).parameters
            load_kwargs = {}
            
            # Add any additional load_data parameters if supported
            if 'use_chunks' in load_data_params:
                load_kwargs['use_chunks'] = self.use_chunks
                logger.debug(f"Setting use_chunks={self.use_chunks} for load_data")
                
            documents = llama_reader.load_data(str(pdf_path), **load_kwargs)
            
            # Combine all documents into a single markdown text
            if self.use_chunks:
                # Return documents as they are (already chunked by LlamaIndex)
                markdown_text = "\n\n---\n\n".join([doc.text for doc in documents])
            else:
                # Combine all text into a single document
                markdown_text = "\n\n".join([doc.text for doc in documents])
            
            logger.debug(f"Successfully extracted {len(markdown_text)} characters from {pdf_path}")
            return markdown_text
            
        except Exception as e:
            logger.error(f"Error extracting text from PDF {pdf_path} with LlamaIndex: {e}")
            raise PDFExtractionError(f"Error extracting text from PDF {pdf_path} with LlamaIndex: {e}")
    
    def extract_documents(self, pdf_path: Union[str, Path]) -> List[Document]:
        """Extract text as LlamaIndex Document objects.
        
        This is useful if you want to use the documents directly with LlamaIndex
        for further processing like embedding, indexing, or querying.
        
        Args:
            pdf_path: Path to the PDF file. Must be in the PDF_INPUT_DIR directory.
            
        Returns:
            List of LlamaIndex Document objects.
            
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
            logger.info(f"Extracting LlamaIndex documents from PDF: {pdf_path}")
            
            # Create a LlamaMarkdownReader with appropriate options
            # Check if the LlamaMarkdownReader constructor accepts our parameters
            import inspect
            reader_params = inspect.signature(pymupdf4llm.LlamaMarkdownReader.__init__).parameters
            
            # Prepare kwargs based on available parameters
            kwargs = {}
            
            # Add options if they are supported by the current version
            if 'chunk_size' in reader_params:
                kwargs['chunk_size'] = self.chunk_size
                logger.debug(f"Setting chunk_size={self.chunk_size}")
                
            if 'chunk_overlap' in reader_params:
                kwargs['chunk_overlap'] = self.chunk_overlap
                logger.debug(f"Setting chunk_overlap={self.chunk_overlap}")
            
            # Create reader with configured options
            llama_reader = pymupdf4llm.LlamaMarkdownReader(**kwargs)
            
            # Load and convert the PDF to LlamaIndex documents
            # Check if load_data accepts additional parameters
            load_data_params = inspect.signature(llama_reader.load_data).parameters
            load_kwargs = {}
            
            # Add any additional load_data parameters if supported
            if 'use_chunks' in load_data_params:
                load_kwargs['use_chunks'] = self.use_chunks
                logger.debug(f"Setting use_chunks={self.use_chunks} for load_data")
                
            documents = llama_reader.load_data(str(pdf_path), **load_kwargs)
            
            logger.debug(f"Successfully extracted {len(documents)} LlamaIndex documents from {pdf_path}")
            return documents
            
        except Exception as e:
            logger.error(f"Error extracting documents from PDF {pdf_path} with LlamaIndex: {e}")
            raise PDFExtractionError(f"Error extracting documents from PDF {pdf_path} with LlamaIndex: {e}")
