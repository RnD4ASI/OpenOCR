"""PDF processor module for extracting text from PDF files using amazon-textract-textractor."""

import os
import boto3
from pathlib import Path
from typing import Dict, Any, Union, Optional, List
from loguru import logger

from textractor import Textractor
from textractor.data.constants import TextractFeatures
from textractor.visualizers.entitylist import EntityList

from .exceptions import PDFExtractionError
from .utils import is_valid_pdf, ensure_pdf_in_input_dir, PDF_INPUT_DIR


class AmazonTextractProcessor:
    """Class for extracting text from PDF files using Amazon Textract's textractor package.
    
    This class requires AWS credentials to be properly configured and internet access.
    It uses Amazon's Textract service to extract text from PDF files.
    """
    
    def __init__(self, textract_options: Optional[Dict[str, Any]] = None):
        """Initialize the Amazon Textract processor.
        
        Args:
            textract_options: Options for Amazon Textract processing.
                Supported options include:
                - 'features': List of Amazon Textract features to enable.
                  Default is [TextractFeatures.TABLES, TextractFeatures.FORMS].
                - 'region_name': AWS region name. Default is 'us-east-1'.
                - 'aws_access_key_id': AWS access key ID.
                - 'aws_secret_access_key': AWS secret access key.
        """
        self.textract_options = textract_options or {}
        
        # Get AWS credentials from options or environment variables
        aws_access_key = self.textract_options.get('aws_access_key_id', os.environ.get('AWS_ACCESS_KEY_ID'))
        aws_secret_key = self.textract_options.get('aws_secret_access_key', os.environ.get('AWS_SECRET_ACCESS_KEY'))
        region_name = self.textract_options.get('region_name', 'us-east-1')
        
        # Create a session with credentials
        self.session = boto3.Session(
            aws_access_key_id=aws_access_key,
            aws_secret_access_key=aws_secret_key,
            region_name=region_name
        )
        
        # Initialize Textractor client
        self.textractor = Textractor(session=self.session)
        
        # Features to extract
        self.features = self.textract_options.get(
            'features', [TextractFeatures.TABLES, TextractFeatures.FORMS]
        )
        
        logger.debug(f"Initialized AmazonTextractProcessor with region: {region_name}")
    
    def extract_text(self, pdf_path: Union[str, Path]) -> str:
        """Extract text from a PDF file using Amazon Textract.
        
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
            logger.info(f"Extracting text from PDF using Amazon Textract: {pdf_path}")
            
            # Process PDF with Amazon Textract
            try:
                # Document analysis approach - processes the file with specified features
                document = self.textractor.process_document(
                    file_source=str(pdf_path),
                    features=self.features
                )
                
                # Get raw text in reading order
                extracted_text = document.get_text()
                
                # If no text is found, try the raw text extraction approach
                if not extracted_text:
                    logger.info("No text found with document analysis, trying raw text detection")
                    document = self.textractor.detect_document_text(file_source=str(pdf_path))
                    extracted_text = document.get_text()
                
                logger.debug(f"Successfully extracted {len(extracted_text)} characters from {pdf_path}")
                return extracted_text
                
            except Exception as api_err:
                logger.error(f"Amazon Textract API error: {api_err}")
                raise PDFExtractionError(f"Amazon Textract API error: {api_err}")
            
        except Exception as e:
            logger.error(f"Error extracting text from PDF {pdf_path} with Amazon Textract: {e}")
            raise PDFExtractionError(f"Error extracting text from PDF {pdf_path} with Amazon Textract: {e}")
    
    def extract_tables(self, pdf_path: Union[str, Path]) -> List[Dict]:
        """Extract tables from a PDF file using Amazon Textract.
        
        Args:
            pdf_path: Path to the PDF file. Must be in the PDF_INPUT_DIR directory.
            
        Returns:
            List of extracted tables as dictionaries.
            
        Raises:
            PDFExtractionError: If there is an error extracting tables from the PDF.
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
            logger.info(f"Extracting tables from PDF using Amazon Textract: {pdf_path}")
            
            # Process PDF with Amazon Textract with TABLES feature
            features = [TextractFeatures.TABLES]
            document = self.textractor.process_document(
                file_source=str(pdf_path),
                features=features
            )
            
            # Extract tables as pandas DataFrames and convert to dictionaries
            tables = []
            try:
                # Get all tables from the document
                for i, table in enumerate(document.get_tables()):
                    # Convert to DataFrame and then to dictionary
                    df = table.to_pandas()
                    tables.append(df.to_dict())
                    logger.debug(f"Extracted table {i+1} with {len(df)} rows")
            except Exception as table_err:
                logger.warning(f"Error converting tables to dictionaries: {table_err}")
            
            logger.debug(f"Successfully extracted {len(tables)} tables from {pdf_path}")
            return tables
            
        except Exception as e:
            logger.error(f"Error extracting tables from PDF {pdf_path} with Amazon Textract: {e}")
            raise PDFExtractionError(f"Error extracting tables from PDF {pdf_path} with Amazon Textract: {e}")
