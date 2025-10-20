#!/usr/bin/env python
"""
Test script to compare both conversion methods in OpenOCR.
This script runs both methods (textract and markitdown) and saves the results
to different markdown files for comparison.
"""

import sys
import os
from pathlib import Path
from loguru import logger

# Configure logging to show all messages
logger.remove()
logger.add(sys.stderr, level="DEBUG")

# Import the OpenOCR module and utils for directory paths
from src import OpenOCR
from src.utils import PDF_INPUT_DIR, MD_OUTPUT_DIR

def main():
    # Initialize OpenOCR
    print("Initializing OpenOCR module...")
    ocr = OpenOCR()
    
    # Get the PDF file path
    pdf_file = PDF_INPUT_DIR / "F2023L01599.pdf"
    if not pdf_file.exists():
        print(f"Error: PDF file not found: {pdf_file}")
        return
    
    print(f"Found PDF file: {pdf_file}")
    print("-" * 50)
    
    # Ensure output directory exists
    os.makedirs(MD_OUTPUT_DIR, exist_ok=True)
    
    # Convert using textract method
    print("Converting PDF to Markdown using textract method...")
    textract_output = MD_OUTPUT_DIR / "textract_method_output.md"
    try:
        result = ocr.convert_pdf_to_markdown(
            pdf_path=pdf_file,
            output_path=textract_output,
            method="textract"
        )
        print(f"Textract conversion successful! Output saved to: {result}")
    except Exception as e:
        print(f"Error with textract conversion: {e}")
        import traceback
        traceback.print_exc()
    
    print("-" * 50)
    
    # Convert using markitdown method
    print("Converting PDF to Markdown using markitdown method...")
    markitdown_output = MD_OUTPUT_DIR / "markitdown_method_output.md"
    try:
        result = ocr.convert_pdf_to_markdown(
            pdf_path=pdf_file,
            output_path=markitdown_output,
            method="markitdown"
        )
        print(f"MarkItDown conversion successful! Output saved to: {result}")
    except Exception as e:
        print(f"Error with markitdown conversion: {e}")
        import traceback
        traceback.print_exc()
    
    print("-" * 50)
    
    # List all files in the MD_OUTPUT_DIR
    print(f"Contents of {MD_OUTPUT_DIR}:")
    for file in MD_OUTPUT_DIR.glob("*"):
        size_kb = file.stat().st_size / 1024
        print(f"- {file.name} ({size_kb:.2f} KB)")
    
    print("\nDone! You can now compare the markdown files to see differences between the conversion methods.")

if __name__ == "__main__":
    main()
