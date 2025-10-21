#!/usr/bin/env python
"""
Simple test script for OpenOCR that shows detailed execution.
"""

import sys
import traceback
from pathlib import Path
from loguru import logger

# Configure logging to show all messages
logger.remove()
logger.add(sys.stderr, level="DEBUG")

# Import the OpenOCR module and utils for directory paths
from src import OpenOCR
from src.utils import PDF_INPUT_DIR, MD_OUTPUT_DIR

def main():
    try:
        # Initialize OpenOCR
        print("Initializing OpenOCR...")
        ocr = OpenOCR()
        
        # Get the PDF file path
        pdf_file = PDF_INPUT_DIR / "F2023L01599.pdf"
        if not pdf_file.exists():
            print(f"Error: PDF file not found: {pdf_file}")
            return
            
        print(f"Found PDF file: {pdf_file}")
        
        # Set output path explicitly in the md directory
        output_path = MD_OUTPUT_DIR / "F2023L01599.md"
        
        # Process with the new OCR methods
        for method in ["paddleocr", "nanonet", "deepseek"]:
            print(f"Converting PDF to Markdown with {method} method...")
            output_path = MD_OUTPUT_DIR / f"F2023L01599_{method}.md"
            print(f"Output will be saved to: {output_path}")

            # Use try-except to catch and display any errors
            try:
                result = ocr.convert_pdf_to_markdown(
                    pdf_path=pdf_file,
                    output_path=output_path,
                    method=method
                )
                print(f"Success! Output saved to: {result}")
            except Exception as e:
                print(f"Error during conversion with {method}: {e}")
                traceback.print_exc()
        
        # List contents of the md directory
        print("\nContents of md directory:")
        for file in MD_OUTPUT_DIR.glob("*"):
            print(f"- {file.name} ({file.stat().st_size} bytes)")
            
    except Exception as e:
        print(f"Unexpected error: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    main()
