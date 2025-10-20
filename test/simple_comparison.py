#!/usr/bin/env python
"""
Simple comparison script that creates separate output files for each conversion method.
"""

import sys
import os
from pathlib import Path
from loguru import logger

# Configure logging
logger.remove()
logger.add(sys.stderr, level="DEBUG")

# Import OpenOCR and utilities
from src import OpenOCR
from src.utils import PDF_INPUT_DIR, MD_OUTPUT_DIR

def main():
    print("Simple Comparison of PDF to Markdown Methods")
    print("===========================================")
    
    # Ensure output directory exists
    os.makedirs(MD_OUTPUT_DIR, exist_ok=True)
    
    # Initialize OpenOCR
    ocr = OpenOCR()
    
    # PDF file to convert
    pdf_file = PDF_INPUT_DIR / "F2023L01599.pdf"
    if not pdf_file.exists():
        print(f"ERROR: PDF file not found: {pdf_file}")
        return
        
    print(f"Processing PDF file: {pdf_file}")
    
    # Method 1: Convert using the textract method
    print("\nTesting textract method...")
    try:
        textract_output = MD_OUTPUT_DIR / "textract_method.md"
        ocr.convert_pdf_to_markdown(
            pdf_path=pdf_file,
            output_path=textract_output,
            method="textract"
        )
        print(f"SUCCESS: Saved textract output to {textract_output}")
    except Exception as e:
        print(f"ERROR in textract method: {e}")
    
    # Method 2: Convert using the markitdown method
    print("\nTesting markitdown method...")
    try:
        markitdown_output = MD_OUTPUT_DIR / "markitdown_method.md"
        ocr.convert_pdf_to_markdown(
            pdf_path=pdf_file,
            output_path=markitdown_output,
            method="markitdown"
        )
        print(f"SUCCESS: Saved markitdown output to {markitdown_output}")
    except Exception as e:
        print(f"ERROR in markitdown method: {e}")
    
    # List outputs
    print("\nOutput files available:")
    for file in sorted(MD_OUTPUT_DIR.glob("*.md")):
        size_kb = file.stat().st_size / 1024
        print(f"- {file.name} ({size_kb:.2f} KB)")
    
    print("\nYou can now compare these files to see differences between the methods.")

if __name__ == "__main__":
    main()
