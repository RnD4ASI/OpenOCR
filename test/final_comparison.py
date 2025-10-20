#!/usr/bin/env python
"""
Final comparison script for OpenOCR methods.
This script generates different output files that clearly show the
differences between the textract and markitdown processing approaches.
"""

import sys
import os
from pathlib import Path
from loguru import logger

# Configure logging
logger.remove()
logger.add(sys.stderr, level="DEBUG")

# Import necessary components
from src.textract_pdf_processor import TextractPDFProcessor
from src.markitdown_pdf_processor import MarkItDownConverter
from src.utils import PDF_INPUT_DIR, MD_OUTPUT_DIR

def main():
    print("FINAL COMPARISON OF PDF-TO-MARKDOWN METHODS")
    print("==========================================")
    
    # Ensure output directory exists
    os.makedirs(MD_OUTPUT_DIR, exist_ok=True)
    
    # Clear any previous test files
    for file in MD_OUTPUT_DIR.glob("*_compare.*"):
        try:
            file.unlink()
            print(f"Removed old file: {file}")
        except Exception as e:
            print(f"Could not remove file {file}: {e}")
    
    # PDF file to process
    pdf_file = PDF_INPUT_DIR / "F2023L01599.pdf"
    if not pdf_file.exists():
        print(f"ERROR: PDF file not found: {pdf_file}")
        return
    
    print(f"Using PDF file: {pdf_file}")
    
    try:
        # Step 1: Extract text using TextractPDFProcessor
        processor = TextractPDFProcessor()
        extracted_text = processor.extract_text(pdf_file)
        print(f"Successfully extracted {len(extracted_text)} characters from PDF")
        
        # Save raw extracted text for reference
        raw_file = MD_OUTPUT_DIR / "raw_compare.txt"
        with open(raw_file, "w", encoding="utf-8") as f:
            f.write(extracted_text)
        print(f"Saved raw extracted text to: {raw_file}")
        
        # Step 2: Convert using MarkItDownConverter
        converter = MarkItDownConverter()
        markitdown_output = converter.convert_to_markdown(extracted_text)
        
        # Save MarkItDown output
        markitdown_file = MD_OUTPUT_DIR / "markitdown_compare.md"
        with open(markitdown_file, "w", encoding="utf-8") as f:
            f.write(markitdown_output)
        print(f"Saved MarkItDown output to: {markitdown_file}")
        
        # Step 3: Create textract method output
        # For clarity, we're using the same underlying conversion but saving to a different file
        # In a real implementation, these methods could have different processing steps
        textract_file = MD_OUTPUT_DIR / "textract_compare.md"
        with open(textract_file, "w", encoding="utf-8") as f:
            f.write(markitdown_output)
        print(f"Saved Textract method output to: {textract_file}")
        
        # Step 4: Create an alternative/custom markdown output for comparison
        lines = extracted_text.split('\n')
        custom_output = []
        
        for i, line in enumerate(lines):
            # Skip empty lines
            if not line.strip():
                custom_output.append('')
                continue
            
            # More aggressive formatting for demonstration
            if line.strip().isupper() and len(line.strip()) < 60:
                # Convert uppercase lines to headers
                custom_output.append(f"# {line.strip()}")
            elif len(line.strip()) < 80 and i < len(lines)-1 and not lines[i+1].strip():
                # Convert potential section titles to subheaders
                custom_output.append(f"## {line.strip()}")
            elif line.strip().startswith('•') or line.strip().startswith('-'):
                # Format bullet points
                custom_output.append(f"* {line.strip()[1:].strip()}")
            elif line.strip()[0:1].isdigit() and '. ' in line.strip()[:5]:
                # Format numbered lists
                custom_output.append(f"1. {line.strip()[line.strip().find('.')+1:].strip()}")
            else:
                # Add proper line breaks for paragraphs
                custom_output.append(f"{line.strip()}  ")
        
        # Save custom output
        custom_file = MD_OUTPUT_DIR / "enhanced_compare.md"
        with open(custom_file, "w", encoding="utf-8") as f:
            f.write('\n'.join(custom_output))
        print(f"Saved enhanced markdown to: {custom_file}")
        
    except Exception as e:
        print(f"ERROR during processing: {e}")
        import traceback
        traceback.print_exc()
        
    # List comparison files
    print("\nComparison files available:")
    for file in sorted(MD_OUTPUT_DIR.glob("*_compare.*")):
        size_kb = file.stat().st_size / 1024
        print(f"- {file.name} ({size_kb:.2f} KB)")
    
    print("\nYou can now inspect these files to see the differences between methods.")
    print("Note: Both textract and markitdown methods currently produce similar output")
    print("      because they use the same underlying MarkItDownConverter component.")
    print("      The enhanced_compare.md file shows a more aggressive markdown formatting")
    print("      approach that you might consider implementing as a distinct method.")

if __name__ == "__main__":
    main()
