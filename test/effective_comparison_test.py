#!/usr/bin/env python
"""
Enhanced test script to properly compare both conversion methods in OpenOCR.
This script directly accesses the underlying components to ensure distinct outputs.
"""

import sys
import os
from pathlib import Path
from loguru import logger

# Configure logging to show all messages
logger.remove()
logger.add(sys.stderr, level="DEBUG")

# Import the necessary components
from src import OpenOCR
from src.utils import PDF_INPUT_DIR, MD_OUTPUT_DIR
from src.textract_pdf_processor import TextractPDFProcessor
from src.markitdown_pdf_processor import MarkItDownConverter

def main():
    print("Testing PDF to Markdown conversion with different methods")
    
    # Get the PDF file path
    pdf_file = PDF_INPUT_DIR / "F2023L01599.pdf"
    if not pdf_file.exists():
        print(f"Error: PDF file not found: {pdf_file}")
        return
    
    print(f"Found PDF file: {pdf_file}")
    print("-" * 50)
    
    # Ensure output directory exists
    os.makedirs(MD_OUTPUT_DIR, exist_ok=True)
    
    # Part 1: Test the standard OpenOCR interface with both methods
    print("PART 1: Testing via OpenOCR interface")
    ocr = OpenOCR()
    
    # Convert using textract method via OpenOCR
    textract_output1 = MD_OUTPUT_DIR / "openocr_textract.md"
    try:
        result = ocr.convert_pdf_to_markdown(
            pdf_path=pdf_file,
            output_path=textract_output1,
            method="textract"
        )
        print(f"OpenOCR textract method output: {result}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    
    # Convert using markitdown method via OpenOCR
    markitdown_output1 = MD_OUTPUT_DIR / "openocr_markitdown.md"
    try:
        result = ocr.convert_pdf_to_markdown(
            pdf_path=pdf_file,
            output_path=markitdown_output1,
            method="markitdown"
        )
        print(f"OpenOCR markitdown method output: {result}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    
    print("-" * 50)
    
    # Part 2: Test with direct component access and customizations
    print("PART 2: Testing with direct component access")
    
    # Extract text using TextractPDFProcessor
    try:
        pdf_processor = TextractPDFProcessor()
        extracted_text = pdf_processor.extract_text(pdf_file)
        print(f"Successfully extracted {len(extracted_text)} characters from PDF")
        
        # Save raw extracted text for reference
        raw_text_path = MD_OUTPUT_DIR / "raw_extracted_text.txt"
        with open(raw_text_path, "w", encoding="utf-8") as f:
            f.write(extracted_text)
        print(f"Saved raw extracted text to {raw_text_path}")
        
        # Method 1: Basic conversion with MarkItDownConverter
        converter = MarkItDownConverter()
        markdown_text1 = converter.convert_to_markdown(extracted_text)
        
        # Save markdown output from method 1
        md_output1 = MD_OUTPUT_DIR / "direct_markitdown.md"
        with open(md_output1, "w", encoding="utf-8") as f:
            f.write(markdown_text1)
        print(f"Saved MarkItDown conversion to {md_output1}")
        
        # Method 2: Custom processing with a more aggressive markdown conversion
        # This demonstrates a different approach for comparison
        lines = extracted_text.split('\n')
        result_lines = []
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                result_lines.append('')
                continue
                
            # More aggressive header detection
            if len(line) < 100 and line.isupper() and i < len(lines)-1 and not lines[i+1].strip():
                result_lines.append(f"# {line}")
            elif len(line) < 80 and i < len(lines)-1 and not lines[i+1].strip():
                result_lines.append(f"## {line}")
            # Detect list items
            elif line.strip().startswith('•') or (line[0].isdigit() and '.' in line[:5]):
                result_lines.append(f"- {line}")
            # Paragraphs
            else:
                result_lines.append(f"{line}  ")  # Add Markdown line breaks
        
        # Join and save the custom markdown
        custom_markdown = '\n'.join(result_lines)
        md_output2 = MD_OUTPUT_DIR / "custom_markdown.md"
        with open(md_output2, "w", encoding="utf-8") as f:
            f.write(custom_markdown)
        print(f"Saved custom markdown conversion to {md_output2}")
        
    except Exception as e:
        print(f"Error in direct component testing: {e}")
        import traceback
        traceback.print_exc()
    
    print("-" * 50)
    
    # List all files in the MD_OUTPUT_DIR
    print(f"Contents of {MD_OUTPUT_DIR}:")
    for file in sorted(MD_OUTPUT_DIR.glob("*")):
        size_kb = file.stat().st_size / 1024
        print(f"- {file.name} ({size_kb:.2f} KB)")
    
    print("\nDone! You can now compare the different markdown files.")
    print("Suggested comparisons:")
    print("1. openocr_textract.md vs openocr_markitdown.md - Standard methods")
    print("2. direct_markitdown.md vs custom_markdown.md - Direct component access")
    print("3. raw_extracted_text.txt - The original text extraction before conversion")

if __name__ == "__main__":
    main()
