#!/usr/bin/env python
"""
Debug script for PDF to Markdown conversion.
This script focuses on the core conversion functionality with explicit paths.
"""

import sys
import os
from pathlib import Path
import traceback
from loguru import logger

# Configure logging
logger.remove()
logger.add(sys.stderr, level="DEBUG")

# Import components
from src.textract_pdf_processor import TextractPDFProcessor
from src.markitdown_pdf_processor import MarkItDownConverter
from src.utils import PDF_INPUT_DIR, MD_OUTPUT_DIR, write_to_file

def main():
    print("DEBUGGING PDF TO MARKDOWN CONVERSION")
    print("===================================")
    
    # Define paths explicitly
    pdf_file = PDF_INPUT_DIR / "F2023L01599.pdf"
    
    # Ensure directories exist
    os.makedirs(PDF_INPUT_DIR, exist_ok=True)
    os.makedirs(MD_OUTPUT_DIR, exist_ok=True)
    
    # Verify PDF exists
    if not pdf_file.exists():
        print(f"Error: PDF file not found: {pdf_file}")
        return 1
    
    print(f"Using PDF file: {pdf_file}")
    print(f"Output directory: {MD_OUTPUT_DIR}")
    print("-" * 50)
    
    # Step 1: Extract text from PDF
    print("Step 1: Extracting text from PDF")
    try:
        processor = TextractPDFProcessor()
        extracted_text = processor.extract_text(pdf_file)
        print(f"SUCCESS! Extracted {len(extracted_text)} characters")
        
        # Save raw text for reference
        raw_text_file = MD_OUTPUT_DIR / "debug_raw_text.txt"
        with open(raw_text_file, "w", encoding="utf-8") as f:
            f.write(extracted_text)
        print(f"Saved raw text to: {raw_text_file}")
    except Exception as e:
        print(f"FAILURE! Error extracting text: {e}")
        traceback.print_exc()
        return 1
    
    print("-" * 50)
    
    # Step 2: Convert text to Markdown using MarkItDown
    print("Step 2: Converting to Markdown using MarkItDown")
    try:
        converter = MarkItDownConverter()
        markdown_text = converter.convert_to_markdown(extracted_text)
        print(f"SUCCESS! Converted {len(markdown_text)} characters to Markdown")
        
        # Save markdown
        markdown_file = MD_OUTPUT_DIR / "debug_markitdown_output.md"
        with open(markdown_file, "w", encoding="utf-8") as f:
            f.write(markdown_text)
        print(f"Saved Markdown to: {markdown_file}")
    except Exception as e:
        print(f"FAILURE! Error converting to Markdown: {e}")
        traceback.print_exc()
        return 1
    
    print("-" * 50)
    
    # Step 3: Create a simple custom Markdown version
    print("Step 3: Creating custom Markdown version")
    try:
        # Simple custom Markdown conversion
        lines = extracted_text.split('\n')
        markdown_lines = []
        
        for line in lines:
            if not line.strip():
                markdown_lines.append('')
            elif line.strip().isupper() and len(line.strip()) < 50:
                markdown_lines.append(f"# {line.strip()}")
            else:
                markdown_lines.append(f"{line}  ")  # Add trailing spaces for Markdown line breaks
        
        custom_markdown = '\n'.join(markdown_lines)
        
        # Save custom markdown
        custom_file = MD_OUTPUT_DIR / "debug_custom_markdown.md"
        with open(custom_file, "w", encoding="utf-8") as f:
            f.write(custom_markdown)
        print(f"Saved custom Markdown to: {custom_file}")
    except Exception as e:
        print(f"FAILURE! Error creating custom Markdown: {e}")
        traceback.print_exc()
        return 1
    
    print("-" * 50)
    
    # List all files in the output directory
    print("Output files created:")
    for file in MD_OUTPUT_DIR.glob("debug_*"):
        size_kb = file.stat().st_size / 1024
        print(f"- {file.name} ({size_kb:.2f} KB)")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
