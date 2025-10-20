#!/usr/bin/env python
"""
Direct comparison script that forcibly creates two different output files.
This script bypasses any issues with the OpenOCR interface by directly writing to files.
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
    print("Direct Comparison Test")
    print("=====================")
    
    # Ensure directories exist
    os.makedirs(MD_OUTPUT_DIR, exist_ok=True)
    
    # PDF file to process
    pdf_file = PDF_INPUT_DIR / "F2023L01599.pdf"
    if not pdf_file.exists():
        print(f"ERROR: PDF file not found: {pdf_file}")
        return
    
    print(f"Processing PDF file: {pdf_file}")
    
    # Step 1: Extract text from PDF using TextractPDFProcessor
    try:
        print("\nStep 1: Extracting text using TextractPDFProcessor")
        processor = TextractPDFProcessor()
        extracted_text = processor.extract_text(pdf_file)
        print(f"Successfully extracted {len(extracted_text)} characters")
        
        # Save raw extracted text
        raw_text_file = MD_OUTPUT_DIR / "raw_extracted.txt"
        with open(raw_text_file, "w", encoding="utf-8") as f:
            f.write(extracted_text)
        print(f"Saved raw extracted text to: {raw_text_file}")
    except Exception as e:
        print(f"ERROR: Failed to extract text: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 2: Convert to Markdown using MarkItDownConverter
    try:
        print("\nStep 2: Converting with MarkItDownConverter")
        converter = MarkItDownConverter()
        markitdown_text = converter.convert_to_markdown(extracted_text)
        
        # Save MarkItDown output
        markitdown_file = MD_OUTPUT_DIR / "markitdown_output.md"
        with open(markitdown_file, "w", encoding="utf-8") as f:
            f.write(markitdown_text)
        print(f"Saved MarkItDown output to: {markitdown_file}")
    except Exception as e:
        print(f"ERROR: Failed to convert with MarkItDown: {e}")
        import traceback
        traceback.print_exc()
    
    # Step 3: Create a custom Markdown version (simulating a different approach)
    try:
        print("\nStep 3: Creating custom Markdown version")
        
        # Simple custom formatting
        lines = extracted_text.split('\n')
        custom_lines = []
        
        for i, line in enumerate(lines):
            line_stripped = line.strip()
            
            # Skip empty lines
            if not line_stripped:
                custom_lines.append('')
                continue
                
            # Aggressive header detection
            if line_stripped.isupper() and len(line_stripped) < 50:
                custom_lines.append(f"# {line_stripped}")
            elif len(line_stripped) < 80 and i < len(lines)-1 and not lines[i+1].strip():
                custom_lines.append(f"## {line_stripped}")
            # Enhance lists
            elif line_stripped.startswith('•') or (line_stripped[0:1].isdigit() and '.' in line_stripped[:5]):
                custom_lines.append(f"- {line_stripped}")
            # Add better paragraph breaks
            elif len(line_stripped) > 20:
                custom_lines.append(f"{line_stripped}  ")  # Add MD line break
            else:
                custom_lines.append(line_stripped)
        
        custom_markdown = '\n'.join(custom_lines)
        
        # Save custom markdown
        custom_file = MD_OUTPUT_DIR / "custom_markdown.md"
        with open(custom_file, "w", encoding="utf-8") as f:
            f.write(custom_markdown)
        print(f"Saved custom Markdown to: {custom_file}")
    except Exception as e:
        print(f"ERROR: Failed to create custom Markdown: {e}")
        import traceback
        traceback.print_exc()
    
    # List all output files
    print("\nOutput files available:")
    for file in sorted(MD_OUTPUT_DIR.glob("*.*")):
        size_kb = file.stat().st_size / 1024
        print(f"- {file.name} ({size_kb:.2f} KB)")
    
    print("\nYou can now compare these files to see the differences between approaches.")

if __name__ == "__main__":
    main()
