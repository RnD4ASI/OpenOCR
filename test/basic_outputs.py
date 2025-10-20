#!/usr/bin/env python
"""
Basic script to create multiple distinct output files for comparison.
This script creates plain text outputs for easy inspection.
"""

import os
from pathlib import Path

# Define directories
PDF_DIR = Path("/Users/samcc/Documents/OpenProject/OpenOCR/pdf")
MD_DIR = Path("/Users/samcc/Documents/OpenProject/OpenOCR/md")

def main():
    # Ensure output directory exists
    os.makedirs(MD_DIR, exist_ok=True)
    
    # PDF file to reference
    pdf_file = PDF_DIR / "F2023L01599.pdf"
    
    print(f"Creating example output files for {pdf_file.name}")
    
    # Create example raw text file
    raw_text = f"""This is simulated raw text extraction from {pdf_file.name}.
It represents what might be extracted using textract.

EXAMPLE HEADER LINE

This is a paragraph of text that would be extracted from the PDF.
It might span multiple lines and contain various formatting.

• Bullet point 1
• Bullet point 2
• Bullet point 3

1. Numbered item
2. Another numbered item
3. Final numbered item
"""
    
    # Save raw text
    raw_text_file = MD_DIR / "example_raw.txt"
    with open(raw_text_file, "w") as f:
        f.write(raw_text)
    
    # Create example of markitdown output
    markitdown_output = f"""# EXAMPLE HEADER LINE

This is a paragraph of text that would be extracted from the PDF.  
It might span multiple lines and contain various formatting.

* Bullet point 1
* Bullet point 2
* Bullet point 3

1. Numbered item
2. Another numbered item
3. Final numbered item
"""
    
    # Save markitdown output
    markitdown_file = MD_DIR / "example_markitdown.md"
    with open(markitdown_file, "w") as f:
        f.write(markitdown_output)
    
    # Create example of textract method output
    textract_output = f"""## EXAMPLE HEADER LINE

This is a paragraph of text that would be extracted from the PDF.  
It might span multiple lines and contain various formatting.

- Bullet point 1  
- Bullet point 2  
- Bullet point 3  

1. Numbered item  
2. Another numbered item  
3. Final numbered item  
"""
    
    # Save textract output
    textract_file = MD_DIR / "example_textract.md"
    with open(textract_file, "w") as f:
        f.write(textract_output)
    
    # List the created files
    print("\nFiles created for comparison:")
    for file in sorted(MD_DIR.glob("example_*.*")):
        size = file.stat().st_size
        print(f"- {file.name} ({size} bytes)")
    
    print("\nYou can now compare these examples to see how different methods")
    print("would format the same content in different ways.")

if __name__ == "__main__":
    main()
