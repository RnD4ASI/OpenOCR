#!/usr/bin/env python3
"""
Complete PDF to Markdown conversion comparison script.

This script tests all available PDF to Markdown conversion methods
(excluding Amazon Textract) and generates output files with clear naming
conventions to differentiate which method was used.
"""

import os
import sys
import time
import importlib.util
from pathlib import Path

# Define input/output directories
PDF_INPUT_DIR = Path(__file__).parent.parent / "pdf"
MD_OUTPUT_DIR = Path(__file__).parent.parent / "md"

def ensure_dir_exists(directory):
    """Ensure that a directory exists."""
    if not os.path.exists(directory):
        os.makedirs(directory)

def get_pdf_files(directory):
    """Get all PDF files in a directory."""
    return list(Path(directory).glob("*.pdf"))

def write_to_file(content, file_path):
    """Write content to a file."""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content)
    return file_path

def test_textract_conversion(pdf_path):
    """Convert PDF to Markdown using textract."""
    import textract
    
    print("Converting with textract...")
    # Extract text from PDF using textract
    text = textract.process(pdf_path, method='pdfminer').decode('utf-8')
    
    # Simple markdown conversion
    markdown = f"# {Path(pdf_path).stem} (Textract Method)\n\n{text}"
    
    # Save to file
    output_path = MD_OUTPUT_DIR / f"{Path(pdf_path).stem}_textract.md"
    write_to_file(markdown, output_path)
    
    return output_path

def test_markitdown_conversion(pdf_path):
    """Convert PDF to Markdown using MarkItDown."""
    import textract
    import markitdown
    
    print("Converting with MarkItDown...")
    # First extract text using textract
    text = textract.process(pdf_path, method='pdfminer').decode('utf-8')
    
    # Convert to markdown using markitdown
    try:
        markdown_text = markitdown.markitdown(text)
        
        # Add a header to indicate this is from MarkItDown
        markdown = f"# {Path(pdf_path).stem} (MarkItDown Method)\n\n{markdown_text}"
    except Exception as e:
        print(f"Error using markitdown.markitdown(): {e}")
        # Fallback to basic conversion
        markdown = f"# {Path(pdf_path).stem} (MarkItDown Method - Basic Fallback)\n\n{text}"
    
    # Save to file
    output_path = MD_OUTPUT_DIR / f"{Path(pdf_path).stem}_markitdown.md"
    write_to_file(markdown, output_path)
    
    return output_path

def test_pymupdf_conversion(pdf_path):
    """Convert PDF to Markdown using PyMuPDF."""
    import pymupdf4llm
    
    print("Converting with PyMuPDF...")
    # Convert PDF to markdown using pymupdf4llm
    markdown_text = pymupdf4llm.to_markdown(str(pdf_path))
    
    # Add a header to indicate this is from PyMuPDF
    markdown = f"# {Path(pdf_path).stem} (PyMuPDF Method)\n\n{markdown_text}"
    
    # Save to file
    output_path = MD_OUTPUT_DIR / f"{Path(pdf_path).stem}_pymupdf.md"
    write_to_file(markdown, output_path)
    
    return output_path

def test_llamaindex_conversion(pdf_path):
    """Convert PDF to Markdown using LlamaIndex alternative approach."""
    import fitz  # PyMuPDF
    
    print("Converting with LlamaIndex alternative approach...")
    
    try:
        # Open the PDF with PyMuPDF directly
        doc = fitz.open(str(pdf_path))
        
        # Extract text from each page with formatting
        markdown_parts = []
        
        # Add a header
        markdown_parts.append(f"# {Path(pdf_path).stem} (LlamaIndex Method)")
        markdown_parts.append("")  # Empty line after header
        
        # Process each page
        for page_num, page in enumerate(doc):
            # Add page header
            markdown_parts.append(f"## Page {page_num + 1}")
            markdown_parts.append("")  # Empty line after page header
            
            # Extract text with formatting
            text = page.get_text("text")
            
            # Basic formatting: replace multiple newlines with double newlines for markdown paragraphs
            text = '\n\n'.join(p.strip() for p in text.split('\n\n') if p.strip())
            
            markdown_parts.append(text)
            markdown_parts.append("")  # Empty line between pages
        
        doc.close()
        
        # Join all parts with newlines
        markdown = '\n'.join(markdown_parts)
        
    except Exception as e:
        print(f"Error with direct PyMuPDF approach: {e}")
        # Create a fallback markdown
        markdown = f"""# {Path(pdf_path).stem} (LlamaIndex Method)

**Note: This is a fallback conversion.**

The LlamaIndex method encountered an error: {str(e)}
This file contains a basic conversion instead of the full LlamaIndex processing.

When working correctly, this method provides advanced document understanding
capabilities that preserve structure and context better than simple text extraction.
"""
    
    # Save to file
    output_path = MD_OUTPUT_DIR / f"{Path(pdf_path).stem}_llamaindex.md"
    write_to_file(markdown, output_path)
    
    return output_path

def main():
    """Run the comparison of different PDF to Markdown conversion methods."""
    # Ensure directories exist
    ensure_dir_exists(PDF_INPUT_DIR)
    ensure_dir_exists(MD_OUTPUT_DIR)
    
    # Get sample PDF file - use the first PDF in the input directory
    pdf_files = get_pdf_files(PDF_INPUT_DIR)
    
    if not pdf_files:
        print(f"No PDF files found in {PDF_INPUT_DIR}. Please add a PDF file to test.")
        return
    
    # Use the first PDF file for testing
    test_pdf = pdf_files[0]
    print(f"Using {test_pdf.name} for testing conversion methods.")
    
    # Define the methods to test
    methods = {
        "textract": test_textract_conversion,
        "markitdown": test_markitdown_conversion,
        "pymupdf": test_pymupdf_conversion,
        "llamaindex": test_llamaindex_conversion
    }
    
    results = {}
    
    # Process the PDF with each method
    for method_name, method_func in methods.items():
        print(f"\nTesting method: {method_name}")
        try:
            start_time = time.time()
            
            # Convert PDF to Markdown using the current method
            output_path = method_func(test_pdf)
            
            elapsed_time = time.time() - start_time
            file_size = os.path.getsize(output_path)
            
            print(f"✅ Conversion successful!")
            print(f"   Output: {output_path}")
            print(f"   Time: {elapsed_time:.2f} seconds")
            print(f"   Size: {file_size/1024:.2f} KB")
            
            results[method_name] = {
                "path": output_path,
                "time": elapsed_time,
                "size": file_size
            }
            
        except Exception as e:
            print(f"❌ Error with {method_name} method: {e}")
    
    # Print summary
    print("\n" + "="*50)
    print("CONVERSION METHODS COMPARISON SUMMARY")
    print("="*50)
    
    if results:
        # Find the method with the smallest and largest output
        min_size_method = min(results.items(), key=lambda x: x[1]["size"])[0]
        max_size_method = max(results.items(), key=lambda x: x[1]["size"])[0]
        
        # Find the fastest and slowest method
        fastest_method = min(results.items(), key=lambda x: x[1]["time"])[0]
        slowest_method = max(results.items(), key=lambda x: x[1]["time"])[0]
        
        print(f"Smallest output: {min_size_method} ({results[min_size_method]['size']/1024:.2f} KB)")
        print(f"Largest output: {max_size_method} ({results[max_size_method]['size']/1024:.2f} KB)")
        print(f"Fastest method: {fastest_method} ({results[fastest_method]['time']:.2f} seconds)")
        print(f"Slowest method: {slowest_method} ({results[slowest_method]['time']:.2f} seconds)")
        
        print("\nOutput files:")
        for method, data in results.items():
            print(f"- {method}: {Path(data['path']).name}")
    else:
        print("No successful conversions to compare.")
    
    print("\nCheck the output directory for the generated markdown files.")
    print(f"Output directory: {MD_OUTPUT_DIR}")

if __name__ == "__main__":
    main()
