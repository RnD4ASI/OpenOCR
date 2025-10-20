#!/usr/bin/env python3
"""
Standalone script to compare different PDF to Markdown conversion methods.

This script directly uses each conversion method without relying on the full OpenOCR module.
"""

import os
import sys
import time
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
    markdown = f"# {Path(pdf_path).stem}\n\n{text}"
    
    # Save to file
    output_path = MD_OUTPUT_DIR / f"{Path(pdf_path).stem}_textract.md"
    write_to_file(markdown, output_path)
    
    return output_path

def test_pymupdf_conversion(pdf_path):
    """Convert PDF to Markdown using PyMuPDF."""
    import pymupdf4llm
    
    print("Converting with PyMuPDF...")
    # Convert PDF to markdown using pymupdf4llm
    markdown = pymupdf4llm.to_markdown(str(pdf_path))
    
    # Save to file
    output_path = MD_OUTPUT_DIR / f"{Path(pdf_path).stem}_pymupdf.md"
    write_to_file(markdown, output_path)
    
    return output_path

def test_llamaindex_conversion(pdf_path):
    """Convert PDF to Markdown using LlamaIndex."""
    import pymupdf4llm
    
    try:
        # Try to import llama_index directly
        from llama_index.core import Document
    except ImportError:
        # If that fails, try the older import style
        try:
            from llama_index import Document
        except ImportError:
            raise ImportError("Please install 'llama_index' using 'pip install llama-index'")
    
    print("Converting with LlamaIndex...")
    
    # First try the direct approach using pymupdf4llm
    try:
        # Use the direct markdown conversion from pymupdf4llm
        markdown_text = pymupdf4llm.to_markdown(str(pdf_path))
        
        # Add a header to indicate this is from LlamaIndex
        markdown = f"# {Path(pdf_path).stem} (LlamaIndex + PyMuPDF)\n\n{markdown_text}"
    except Exception as e:
        print(f"Direct conversion failed, trying alternative method: {e}")
        
        # Fallback to using LlamaMarkdownReader
        try:
            # Create a LlamaMarkdownReader
            llama_reader = pymupdf4llm.LlamaMarkdownReader()
            
            # Load and convert the PDF to LlamaIndex documents
            documents = llama_reader.load_data(str(pdf_path))
            
            # Combine all documents into a single markdown text
            markdown = "\n\n".join([doc.text for doc in documents])
        except Exception as e2:
            raise Exception(f"Both conversion methods failed: {e} | {e2}")
    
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

if __name__ == "__main__":
    main()
