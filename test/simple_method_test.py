#!/usr/bin/env python3
"""
Simple test script to compare different PDF to Markdown conversion methods.

This script directly uses the processor classes to convert a sample PDF file
using all available methods and saves the output with naming conventions
that indicate which method was used.
"""

import os
import sys
import time
from pathlib import Path

# Add the parent directory to sys.path to import the modules directly
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import the processor classes directly to avoid circular dependencies
from src.textract_pdf_processor import TextractPDFProcessor
from src.markitdown_pdf_processor import MarkItDownConverter
from src.pymupdf_pdf_processor import PyMuPDFProcessor
from src.llamaindex_pdf_processor import LlamaIndexPDFProcessor
from src.utils import get_pdf_files, write_to_file, PDF_INPUT_DIR, MD_OUTPUT_DIR

def main():
    """Run the comparison of different PDF to Markdown conversion methods."""
    # Get sample PDF file - use the first PDF in the input directory
    pdf_dir = Path(PDF_INPUT_DIR)
    pdf_files = get_pdf_files(pdf_dir)
    
    if not pdf_files:
        print("No PDF files found in the input directory. Please add a PDF file to test.")
        return
    
    # Use the first PDF file for testing
    test_pdf = pdf_files[0]
    print(f"Using {test_pdf.name} for testing conversion methods.")
    
    # Initialize the processors
    textract_processor = TextractPDFProcessor()
    markdown_converter = MarkItDownConverter()
    pymupdf_processor = PyMuPDFProcessor()
    llamaindex_processor = LlamaIndexPDFProcessor()
    
    # Define the methods to test
    processors = {
        "textract": (lambda pdf: markdown_converter.convert_to_markdown(textract_processor.extract_text(pdf))),
        "markitdown": (lambda pdf: markdown_converter.convert_to_markdown(textract_processor.extract_text(pdf))),
        "pymupdf": (lambda pdf: pymupdf_processor.extract_text(pdf)),
        "llamaindex": (lambda pdf: llamaindex_processor.extract_text(pdf))
    }
    
    results = {}
    
    # Process the PDF with each method
    for method, processor_func in processors.items():
        print(f"\nTesting method: {method}")
        try:
            start_time = time.time()
            
            # Create output filename with method name
            output_filename = f"{test_pdf.stem}_{method}.md"
            output_path = Path(MD_OUTPUT_DIR) / output_filename
            
            # Convert PDF to Markdown using the current method
            markdown_text = processor_func(test_pdf)
            
            # Write result to file
            write_to_file(markdown_text, output_path)
            
            elapsed_time = time.time() - start_time
            file_size = os.path.getsize(output_path)
            
            print(f"✅ Conversion successful!")
            print(f"   Output: {output_path}")
            print(f"   Time: {elapsed_time:.2f} seconds")
            print(f"   Size: {file_size/1024:.2f} KB")
            
            results[method] = {
                "path": output_path,
                "time": elapsed_time,
                "size": file_size
            }
            
        except Exception as e:
            print(f"❌ Error with {method} method: {e}")
    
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
