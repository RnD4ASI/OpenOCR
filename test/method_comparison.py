#!/usr/bin/env python3
"""
Test script to compare different PDF to Markdown conversion methods.

This script processes a sample PDF file using all available methods in OpenOCR
and saves the output with naming conventions that indicate which method was used.
"""

import os
import sys
import time
from pathlib import Path

# Add the parent directory to sys.path to import the OpenOCR module
sys.path.insert(0, str(Path(__file__).parent.parent))

from src import OpenOCR

def main():
    """Run the comparison of different PDF to Markdown conversion methods."""
    # Initialize OpenOCR
    ocr = OpenOCR()
    
    # Get sample PDF file - use the first PDF in the input directory
    pdf_dir = Path(ocr.config.get_input_dir())
    pdf_files = list(pdf_dir.glob("*.pdf"))
    
    if not pdf_files:
        print("No PDF files found in the input directory. Please add a PDF file to test.")
        return
    
    # Use the first PDF file for testing
    test_pdf = pdf_files[0]
    print(f"Using {test_pdf.name} for testing conversion methods.")
    
    # Define the methods to test (excluding amazon-textract)
    methods = ["textract", "markitdown", "pymupdf", "llamaindex"]
    
    results = {}
    
    # Process the PDF with each method
    for method in methods:
        print(f"\nTesting method: {method}")
        try:
            start_time = time.time()
            
            # Create output filename with method name
            output_filename = f"{test_pdf.stem}_{method}.md"
            output_path = Path(ocr.config.get_output_dir()) / output_filename
            
            # Convert PDF to Markdown using the current method
            result_path = ocr.convert_pdf_to_markdown(
                pdf_path=test_pdf,
                output_path=output_path,
                method=method
            )
            
            elapsed_time = time.time() - start_time
            file_size = os.path.getsize(result_path)
            
            print(f"✅ Conversion successful!")
            print(f"   Output: {result_path}")
            print(f"   Time: {elapsed_time:.2f} seconds")
            print(f"   Size: {file_size/1024:.2f} KB")
            
            results[method] = {
                "path": result_path,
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
