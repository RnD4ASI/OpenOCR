# Step 1: Install required packages
# pip install llama-index pymupdf pymupdf4llm

# Step 2: Import necessary libraries
import pymupdf4llm
from pathlib import Path
import os

def pdf_to_markdown(pdf_path, output_path=None):
    """
    Convert a PDF file to markdown using pymupdf4llm and LlamaIndex
    
    Args:
        pdf_path (str): Path to the PDF file
        output_path (str, optional): Path where to save the markdown file.
                                     If None, will use the same name as PDF but with .md extension
    
    Returns:
        str: Path to the saved markdown file
    """
    # Check if PDF exists
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found at {pdf_path}")
    
    # If output_path is not specified, use the same name as PDF but with .md extension
    if output_path is None:
        output_path = os.path.splitext(pdf_path)[0] + ".md"
    
    try:
        # Method 1: Convert PDF to markdown using pymupdf4llm
        print(f"Converting {pdf_path} to markdown...")
        
        # Get markdown content
        md_text = pymupdf4llm.to_markdown(pdf_path)
        
        # Save markdown to file
        Path(output_path).write_bytes(md_text.encode())
        
        print(f"Markdown file saved to {output_path}")
        return output_path
        
    except Exception as e:
        print(f"Error converting PDF to markdown: {str(e)}")
        raise

def pdf_to_llamaindex_docs(pdf_path):
    """
    Convert a PDF to LlamaIndex documents
    
    Args:
        pdf_path (str): Path to the PDF file
    
    Returns:
        list: List of LlamaIndex documents
    """
    try:
        # Create a LlamaMarkdownReader
        llama_reader = pymupdf4llm.LlamaMarkdownReader()
        
        # Load and convert the PDF
        documents = llama_reader.load_data(pdf_path)
        
        print(f"Successfully converted PDF to {len(documents)} LlamaIndex documents")
        return documents
        
    except Exception as e:
        print(f"Error converting PDF to LlamaIndex documents: {str(e)}")
        raise

# Example usage
if __name__ == "__main__":
    # Path to your PDF file
    pdf_file = "your_document.pdf"
    
    # Method 1: Convert PDF to markdown file
    markdown_path = pdf_to_markdown(pdf_file)
    print(f"Markdown file created at: {markdown_path}")
    
    # Method 2: Convert PDF to LlamaIndex documents
    # This returns LlamaIndex document objects that can be used for further processing
    llama_docs = pdf_to_llamaindex_docs(pdf_file)
    
    # If you want to save the content of each document to separate markdown files
    for i, doc in enumerate(llama_docs):
        # Extract content from LlamaIndex document
        doc_content = doc.to_dict()["text"]
        
        # Save to a file
        output_file = f"page_{i+1}.md"
        Path(output_file).write_text(doc_content)
        print(f"Saved page {i+1} to {output_file}")