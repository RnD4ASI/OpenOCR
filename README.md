# OpenOCR: PDF to Markdown Converter

OpenOCR is a powerful Python module for converting PDF files to Markdown format. It leverages the `textract` package for PDF text extraction and `markitdown` for Markdown conversion, providing two different conversion methods.

## Features

- Extract text from PDF files using textract
- Convert text to Markdown format using markitdown
- Support for batch conversion of multiple PDF files
- Configurable options for both textract and markitdown
- Comprehensive error handling and logging
- Context manager support

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

```python
from openocr import OpenOCR

# Initialize with default settings
ocr = OpenOCR()

# Convert a PDF file to Markdown using the textract method (default)
output_path = ocr.convert_pdf_to_markdown('input.pdf')
print(f"Markdown file saved to: {output_path}")

# Convert a PDF file to Markdown using the markitdown method
output_path = ocr.convert_pdf_to_markdown('input.pdf', method="markitdown")
print(f"Markdown file saved to: {output_path}")
```

### Using Context Manager

```python
from openocr import OpenOCR

# Use context manager with configuration file
with OpenOCR(config_path='config.yaml') as ocr:
    # Convert a PDF file to Markdown
    ocr.convert_pdf_to_markdown('input.pdf', 'output.md')
```

### Batch Conversion

```python
from openocr import OpenOCR

# Initialize OpenOCR
ocr = OpenOCR()

# Convert all PDF files in a directory
output_paths = ocr.batch_convert('pdf_directory', 'output_directory')
print(f"Converted {len(output_paths)} PDF files")
```

### Error Handling

```python
from openocr import OpenOCR, PDFExtractionError, MarkdownConversionError, FileIOError

try:
    ocr = OpenOCR()
    ocr.convert_pdf_to_markdown('input.pdf')
except PDFExtractionError as e:
    print(f"Error extracting text from PDF: {e}")
except MarkdownConversionError as e:
    print(f"Error converting text to Markdown: {e}")
except FileIOError as e:
    print(f"Error with file IO: {e}")
```

## Configuration

You can configure OpenOCR using a YAML configuration file. Here's an example:

```yaml
# config.yaml
output_dir: "./markdown_output"
log_level: "INFO"

textract:
  method: "pdftotext"
  layout: true
  encoding: "utf-8"

markdown:
  strip_html: true
  heading_style: "atx"
  bullets: "-"
  code_block_style: "fenced"
  preserve_tables: true
```

### Configuration Options

#### General Options

- `output_dir`: Directory to save output Markdown files
- `log_level`: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)

#### Textract Options

- `method`: PDF extraction method (pdftotext, pdfminer, etc.)
- `layout`: Whether to preserve layout
- `encoding`: Text encoding

#### Markdown Options

- `strip_html`: Whether to remove HTML tags
- `heading_style`: Heading style (atx, setext)
- `bullets`: Bullet style (-, *, +)
- `code_block_style`: Code block style (fenced, indented)
- `preserve_tables`: Whether to preserve tables

## License

MIT
