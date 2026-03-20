"""Utility for converting PDF pages to temporary image files.

This module provides a shared function used by VLM-based OCR processors
(DeepSeek-OCR-2, LightOnOCR-2-1B, GLM-OCR) to convert PDF pages to images
before running inference. Uses pypdfium2 for rendering (pure Python, no
system dependencies).
"""

import os
import tempfile
from pathlib import Path
from typing import List, Tuple, Union, Optional
from loguru import logger


def convert_pdf_to_images(
    pdf_path: Union[str, Path],
    dpi: int = 200,
    output_dir: Optional[str] = None,
) -> Tuple[List[str], str]:
    """Convert each page of a PDF to a PNG image file.

    Args:
        pdf_path: Path to the PDF file.
        dpi: Resolution for rendering (default 200).
        output_dir: Directory for images. If None, creates a temp dir.

    Returns:
        Tuple of (list of image file paths, directory path).
        The caller is responsible for cleaning up the directory when done.

    Raises:
        ImportError: If pypdfium2 is not installed.
        RuntimeError: If PDF rendering fails.
    """
    try:
        import pypdfium2 as pdfium
    except ImportError:
        raise ImportError(
            "pypdfium2 is required for PDF-to-image conversion. "
            "Install it with: pip install pypdfium2"
        )

    pdf_path = str(pdf_path)

    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="openocr_images_")
    else:
        os.makedirs(output_dir, exist_ok=True)

    image_paths: List[str] = []
    scale = dpi / 72  # pypdfium2 default resolution is 72 DPI

    try:
        pdf = pdfium.PdfDocument(pdf_path)
        page_count = len(pdf)

        for page_index in range(page_count):
            page = pdf[page_index]
            pil_image = page.render(scale=scale).to_pil()
            image_path = os.path.join(
                output_dir, f"page_{page_index + 1:04d}.png"
            )
            pil_image.save(image_path, format="PNG")
            image_paths.append(image_path)
            logger.debug(
                f"Rendered page {page_index + 1}/{page_count} to {image_path}"
            )

        pdf.close()
    except Exception as e:
        raise RuntimeError(f"Failed to convert PDF to images: {e}")

    logger.info(f"Converted {len(image_paths)} pages from {pdf_path}")
    return image_paths, output_dir
