"""
This module contains the OCR processor classes for PaddleOCR, NanoNet, and DeepSeekOCR.
"""

from pathlib import Path
from typing import Union
import fitz  # PyMuPDF
import numpy as np
from paddleocr import PaddleOCR

class PaddleOCRProcessor:
    """Processor for PaddleOCR."""

    def __init__(self, model_path: str = "models/paddleocr"):
        """Initializes the PaddleOCR processor."""
        det_model_dir = Path(model_path) / "det"
        rec_model_dir = Path(model_path) / "rec"
        cls_model_dir = Path(model_path) / "cls"

        if not det_model_dir.exists() or not rec_model_dir.exists():
            raise FileNotFoundError(
                f"PaddleOCR model directories not found in {model_path}. "
                f"Please download them and place them in {det_model_dir} and {rec_model_dir}."
            )

        self.ocr = PaddleOCR(
            use_angle_cls=True,
            lang='en',
            det_model_dir=str(det_model_dir),
            rec_model_dir=str(rec_model_dir),
            cls_model_dir=str(cls_model_dir) if cls_model_dir.exists() else None,
            show_log=False
        )

    def extract_text(self, pdf_path: Union[str, Path]) -> str:
        """Extracts text from a PDF file using PaddleOCR."""
        pdf_path = Path(pdf_path)
        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF file not found at {pdf_path}")

        doc = fitz.open(pdf_path)
        full_text = []

        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))

            img_np = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)

            if img_np.shape[2] == 4:
                img_np = img_np[..., :3]

            img_bgr = img_np[..., ::-1]

            result = self.ocr.ocr(img_bgr, cls=True)

            if result and result[0] is not None:
                page_text = "\n".join([line[1][0] for line in result[0]])
                full_text.append(page_text)

        return "\n\n".join(full_text)

from docstrange import DocumentExtractor

class NanoNetProcessor:
    """Processor for NanoNet."""

    def __init__(self, api_key: str = None, model_path: str = None):
        """Initializes the NanoNet processor."""
        import torch
        # DocStrange handles model loading internally, but we keep the argument for consistency.
        self.extractor = DocumentExtractor(api_key=api_key)

    def extract_text(self, pdf_path: Union[str, Path]) -> str:
        """Extracts text from a PDF file using NanoNet."""
        pdf_path = Path(pdf_path)
        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF file not found at {pdf_path}")

        result = self.extractor.extract(str(pdf_path))
        return result.extract_markdown()

from transformers import AutoModel, AutoTokenizer
import torch
from PIL import Image
import os

class DeepSeekOCRProcessor:
    """Processor for DeepSeekOCR."""

    def __init__(self, model_path: str = "models/deepseek-ocr"):
        """Initializes the DeepSeekOCR processor."""
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"DeepSeek-OCR model directory not found at {model_path}. "
                f"Please download the model and place it in that directory."
            )

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = self.model.eval().to(self.device).to(torch.bfloat16)

    def extract_text(self, pdf_path: Union[str, Path]) -> str:
        """Extracts text from a PDF file using DeepSeekOCR."""
        pdf_path = Path(pdf_path)
        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF file not found at {pdf_path}")

        doc = fitz.open(pdf_path)
        full_text = []

        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))

            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

            prompt = "<image>\n<|grounding|>Convert the document to markdown. "

            inputs = self.tokenizer(prompt, return_tensors="pt", images=img).to(self.device)

            # Use the correct generate method
            response = self.model.generate(**inputs, max_new_tokens=4096, do_sample=False, num_beams=3)

            # Decode the response
            decoded_text = self.tokenizer.decode(response[0], skip_special_tokens=True)
            full_text.append(decoded_text)

        return "\n\n".join(full_text)
