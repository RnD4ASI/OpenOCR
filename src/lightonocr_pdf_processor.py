"""PDF processor using LightOnOCR-2-1B vision-language model.

This processor converts PDF pages to images and runs LightOnOCR-2-1B
inference on each page to extract text. Supports MPS (Apple Silicon),
CUDA, and CPU backends.

Requires: transformers>=5.0.0 (from source), pypdfium2, pillow.
"""

import shutil
from pathlib import Path
from typing import Dict, Any, Union, Optional
from loguru import logger

try:
    from .exceptions import PDFExtractionError
    from .utils import is_valid_pdf, ensure_pdf_in_input_dir, PDF_INPUT_DIR
except ImportError:
    from src.exceptions import PDFExtractionError
    from src.utils import is_valid_pdf, ensure_pdf_in_input_dir, PDF_INPUT_DIR

_PROJECT_ROOT = Path(__file__).parent.parent.absolute()


class LightOnOCRProcessor:
    """Extract text from PDF files using the LightOnOCR-2-1B model.

    This processor uses the LightOnOCR-2-1B vision-language model for
    end-to-end OCR. No explicit text prompt is needed — OCR behavior
    is embedded in the model weights.

    Supports MPS (Apple Silicon), CUDA, and CPU backends.
    """

    DEFAULT_MODEL_PATH = str(
        _PROJECT_ROOT / "model" / "lightonai:LightOnOCR-2-1B"
    )

    def __init__(self, options: Optional[Dict[str, Any]] = None):
        """Initialize the LightOnOCR-2-1B processor.

        Args:
            options: Configuration options. Supported keys:
                - 'model_path': Path to model directory or HuggingFace model ID.
                - 'dpi': DPI for PDF-to-image rendering (default: 400).
                - 'max_new_tokens': Max tokens to generate per page (default: 4096).
        """
        self.options = options or {}
        self.model_path = self.options.get("model_path") or self.DEFAULT_MODEL_PATH
        self.dpi = self.options.get("dpi", 400)
        self.max_new_tokens = self.options.get("max_new_tokens", 4096)
        self.model = None
        self.processor = None
        self.device = None
        self.dtype = None
        self._load_model()

        logger.debug(f"Initialized LightOnOCRProcessor with options: {self.options}")

    def _load_model(self):
        """Load model and processor. All transformers imports are local."""
        try:
            import torch
            from transformers import (
                LightOnOcrForConditionalGeneration,
                LightOnOcrProcessor,
            )
        except ImportError as e:
            raise ImportError(
                f"Missing dependencies for LightOnOCR-2-1B: {e}. "
                "Requires: transformers>=5.0.0 (install from source: "
                "pip install git+https://github.com/huggingface/transformers), "
                "pypdfium2, pillow"
            )

        # Device selection matching the official README pattern
        if torch.backends.mps.is_available():
            self.device = "mps"
            self.dtype = torch.float32
        elif torch.cuda.is_available():
            self.device = "cuda"
            self.dtype = torch.bfloat16
        else:
            self.device = "cpu"
            self.dtype = torch.float32

        logger.info(
            f"Loading LightOnOCR-2-1B from {self.model_path} "
            f"(device={self.device}, dtype={self.dtype})"
        )

        self.model = LightOnOcrForConditionalGeneration.from_pretrained(
            self.model_path, torch_dtype=self.dtype
        ).to(self.device)
        self.processor = LightOnOcrProcessor.from_pretrained(self.model_path)

        logger.info("LightOnOCR-2-1B loaded successfully")

    def _process_single_image(self, image_path: str) -> str:
        """Run inference on a single image file.

        LightOnOCR uses a chat template with only an image — no text
        prompt is needed. The 'url' field accepts a local file path.

        Args:
            image_path: Path to the image file.

        Returns:
            Extracted text from the image.
        """
        import torch

        conversation = [
            {
                "role": "user",
                "content": [{"type": "image", "url": image_path}],
            }
        ]

        inputs = self.processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        # Float tensors need both device and dtype; int tensors need only device
        inputs = {
            k: v.to(device=self.device, dtype=self.dtype)
            if v.is_floating_point()
            else v.to(self.device)
            for k, v in inputs.items()
        }

        output_ids = self.model.generate(
            **inputs, max_new_tokens=self.max_new_tokens
        )
        generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        output_text = self.processor.decode(
            generated_ids, skip_special_tokens=True
        )
        return output_text

    def extract_text(self, pdf_path: Union[str, Path]) -> str:
        """Extract markdown text from a PDF file using LightOnOCR-2-1B.

        Converts each page to an image, runs LightOnOCR-2-1B inference,
        and concatenates page results with page break separators.

        Args:
            pdf_path: Path to the PDF file. Must be in the PDF_INPUT_DIR directory.

        Returns:
            Extracted text from the PDF file.

        Raises:
            PDFExtractionError: If there is an error extracting text.
        """
        try:
            pdf_path = ensure_pdf_in_input_dir(pdf_path)
        except Exception as e:
            raise PDFExtractionError(
                f"PDF file must be in the {PDF_INPUT_DIR} directory: {e}"
            )

        pdf_path = Path(pdf_path)
        if not is_valid_pdf(pdf_path):
            raise PDFExtractionError(f"Invalid PDF file: {pdf_path}")

        try:
            from .pdf_to_image import convert_pdf_to_images

            logger.info(f"Processing PDF with LightOnOCR-2-1B: {pdf_path}")
            image_paths, temp_dir = convert_pdf_to_images(
                pdf_path, dpi=self.dpi
            )

            page_texts = []
            for i, img_path in enumerate(image_paths):
                logger.info(
                    f"LightOnOCR-2-1B: processing page "
                    f"{i + 1}/{len(image_paths)}"
                )
                text = self._process_single_image(img_path)
                page_texts.append(text)

            shutil.rmtree(temp_dir, ignore_errors=True)

            combined = "\n\n---\n\n".join(page_texts)
            logger.debug(
                f"Extracted {len(combined)} characters from {pdf_path}"
            )
            return combined

        except PDFExtractionError:
            raise
        except Exception as e:
            logger.error(f"Error with LightOnOCR-2-1B on {pdf_path}: {e}")
            raise PDFExtractionError(
                f"Error extracting text from {pdf_path} with LightOnOCR-2-1B: {e}"
            )
