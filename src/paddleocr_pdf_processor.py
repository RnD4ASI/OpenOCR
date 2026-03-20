"""PDF processor using PaddleOCR-VL-1.5 vision-language model.

This processor converts PDF pages to images and runs PaddleOCR-VL-1.5
inference on each page to extract text. Supports MPS (Apple Silicon),
CUDA, and CPU backends.

Requires: transformers>=5.0.0 (from source), pypdfium2, pillow.
"""

import shutil
from pathlib import Path
from typing import Dict, Any, Union, Optional
from loguru import logger
from PIL import Image

try:
    from .exceptions import PDFExtractionError
    from .utils import is_valid_pdf, ensure_pdf_in_input_dir, PDF_INPUT_DIR
except ImportError:
    from src.exceptions import PDFExtractionError
    from src.utils import is_valid_pdf, ensure_pdf_in_input_dir, PDF_INPUT_DIR

_PROJECT_ROOT = Path(__file__).parent.parent.absolute()


class PaddleOCRVLProcessor:
    """Extract text from PDF files using the PaddleOCR-VL-1.5 model.

    This processor uses the PaddleOCR-VL-1.5 vision-language model (0.9B
    parameters) for document text recognition. Supports multiple task
    prompts: OCR, table, formula, chart, spotting, and seal recognition.

    Supports MPS (Apple Silicon), CUDA, and CPU backends.
    """

    DEFAULT_MODEL_PATH = str(
        _PROJECT_ROOT / "model" / "PaddlePaddle:PaddleOCR-VL-1.5"
    )

    PROMPTS = {
        "ocr": "OCR:",
        "table": "Table Recognition:",
        "formula": "Formula Recognition:",
        "chart": "Chart Recognition:",
        "spotting": "Spotting:",
        "seal": "Seal Recognition:",
    }

    def __init__(self, options: Optional[Dict[str, Any]] = None):
        """Initialize the PaddleOCR-VL-1.5 processor.

        Args:
            options: Configuration options. Supported keys:
                - 'model_path': Path to model directory or HuggingFace model ID.
                - 'dpi': DPI for PDF-to-image rendering (default: 400).
                - 'max_new_tokens': Max tokens to generate per page (default: 4096).
                - 'prompt': Recognition prompt string or task key from PROMPTS
                    (default: "OCR:").
        """
        self.options = options or {}
        self.model_path = self.options.get("model_path") or self.DEFAULT_MODEL_PATH
        self.dpi = self.options.get("dpi", 400)
        self.max_new_tokens = self.options.get("max_new_tokens", 4096)

        prompt_value = self.options.get("prompt", "OCR:")
        self.prompt = self.PROMPTS.get(prompt_value, prompt_value)

        self.model = None
        self.processor = None
        self.device = None
        self.dtype = None
        self._load_model()

        logger.debug(
            f"Initialized PaddleOCRVLProcessor with options: {self.options}"
        )

    def _load_model(self):
        """Load model and processor. All transformers imports are local."""
        try:
            from transformers import AutoProcessor, AutoModelForImageTextToText
        except ImportError as e:
            raise ImportError(
                f"Missing dependencies for PaddleOCR-VL-1.5: {e}. "
                "Requires: transformers>=5.0.0 (install from source: "
                "pip install git+https://github.com/huggingface/transformers)"
            )
        import torch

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
            f"Loading PaddleOCR-VL-1.5 from {self.model_path} "
            f"(device={self.device}, dtype={self.dtype})"
        )

        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path, torch_dtype=self.dtype
        ).to(self.device).eval()

        logger.info("PaddleOCR-VL-1.5 loaded successfully")

    def _process_single_image(self, image_path: str) -> str:
        """Run inference on a single image file.

        PaddleOCR-VL-1.5 uses a chat template with an image and a text
        prompt. Images are passed as PIL objects with images_kwargs to
        control resolution.

        Args:
            image_path: Path to the image file.

        Returns:
            Extracted text from the image.
        """
        image = Image.open(image_path).convert("RGB")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.prompt},
                ],
            }
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            images_kwargs={
                "size": {
                    "shortest_edge": self.processor.image_processor.min_pixels,
                    "longest_edge": self.processor.image_processor.max_pixels,
                }
            },
        ).to(self.model.device)

        import torch
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens
            )

        output_text = self.processor.decode(
            generated_ids[0][inputs["input_ids"].shape[1]:-1],
            skip_special_tokens=True,
        )
        return output_text

    def extract_text(self, pdf_path: Union[str, Path]) -> str:
        """Extract markdown text from a PDF file using PaddleOCR-VL-1.5.

        Converts each page to an image, runs PaddleOCR-VL-1.5 inference,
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

            logger.info(f"Processing PDF with PaddleOCR-VL-1.5: {pdf_path}")
            image_paths, temp_dir = convert_pdf_to_images(
                pdf_path, dpi=self.dpi
            )

            page_texts = []
            for i, img_path in enumerate(image_paths):
                logger.info(
                    f"PaddleOCR-VL-1.5: processing page {i + 1}/{len(image_paths)}"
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
            logger.error(f"Error with PaddleOCR-VL-1.5 on {pdf_path}: {e}")
            raise PDFExtractionError(
                f"Error extracting text from {pdf_path} with PaddleOCR-VL-1.5: {e}"
            )
