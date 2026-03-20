"""PDF processor using GLM-OCR vision-language model.

This processor converts PDF pages to images and runs GLM-OCR inference
on each page to extract text. Supports MPS (Apple Silicon), CUDA, and
CPU backends.

Requires: transformers>=5.0.0 (from source).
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


class GLMOCRProcessor:
    """Extract text from PDF files using the GLM-OCR model.

    This processor uses the GLM-OCR vision-language model (0.9B parameters)
    for document text recognition. Supports prompts for text recognition,
    formula recognition, and table recognition.

    Supports MPS (Apple Silicon), CUDA, and CPU backends.
    """

    DEFAULT_MODEL_PATH = str(_PROJECT_ROOT / "model" / "zai-org:GLM-OCR")

    def __init__(self, options: Optional[Dict[str, Any]] = None):
        """Initialize the GLM-OCR processor.

        Args:
            options: Configuration options. Supported keys:
                - 'model_path': Path to model directory or HuggingFace model ID.
                - 'dpi': DPI for PDF-to-image rendering (default: 400).
                - 'max_new_tokens': Max tokens to generate per page (default: 8192).
                - 'prompt': Recognition prompt. Options:
                    "Text Recognition:" (default), "Formula Recognition:",
                    "Table Recognition:".
        """
        self.options = options or {}
        self.model_path = self.options.get("model_path") or self.DEFAULT_MODEL_PATH
        self.dpi = self.options.get("dpi", 400)
        self.max_new_tokens = self.options.get("max_new_tokens", 8192)
        self.prompt = self.options.get("prompt", "Text Recognition:")
        self.model = None
        self.processor = None
        self.device = None
        self.dtype = None
        self._load_model()

        logger.debug(f"Initialized GLMOCRProcessor with options: {self.options}")

    def _load_model(self):
        """Load model and processor. All transformers imports are local."""
        try:
            from transformers import AutoProcessor, AutoModelForImageTextToText
        except ImportError as e:
            raise ImportError(
                f"Missing dependencies for GLM-OCR: {e}. "
                "Requires: transformers>=5.0.0 (install from source: "
                "pip install git+https://github.com/huggingface/transformers)"
            )
        import torch

        if torch.cuda.is_available():
            self.device = "cuda"
            self.dtype = torch.bfloat16
        elif torch.backends.mps.is_available():
            self.device = "mps"
            self.dtype = torch.float32
        else:
            self.device = "cpu"
            self.dtype = torch.float32

        logger.info(
            f"Loading GLM-OCR from {self.model_path} "
            f"(device={self.device}, dtype={self.dtype})"
        )

        self.processor = AutoProcessor.from_pretrained(self.model_path)

        # On non-CUDA devices, cap the image processor's shortest_edge to
        # avoid the default 12544 which requires ~35GB of GPU memory.
        self.max_image_size = self.options.get("max_image_size", 2048)
        if self.device != "cuda":
            self.processor.image_processor.size = {
                "shortest_edge": self.max_image_size,
                "longest_edge": self.max_image_size * self.max_image_size,
            }
            logger.info(
                f"Capped image processor shortest_edge to {self.max_image_size} "
                f"for {self.device} device"
            )
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path, torch_dtype=self.dtype
        ).to(self.device)

        logger.info("GLM-OCR loaded successfully")

    def _process_single_image(self, image_path: str) -> str:
        """Run inference on a single image file.

        GLM-OCR uses a chat template with an image and a text prompt.
        The token_type_ids key must be popped before generation (per README).
        Uses skip_special_tokens=False per official documentation.

        Args:
            image_path: Path to the image file.

        Returns:
            Extracted text from the image.
        """
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": image_path},
                    {"type": "text", "text": self.prompt},
                ],
            }
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)

        # GLM-OCR requires popping token_type_ids before generation
        inputs.pop("token_type_ids", None)

        generated_ids = self.model.generate(
            **inputs, max_new_tokens=self.max_new_tokens
        )
        output_text = self.processor.decode(
            generated_ids[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True, # Modified by SC
        )
        return output_text

    def extract_text(self, pdf_path: Union[str, Path]) -> str:
        """Extract markdown text from a PDF file using GLM-OCR.

        Converts each page to an image, runs GLM-OCR inference,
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

            logger.info(f"Processing PDF with GLM-OCR: {pdf_path}")
            image_paths, temp_dir = convert_pdf_to_images(
                pdf_path, dpi=self.dpi
            )

            page_texts = []
            for i, img_path in enumerate(image_paths):
                logger.info(
                    f"GLM-OCR: processing page {i + 1}/{len(image_paths)}"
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
            logger.error(f"Error with GLM-OCR on {pdf_path}: {e}")
            raise PDFExtractionError(
                f"Error extracting text from {pdf_path} with GLM-OCR: {e}"
            )
