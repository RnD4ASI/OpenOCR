"""PDF processor using DeepSeek-OCR-2 vision-language model.

This processor converts PDF pages to images and runs DeepSeek-OCR-2
inference on each page to extract markdown-formatted text.

Requires: CUDA GPU, transformers==4.46.3, flash-attn, einops, addict, easydict.
"""

import shutil
import tempfile
from pathlib import Path
from typing import Dict, Any, Union, Optional
from loguru import logger

try:
    from .exceptions import PDFExtractionError
    from .utils import is_valid_pdf, ensure_pdf_in_input_dir, PDF_INPUT_DIR
except ImportError:
    from src.exceptions import PDFExtractionError
    from src.utils import is_valid_pdf, ensure_pdf_in_input_dir, PDF_INPUT_DIR

# Resolve PROJECT_ROOT for default model path
_PROJECT_ROOT = Path(__file__).parent.parent.absolute()


class DeepSeekOCR2Processor:
    """Extract text from PDF files using the DeepSeek-OCR-2 model.

    This processor uses the DeepSeek-OCR-2 vision-language model to convert
    document images to markdown. Each PDF page is rendered to an image and
    processed independently.

    Requires a CUDA GPU and flash-attn for optimized inference.
    """

    DEFAULT_MODEL_PATH = str(_PROJECT_ROOT / "model" / "deepseek-ai:DeepSeek-OCR-2")

    def __init__(self, options: Optional[Dict[str, Any]] = None):
        """Initialize the DeepSeek-OCR-2 processor.

        Args:
            options: Configuration options. Supported keys:
                - 'model_path': Path to model directory or HuggingFace model ID.
                - 'dpi': DPI for PDF-to-image rendering (default: 400).
                - 'base_size': Global resolution patch size (default: 1024).
                - 'image_size': Local resolution patch size (default: 768).
                - 'prompt': Inference prompt (default: grounding + markdown).
        """
        self.options = options or {}
        self.model_path = self.options.get("model_path") or self.DEFAULT_MODEL_PATH
        self.dpi = self.options.get("dpi", 400)
        self.base_size = self.options.get("base_size", 1024)
        self.image_size = self.options.get("image_size", 768)
        self.prompt = self.options.get(
            "prompt",
            "<image>\n<|grounding|>Convert the document to markdown.",
        )
        self.model = None
        self.tokenizer = None
        self._load_model()

        logger.debug(f"Initialized DeepSeekOCR2Processor with options: {self.options}")

    def _load_model(self):
        """Load model and tokenizer. All transformers imports are local."""
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as e:
            raise ImportError(
                f"Missing dependencies for DeepSeek-OCR-2: {e}. "
                "Requires: torch (CUDA), transformers==4.46.3, "
                "flash-attn, einops, addict, easydict"
            )

        if not torch.cuda.is_available():
            raise RuntimeError(
                "DeepSeek-OCR-2 requires a CUDA GPU. No CUDA device found."
            )

        logger.info(f"Loading DeepSeek-OCR-2 from {self.model_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        self.model = AutoModel.from_pretrained(
            self.model_path,
            _attn_implementation="flash_attention_2",
            trust_remote_code=True,
            use_safetensors=True,
        )
        self.model = self.model.eval().cuda().to(torch.bfloat16)

        logger.info("DeepSeek-OCR-2 model loaded successfully")

    def _process_single_image(self, image_path: str) -> str:
        """Run inference on a single image file.

        The infer() method with eval_mode=True returns the decoded text
        string directly. It also requires an output_path directory
        (creates subdirs unconditionally), so we use a temp directory.

        Args:
            image_path: Path to the image file.

        Returns:
            Extracted text from the image.
        """
        tmp_output = tempfile.mkdtemp(prefix="deepseek_out_")
        try:
            result = self.model.infer(
                self.tokenizer,
                prompt=self.prompt,
                image_file=image_path,
                output_path=tmp_output,
                base_size=self.base_size,
                image_size=self.image_size,
                crop_mode=True,
                eval_mode=True,
            )
            return result if result else ""
        finally:
            shutil.rmtree(tmp_output, ignore_errors=True)

    def extract_text(self, pdf_path: Union[str, Path]) -> str:
        """Extract markdown text from a PDF file using DeepSeek-OCR-2.

        Converts each page to an image, runs DeepSeek-OCR-2 inference,
        and concatenates page results with page break separators.

        Args:
            pdf_path: Path to the PDF file. Must be in the PDF_INPUT_DIR directory.

        Returns:
            Extracted text from the PDF file in markdown format.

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

            logger.info(f"Processing PDF with DeepSeek-OCR-2: {pdf_path}")
            image_paths, temp_dir = convert_pdf_to_images(pdf_path, dpi=self.dpi)

            page_texts = []
            for i, img_path in enumerate(image_paths):
                logger.info(
                    f"DeepSeek-OCR-2: processing page {i + 1}/{len(image_paths)}"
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
            logger.error(f"Error with DeepSeek-OCR-2 on {pdf_path}: {e}")
            raise PDFExtractionError(
                f"Error extracting text from {pdf_path} with DeepSeek-OCR-2: {e}"
            )
