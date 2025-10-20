"""Custom exceptions for the OpenOCR module."""

class OpenOCRError(Exception):
    """Base exception for all OpenOCR exceptions."""
    pass


class PDFExtractionError(OpenOCRError):
    """Exception raised when there is an error extracting text from a PDF."""
    pass


class MarkdownConversionError(OpenOCRError):
    """Exception raised when there is an error converting text to Markdown."""
    pass


class FileIOError(OpenOCRError):
    """Exception raised when there is an error reading or writing files."""
    pass


class ConfigurationError(OpenOCRError):
    """Exception raised when there is an error with the configuration."""
    pass
