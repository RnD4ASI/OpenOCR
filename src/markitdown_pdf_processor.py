"""Markdown converter module for converting text to Markdown format using markitdown."""

import markitdown
import io
from typing import Dict, Any, Optional
from loguru import logger

from .exceptions import MarkdownConversionError


class MarkItDownConverter:
    """Class for converting text to Markdown format using markitdown."""
    
    def __init__(self, markdown_options: Optional[Dict[str, Any]] = None):
        """Initialize the Markdown converter.
        
        Args:
            markdown_options: Options to pass to markitdown.
        """
        self.markdown_options = markdown_options or {}
        logger.debug(f"Initialized MarkItDownConverter with options: {self.markdown_options}")
    
    def convert_to_markdown(self, text: str) -> str:
        """Convert text to Markdown format.
        
        Args:
            text: Text to convert to Markdown.
            
        Returns:
            Text converted to Markdown format.
            
        Raises:
            MarkdownConversionError: If there is an error converting text to Markdown.
        """
        try:
            logger.info("Converting text to Markdown using MarkItDown")
            
            # The markitdown v0.1.1 API is different than what we expected
            # Looking at the error, it expects a str directly, not a StringIO
            md = markitdown.MarkItDown()
            
            # Pass the text directly to convert - it accepts str according to the error
            try:
                result = md.convert(text)
                
                # Check if conversion was successful and returned expected data
                if result and hasattr(result, 'markdown'):
                    markdown_text = result.markdown
                    logger.debug(f"Successfully converted {len(text)} characters to Markdown")
                    return markdown_text
                else:
                    # Use a simple fallback if conversion didn't work as expected
                    logger.warning("Markdown conversion didn't return expected output format, using simple conversion")
                    return self._simple_text_to_markdown(text)
                    
            except TypeError:
                # The API seems to have changed, let's try another approach
                logger.warning("Direct conversion failed, trying alternative approach")
                
                # Write the text to a temporary file and convert from there
                import tempfile
                with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as temp:
                    temp.write(text)
                    temp_path = temp.name
                
                try:
                    # Try to convert from the file
                    result = md.convert(temp_path)
                    if result and hasattr(result, 'markdown'):
                        markdown_text = result.markdown
                        logger.debug(f"Successfully converted {len(text)} characters to Markdown")
                        return markdown_text
                    else:
                        return self._simple_text_to_markdown(text)
                except Exception as file_err:
                    logger.warning(f"File-based conversion failed: {file_err}")
                    return self._simple_text_to_markdown(text)
                finally:
                    # Clean up the temporary file
                    import os
                    try:
                        os.unlink(temp_path)
                    except:
                        pass
            
        except Exception as e:
            logger.error(f"Error converting text to Markdown: {e}")
            raise MarkdownConversionError(f"Error converting text to Markdown: {e}")
    
    def _simple_text_to_markdown(self, text: str) -> str:
        """A simple fallback method to convert text to basic Markdown format.
        
        Args:
            text: Text to convert to Markdown.
            
        Returns:
            Text with basic Markdown formatting.
        """
        # Apply some simple conversions to make it look more like Markdown
        # Add proper line breaks
        text = text.replace('\n\n', '\n\n\n')
        
        # Make sure single line breaks work in Markdown
        text = text.replace('\n', '  \n')
        
        # Look for potential headers (lines followed by blank lines)
        lines = text.split('\n')
        result = []
        
        for i, line in enumerate(lines):
            # Skip empty lines
            if not line.strip():
                result.append(line)
                continue
                
            # Check if this might be a header (short line followed by empty line)
            if len(line.strip()) < 80 and i < len(lines)-1 and not lines[i+1].strip():
                # Make it a header if it's not already
                if not line.strip().startswith('#'):
                    result.append(f"## {line}")
                    continue
            
            # Regular line
            result.append(line)
            
        return '\n'.join(result)
