"""
Text cleaning and normalization utilities for document processing.
"""

import re
from typing import Dict, List, Optional, Any
import logging

logger = logging.getLogger(__name__)


class TextCleaner:
    """Text cleaning and normalization utility."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the text cleaner with configuration.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Default configuration
        self.config.setdefault('remove_headers_footers', True)
        self.config.setdefault('remove_page_numbers', True)
        self.config.setdefault('normalize_whitespace', True)
        self.config.setdefault('remove_special_chars', False)
        self.config.setdefault('min_chunk_size', 100)
        self.config.setdefault('max_line_length', 1000)
        
        # Compile regex patterns
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Compile regex patterns for text cleaning."""
        # Page number patterns
        self.page_number_patterns = [
            re.compile(r'^\s*\d+\s*$', re.MULTILINE),  # Standalone numbers
            re.compile(r'^\s*Page\s+\d+\s*$', re.MULTILINE | re.IGNORECASE),
            re.compile(r'^\s*-\s*\d+\s*-\s*$', re.MULTILINE),
        ]
        
        # Header/footer patterns
        self.header_footer_patterns = [
            re.compile(r'^\s*[A-Z\s]+\s*$', re.MULTILINE),  # ALL CAPS lines
            re.compile(r'^\s*©\s*\d{4}\s*[A-Za-z\s]+\s*$', re.MULTILINE),  # Copyright
            re.compile(r'^\s*Confidential\s*$', re.MULTILINE | re.IGNORECASE),
            re.compile(r'^\s*Draft\s*$', re.MULTILINE | re.IGNORECASE),
        ]
        
        # Whitespace patterns
        self.whitespace_patterns = [
            re.compile(r'\s+', re.MULTILINE),  # Multiple spaces
            re.compile(r'\n\s*\n\s*\n+', re.MULTILINE),  # Multiple newlines
            re.compile(r'^\s+|\s+$', re.MULTILINE),  # Leading/trailing whitespace
        ]
        
        # Special character patterns
        self.special_char_patterns = [
            re.compile(r'[^\w\s\.\,\;\:\!\?\-\(\)\[\]\{\}\"\']+'),  # Non-alphanumeric
        ]
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text content.
        
        Args:
            text: Raw text content
            
        Returns:
            Cleaned text content
        """
        if not text:
            return ""
        
        # Remove page numbers
        if self.config.get('remove_page_numbers', True):
            text = self._remove_page_numbers(text)
        
        # Remove headers and footers
        if self.config.get('remove_headers_footers', True):
            text = self._remove_headers_footers(text)
        
        # Normalize whitespace
        if self.config.get('normalize_whitespace', True):
            text = self._normalize_whitespace(text)
        
        # Remove special characters
        if self.config.get('remove_special_chars', False):
            text = self._remove_special_characters(text)
        
        # Split into chunks if needed
        if self.config.get('min_chunk_size'):
            text = self._split_into_chunks(text)
        
        return text.strip()
    
    def _remove_page_numbers(self, text: str) -> str:
        """Remove page numbers from text."""
        for pattern in self.page_number_patterns:
            text = pattern.sub('', text)
        return text
    
    def _remove_headers_footers(self, text: str) -> str:
        """Remove headers and footers from text."""
        lines = text.split('\n')
        filtered_lines = []
        
        for line in lines:
            # Skip lines that match header/footer patterns
            skip_line = False
            for pattern in self.header_footer_patterns:
                if pattern.match(line.strip()):
                    skip_line = True
                    break
            
            # Skip very short lines that might be headers/footers
            if len(line.strip()) < 3:
                skip_line = True
            
            if not skip_line:
                filtered_lines.append(line)
        
        return '\n'.join(filtered_lines)
    
    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace in text."""
        # Replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text)
        
        # Replace multiple newlines with double newline
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        
        # Remove leading/trailing whitespace from lines
        lines = [line.strip() for line in text.split('\n')]
        
        # Remove empty lines
        lines = [line for line in lines if line]
        
        return '\n'.join(lines)
    
    def _remove_special_characters(self, text: str) -> str:
        """Remove special characters from text."""
        for pattern in self.special_char_patterns:
            text = pattern.sub(' ', text)
        return text
    
    def _split_into_chunks(self, text: str) -> str:
        """Split text into manageable chunks."""
        min_chunk_size = self.config.get('min_chunk_size', 100)
        max_line_length = self.config.get('max_line_length', 1000)
        
        # Split by paragraphs first
        paragraphs = text.split('\n\n')
        chunks = []
        current_chunk = []
        current_length = 0
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            # Check if paragraph is too long
            if len(paragraph) > max_line_length:
                # Split long paragraphs
                sentences = re.split(r'[.!?]+', paragraph)
                for sentence in sentences:
                    sentence = sentence.strip()
                    if not sentence:
                        continue
                    
                    if current_length + len(sentence) > min_chunk_size and current_chunk:
                        chunks.append('\n\n'.join(current_chunk))
                        current_chunk = [sentence]
                        current_length = len(sentence)
                    else:
                        current_chunk.append(sentence)
                        current_length += len(sentence)
            else:
                if current_length + len(paragraph) > min_chunk_size and current_chunk:
                    chunks.append('\n\n'.join(current_chunk))
                    current_chunk = [paragraph]
                    current_length = len(paragraph)
                else:
                    current_chunk.append(paragraph)
                    current_length += len(paragraph)
        
        # Add remaining chunk
        if current_chunk:
            chunks.append('\n\n'.join(current_chunk))
        
        return '\n\n---\n\n'.join(chunks)
    
    def extract_sections(self, text: str) -> List[Dict[str, str]]:
        """
        Extract sections from text based on headers.
        
        Args:
            text: Text content to extract sections from
            
        Returns:
            List of sections with headers and content
        """
        sections = []
        
        # Split by potential headers (lines that end with numbers or are all caps)
        lines = text.split('\n')
        current_section = {'header': '', 'content': []}
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check if line is a header
            is_header = (
                re.match(r'^[A-Z\s]+\d*$', line) or  # ALL CAPS with optional number
                re.match(r'^Chapter\s+\d+', line, re.IGNORECASE) or  # Chapter headers
                re.match(r'^\d+\.\s+[A-Z]', line) or  # Numbered sections
                re.match(r'^[A-Z][a-z]+\s+\d+', line)  # Title with number
            )
            
            if is_header and len(line) < 100:  # Headers are usually short
                # Save previous section
                if current_section['content']:
                    current_section['content'] = '\n'.join(current_section['content'])
                    sections.append(current_section)
                
                # Start new section
                current_section = {'header': line, 'content': []}
            else:
                current_section['content'].append(line)
        
        # Add final section
        if current_section['content']:
            current_section['content'] = '\n'.join(current_section['content'])
            sections.append(current_section)
        
        return sections
    
    def extract_keywords(self, text: str, max_keywords: int = 50) -> List[str]:
        """
        Extract keywords from text.
        
        Args:
            text: Text content
            max_keywords: Maximum number of keywords to extract
            
        Returns:
            List of keywords
        """
        # Simple keyword extraction based on frequency
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        
        # Remove common stop words
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those'
        }
        
        words = [word for word in words if word not in stop_words]
        
        # Count word frequencies
        word_freq = {}
        for word in words:
            word_freq[word] = word_freq.get(word, 0) + 1
        
        # Sort by frequency and return top keywords
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [word for word, freq in sorted_words[:max_keywords]]

