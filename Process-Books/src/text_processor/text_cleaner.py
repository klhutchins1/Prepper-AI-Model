"""
Enhanced text processing pipeline with cleaning, structuring, metadata extraction, and content categorization.
"""

import logging
import re
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import isbnlib
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)


@dataclass
class DocumentMetadata:
    """Document metadata extracted from text."""
    title: Optional[str] = None
    author: Optional[str] = None
    publication_date: Optional[str] = None
    isbn: Optional[str] = None
    publisher: Optional[str] = None
    language: Optional[str] = None
    page_count: Optional[int] = None
    word_count: Optional[int] = None
    content_type: Optional[str] = None
    categories: List[str] = None
    confidence: float = 0.0


@dataclass
class TextStructure:
    """Text structure information."""
    chapters: List[Dict] = None
    sections: List[Dict] = None
    headings: List[Dict] = None
    paragraphs: List[Dict] = None
    lists: List[Dict] = None
    tables: List[Dict] = None


class EnhancedTextCleaner:
    """Enhanced text cleaner with comprehensive processing pipeline."""
    
    def __init__(self, config: Dict):
        """
        Initialize enhanced text cleaner.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        
        # Cleaning settings
        self.remove_headers_footers = config.get('remove_headers_footers', True)
        self.remove_page_numbers = config.get('remove_page_numbers', True)
        self.normalize_whitespace = config.get('normalize_whitespace', True)
        self.remove_special_chars = config.get('remove_special_chars', False)
        self.min_chunk_size = config.get('min_chunk_size', 100)
        self.max_line_length = config.get('max_line_length', 1000)
        
        # Structure detection settings
        self.detect_chapters = config.get('detect_chapters', True)
        self.detect_sections = config.get('detect_sections', True)
        self.detect_headings = config.get('detect_headings', True)
        
        # Metadata extraction settings
        self.extract_metadata = config.get('extract_metadata', True)
        self.extract_isbn = config.get('extract_isbn', True)
        self.extract_dates = config.get('extract_dates', True)
        
        # Content categorization settings
        self.categorize_content = config.get('categorize_content', True)
        self.confidence_threshold = config.get('confidence_threshold', 0.3)  # Lower threshold for better detection
        
        # Initialize patterns
        self._initialize_patterns()
        
    def _initialize_patterns(self):
        """Initialize regex patterns for text processing."""
        
        # Page number patterns
        self.page_patterns = [
            r'\b(?:page|p\.?)\s*\d+\b',
            r'\b\d+\s*(?:of|/)\s*\d+\b',
            r'^\s*\d+\s*$',
            r'^\s*-\s*\d+\s*-\s*$'
        ]
        
        # Header/footer patterns
        self.header_footer_patterns = [
            r'^\s*(?:header|footer|title|author|copyright|all rights reserved)\s*$',
            r'^\s*©\s*\d{4}\s*.*$',
            r'^\s*confidential\s*$',
            r'^\s*draft\s*$'
        ]
        
        # Chapter/section patterns
        self.chapter_patterns = [
            r'^\s*chapter\s+\d+[:\s]',
            r'^\s*\d+\.\s*[A-Z][^.]*$',
            r'^\s*[IVX]+\.\s*[A-Z][^.]*$',
            r'^\s*[A-Z][A-Z\s]{3,}$',
            r'^\s*chapter\s+\d+[:\s].*$',
            r'^\s*chapter\s+[IVX]+[:\s].*$'
        ]
        
        # Heading patterns
        self.heading_patterns = [
            r'^\s*\d+\.\d+\s+[A-Z][^.]*$',
            r'^\s*[A-Z][A-Z\s]{2,}$',
            r'^\s*[a-z]\s+[A-Z][^.]*$'
        ]
        
        # ISBN patterns
        self.isbn_patterns = [
            r'\b(?:ISBN|isbn)[:\s]*([0-9\-]{10,17})\b',
            r'\b([0-9]{3}-[0-9]{1,5}-[0-9]{1,7}-[0-9X])\b',
            r'\b([0-9]{10,13})\b'
        ]
        
        # Date patterns
        self.date_patterns = [
            r'\b(?:published|copyright|©)\s*(?:in\s*)?(\d{4})\b',
            r'\b(\d{4})\s*(?:edition|ed\.?)\b',
            r'\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{4}\b',
            r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b'
        ]
        
        # Content category keywords
        self.category_keywords = {
            'medical': ['medical', 'health', 'medicine', 'treatment', 'diagnosis', 'symptoms', 'disease', 'patient', 'doctor', 'hospital', 'clinic', 'pharmacy', 'drug', 'medication', 'therapy', 'surgery', 'emergency', 'first aid', 'wound', 'injury', 'infection', 'antibiotic', 'vaccine', 'immunization'],
            'survival': ['survival', 'preparedness', 'emergency', 'disaster', 'shelter', 'food storage', 'water purification', 'first aid', 'navigation', 'wilderness', 'camping', 'hunting', 'fishing', 'trapping', 'fire starting', 'shelter building', 'bushcraft', 'off-grid', 'self-sufficient', 'homesteading', 'backpacking', 'outdoor', 'wilderness medicine'],
            'technical': ['technical', 'engineering', 'construction', 'mechanical', 'electrical', 'electronics', 'computer', 'programming', 'software', 'hardware', 'system', 'technology', 'automation', 'robotics', 'manufacturing', 'industrial', 'machinery', 'equipment', 'tools', 'blueprint', 'schematic', 'diagram', 'specification', 'protocol'],
            'agriculture': ['agriculture', 'farming', 'gardening', 'horticulture', 'crop', 'livestock', 'animal husbandry', 'soil', 'fertilizer', 'irrigation', 'harvest', 'planting', 'seeds', 'greenhouse', 'organic', 'sustainable', 'permaculture', 'aquaponics', 'hydroponics', 'beekeeping', 'poultry', 'dairy', 'veterinary'],
            'cooking': ['cooking', 'recipe', 'food', 'culinary', 'kitchen', 'baking', 'grilling', 'preservation', 'canning', 'fermentation', 'dehydration', 'smoking', 'curing', 'spice', 'herb', 'ingredient', 'nutrition', 'diet', 'meal', 'cuisine', 'gastronomy', 'chef', 'cookbook'],
            'education': ['education', 'learning', 'teaching', 'curriculum', 'lesson', 'course', 'training', 'instruction', 'tutorial', 'guide', 'manual', 'textbook', 'academic', 'scholarly', 'research', 'study', 'knowledge', 'information', 'reference', 'encyclopedia', 'dictionary', 'thesaurus'],
            'business': ['business', 'management', 'marketing', 'finance', 'accounting', 'economics', 'entrepreneurship', 'strategy', 'leadership', 'organization', 'administration', 'operations', 'sales', 'customer', 'market', 'investment', 'budget', 'planning', 'analysis', 'consulting', 'corporate', 'commercial']
        }
        
    def process_text(self, text: str, filename: str = None) -> Dict:
        """
        Process text through the complete pipeline.
        
        Args:
            text: Raw text to process
            filename: Optional filename for context
            
        Returns:
            Dictionary containing:
            - cleaned_text: Processed text
            - metadata: Extracted metadata
            - structure: Text structure information
            - categories: Content categories
            - statistics: Processing statistics
        """
        logger.info(f"Starting text processing pipeline for {filename or 'unknown'}")
        
        # Step 1: Clean text
        cleaned_text = self._clean_text(text)
        
        # Step 2: Extract metadata
        metadata = None
        if self.extract_metadata:
            metadata = self._extract_metadata(cleaned_text, filename)
        
        # Step 3: Detect structure
        structure = None
        if self.detect_chapters or self.detect_sections or self.detect_headings:
            structure = self._detect_structure(cleaned_text)
        
        # Step 4: Categorize content
        categories = None
        if self.categorize_content:
            categories = self._categorize_content(cleaned_text)
        
        # Step 5: Generate statistics
        statistics = self._generate_statistics(cleaned_text, metadata, structure, categories)
        
        return {
            'cleaned_text': cleaned_text,
            'metadata': metadata,
            'structure': structure,
            'categories': categories,
            'statistics': statistics,
            'processing_info': {
                'timestamp': datetime.now().isoformat(),
                'filename': filename,
                'pipeline_version': '1.0'
            }
        }
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        if not text:
            return ""
        
        # Split into lines for processing
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            # Remove page numbers
            if self.remove_page_numbers:
                line = self._remove_page_numbers(line)
            
            # Remove headers/footers
            if self.remove_headers_footers:
                line = self._remove_headers_footers(line)
            
            # Skip empty lines after cleaning
            if line.strip():
                cleaned_lines.append(line)
        
        # Join lines back together
        cleaned_text = '\n'.join(cleaned_lines)
        
        # Normalize whitespace
        if self.normalize_whitespace:
            cleaned_text = self._normalize_whitespace(cleaned_text)
        
        # Remove special characters
        if self.remove_special_chars:
            cleaned_text = self._remove_special_chars(cleaned_text)
        
        return cleaned_text
    
    def _remove_page_numbers(self, line: str) -> str:
        """Remove page numbers from a line."""
        for pattern in self.page_patterns:
            line = re.sub(pattern, '', line, flags=re.IGNORECASE)
        return line
    
    def _remove_headers_footers(self, line: str) -> str:
        """Remove header/footer content from a line."""
        for pattern in self.header_footer_patterns:
            if re.match(pattern, line, re.IGNORECASE):
                return ""
        return line
    
    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace in text."""
        # Replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text)
        # Replace multiple newlines with single newline
        text = re.sub(r'\n\s*\n', '\n\n', text)
        # Remove leading/trailing whitespace
        text = text.strip()
        return text
    
    def _remove_special_chars(self, text: str) -> str:
        """Remove special characters from text."""
        # Keep alphanumeric, spaces, and basic punctuation
        text = re.sub(r'[^\w\s.,!?;:()\-]', '', text)
        return text
    
    def _extract_metadata(self, text: str, filename: str = None) -> DocumentMetadata:
        """Extract metadata from text."""
        metadata = DocumentMetadata()
        
        # Extract title (look for prominent lines)
        lines = text.split('\n')
        for line in lines[:20]:  # Check first 20 lines
            line = line.strip()
            if len(line) > 10 and len(line) < 200:
                # Look for title patterns
                if (line.isupper() or 
                    re.match(r'^[A-Z][A-Z\s]+$', line) or
                    'by' in line.lower() or
                    'author' in line.lower()):
                    if not metadata.title:
                        metadata.title = line
                        break
        
        # Extract ISBN
        if self.extract_isbn:
            metadata.isbn = self._extract_isbn(text)
        
        # Extract publication date
        if self.extract_dates:
            metadata.publication_date = self._extract_publication_date(text)
        
        # Extract author (look for common patterns)
        metadata.author = self._extract_author(text)
        
        # Calculate word count
        metadata.word_count = len(text.split())
        
        # Determine content type
        metadata.content_type = self._determine_content_type(text)
        
        return metadata
    
    def _extract_isbn(self, text: str) -> Optional[str]:
        """Extract ISBN from text."""
        for pattern in self.isbn_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                # Clean up the ISBN
                isbn = re.sub(r'[^\dX]', '', match.upper())
                if len(isbn) in [10, 13]:
                    # Validate ISBN
                    if isbnlib.is_isbn10(isbn) or isbnlib.is_isbn13(isbn):
                        return isbn
        return None
    
    def _extract_publication_date(self, text: str) -> Optional[str]:
        """Extract publication date from text."""
        for pattern in self.date_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                if len(match) == 4 and 1900 <= int(match) <= datetime.now().year:
                    return match
        return None
    
    def _extract_author(self, text: str) -> Optional[str]:
        """Extract author from text."""
        # Look for common author patterns
        author_patterns = [
            r'by\s+([A-Z][a-z]+\s+[A-Z][a-z]+)',
            r'author[:\s]+([A-Z][a-z]+\s+[A-Z][a-z]+)',
            r'written by\s+([A-Z][a-z]+\s+[A-Z][a-z]+)'
        ]
        
        for pattern in author_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                return matches[0]
        
        return None
    
    def _determine_content_type(self, text: str) -> str:
        """Determine the type of content."""
        text_lower = text.lower()
        
        # Check for specific content indicators
        if any(word in text_lower for word in ['recipe', 'ingredients', 'cooking', 'bake']):
            return 'cookbook'
        elif any(word in text_lower for word in ['chapter', 'section', 'page']):
            return 'book'
        elif any(word in text_lower for word in ['manual', 'instruction', 'guide']):
            return 'manual'
        elif any(word in text_lower for word in ['research', 'study', 'analysis']):
            return 'research'
        else:
            return 'document'
    
    def _detect_structure(self, text: str) -> TextStructure:
        """Detect text structure (chapters, sections, headings)."""
        structure = TextStructure()
        lines = text.split('\n')
        
        chapters = []
        sections = []
        headings = []
        
        for i, line in enumerate(lines):
            line = line.strip()
            
            # Detect chapters
            if self.detect_chapters:
                for pattern in self.chapter_patterns:
                    if re.match(pattern, line, re.IGNORECASE):
                        chapters.append({
                            'line_number': i + 1,
                            'text': line,
                            'level': 1
                        })
                        break
            
            # Detect sections
            if self.detect_sections:
                if re.match(r'^\s*\d+\.\d+\s+[A-Z]', line):
                    sections.append({
                        'line_number': i + 1,
                        'text': line,
                        'level': 2
                    })
            
            # Detect headings
            if self.detect_headings:
                for pattern in self.heading_patterns:
                    if re.match(pattern, line, re.IGNORECASE):
                        headings.append({
                            'line_number': i + 1,
                            'text': line,
                            'level': 3
                        })
                        break
        
        structure.chapters = chapters
        structure.sections = sections
        structure.headings = headings
        
        return structure
    
    def _categorize_content(self, text: str) -> Dict[str, float]:
        """Categorize content based on keywords."""
        text_lower = text.lower()
        categories = {}
        
        for category, keywords in self.category_keywords.items():
            score = 0
            total_keywords = len(keywords)
            
            for keyword in keywords:
                # Use word boundaries for better matching
                if re.search(r'\b' + re.escape(keyword) + r'\b', text_lower):
                    score += 1
            
            if score > 0:
                confidence = score / total_keywords
                if confidence >= self.confidence_threshold:
                    categories[category] = confidence
        
        return categories
    
    def _generate_statistics(self, text: str, metadata: DocumentMetadata, 
                           structure: TextStructure, categories: Dict) -> Dict:
        """Generate processing statistics."""
        stats = {
            'text_length': len(text),
            'word_count': len(text.split()),
            'line_count': len(text.split('\n')),
            'paragraph_count': len(text.split('\n\n')),
            'chapter_count': len(structure.chapters) if structure else 0,
            'section_count': len(structure.sections) if structure else 0,
            'heading_count': len(structure.headings) if structure else 0,
            'category_count': len(categories) if categories else 0,
            'has_metadata': metadata is not None and any([
                metadata.title, metadata.author, metadata.isbn, 
                metadata.publication_date
            ]),
            'processing_timestamp': datetime.now().isoformat()
        }
        
        return stats
    
    def save_processed_text(self, processed_data: Dict, output_path: Path):
        """Save processed text and metadata to files."""
        
        # Save cleaned text
        text_path = output_path.with_suffix('.txt')
        with open(text_path, 'w', encoding='utf-8') as f:
            f.write(processed_data['cleaned_text'])
        
        # Save metadata and structure
        metadata_path = output_path.with_suffix('.json')
        metadata_data = {
            'metadata': asdict(processed_data['metadata']) if processed_data['metadata'] else None,
            'structure': asdict(processed_data['structure']) if processed_data['structure'] else None,
            'categories': processed_data['categories'],
            'statistics': processed_data['statistics'],
            'processing_info': processed_data['processing_info']
        }
        
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved processed text to {text_path}")
        logger.info(f"Saved metadata to {metadata_path}")
        
        return text_path, metadata_path

