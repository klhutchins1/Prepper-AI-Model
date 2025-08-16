# Document extractors package

try:
    from .base_extractor import BaseExtractor
    from .pdf_extractor import PDFExtractor
    from .epub_extractor import EPUBExtractor
    from .marker_extractor import MarkerExtractor
    from .ocr_pdf_extractor import OCRPDFExtractor
except ImportError:
    # Fallback for direct execution
    from base_extractor import BaseExtractor
    from pdf_extractor import PDFExtractor
    from epub_extractor import EPUBExtractor
    from marker_extractor import MarkerExtractor
    from ocr_pdf_extractor import OCRPDFExtractor

__all__ = [
    'BaseExtractor',
    'PDFExtractor', 
    'EPUBExtractor',
    'MarkerExtractor',
    'OCRPDFExtractor'
]

