#!/usr/bin/env python3
"""
Create a test PDF from the sample text file.
"""

from pathlib import Path
import sys

try:
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.units import inch
    print("✅ ReportLab imported successfully")
except ImportError:
    print("❌ ReportLab not available, installing...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "reportlab"])
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.units import inch

def create_test_pdf():
    """Create a test PDF from the sample text file."""
    
    # Read the sample text
    text_file = Path("data/raw/test_sample.txt")
    if not text_file.exists():
        print(f"❌ Text file not found: {text_file}")
        return False
    
    with open(text_file, 'r', encoding='utf-8') as f:
        text_content = f.read()
    
    # Create PDF
    pdf_file = Path("data/raw/test_sample.pdf")
    pdf_file.parent.mkdir(parents=True, exist_ok=True)
    
    c = canvas.Canvas(str(pdf_file), pagesize=letter)
    width, height = letter
    
    # Set font and size
    c.setFont("Helvetica", 12)
    
    # Split text into lines
    lines = text_content.split('\n')
    y_position = height - 1 * inch  # Start 1 inch from top
    
    for line in lines:
        if y_position < 1 * inch:  # If we're near the bottom, add a new page
            c.showPage()
            c.setFont("Helvetica", 12)
            y_position = height - 1 * inch
        
        # Draw the line
        c.drawString(1 * inch, y_position, line)
        y_position -= 0.2 * inch  # Move down for next line
    
    c.save()
    print(f"✅ Created test PDF: {pdf_file}")
    return True

if __name__ == "__main__":
    create_test_pdf()
