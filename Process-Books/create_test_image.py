#!/usr/bin/env python3
"""
Create a simple test image for OCR testing.
"""

from PIL import Image, ImageDraw, ImageFont
import os

def create_test_image():
    """Create a simple test image with text."""
    
    # Create output directory if it doesn't exist
    os.makedirs("data/raw", exist_ok=True)
    
    # Create a white image
    width, height = 800, 200
    image = Image.new('RGB', (width, height), color='white')
    draw = ImageDraw.Draw(image)
    
    # Add text
    text = "Hello World! This is a test for OCR processing."
    
    # Try to use a default font
    try:
        # Try to use a system font
        font = ImageFont.truetype("arial.ttf", 24)
    except:
        try:
            # Fallback to default font
            font = ImageFont.load_default()
        except:
            # Use basic font
            font = None
    
    # Calculate text position (center)
    if font:
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
    else:
        text_width = len(text) * 10
        text_height = 20
    
    x = (width - text_width) // 2
    y = (height - text_height) // 2
    
    # Draw text
    draw.text((x, y), text, fill='black', font=font)
    
    # Save image
    output_path = "data/raw/test.png"
    image.save(output_path)
    print(f"✅ Test image created: {output_path}")
    
    return output_path

if __name__ == "__main__":
    create_test_image()



