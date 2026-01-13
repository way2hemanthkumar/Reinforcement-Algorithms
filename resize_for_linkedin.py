"""
Resize plot images to LinkedIn Story format (1080 x 1920 pixels)
"""
from PIL import Image
import os

def resize_for_linkedin_story(input_path, output_path, target_size=(1920, 1080)):
    """
    Resize image to LinkedIn Post dimensions with padding to maintain aspect ratio
    
    Args:
        input_path: Path to input image
        output_path: Path to save resized image
        target_size: Target dimensions (width, height)
    """
    # Open the image
    img = Image.open(input_path)
    
    # Get original dimensions
    original_width, original_height = img.size
    target_width, target_height = target_size
    
    print(f"\nProcessing: {os.path.basename(input_path)}")
    print(f"  Original size: {original_width} x {original_height}")
    
    # Calculate aspect ratios
    original_aspect = original_width / original_height
    target_aspect = target_width / target_height
    
    # Calculate new size maintaining aspect ratio
    if original_aspect > target_aspect:
        # Image is wider - fit to width
        new_width = target_width
        new_height = int(target_width / original_aspect)
    else:
        # Image is taller - fit to height
        new_height = target_height
        new_width = int(target_height * original_aspect)
    
    # Resize image
    img_resized = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    # Create new image with target size and white background
    new_img = Image.new('RGB', target_size, (255, 255, 255))
    
    # Paste resized image centered
    paste_x = (target_width - new_width) // 2
    paste_y = (target_height - new_height) // 2
    new_img.paste(img_resized, (paste_x, paste_y))
    
    # Save
    new_img.save(output_path, quality=95, optimize=True)
    print(f"  Saved to: {output_path}")
    print(f"  New size: {target_width} x {target_height}")


def main():
    """Resize all plot images for LinkedIn Stories"""
    
    # Input and output directories
    input_dir = "data/plots"
    output_dir = "data/plots/linkedin_stories"
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # List of plot files
    plot_files = [
        "cumulative_returns.png",
        "strategy_selection.png",
        "q_values_evolution.png",
        "returns_distribution.png",
        "rolling_performance.png"
    ]
    
    print("=" * 70)
    print("RESIZING IMAGES FOR LINKEDIN POSTS (1920 x 1080)")
    print("=" * 70)
    
    # Process each file
    for filename in plot_files:
        input_path = os.path.join(input_dir, filename)
        output_filename = filename.replace('.png', '_linkedin.png')
        output_path = os.path.join(output_dir, output_filename)
        
        if os.path.exists(input_path):
            try:
                resize_for_linkedin_story(input_path, output_path)
            except Exception as e:
                print(f"  ERROR: {e}")
        else:
            print(f"\nSkipping: {filename} (not found)")
    
    print("\n" + "=" * 70)
    print("COMPLETE!")
    print(f"LinkedIn Post images saved to: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
