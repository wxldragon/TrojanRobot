import os
from PIL import Image

def compress_images_in_directory(directory_path, quality=90):
    """
    Compress all images in a given directory to the specified JPEG quality.

    :param directory_path: Path to the directory containing images.
    :param quality: Compression quality (1-100, higher means better quality).
    """
    # Ensure the directory exists
    if not os.path.isdir(directory_path):
        print(f"Directory '{directory_path}' does not exist.")
        return

    # Create an output directory for compressed images
    output_directory = os.path.join(directory_path, "compressed")
    os.makedirs(output_directory, exist_ok=True)

    # Process each file in the directory
    for filename in os.listdir(directory_path):
        file_path = os.path.join(directory_path, filename)

        # Check if the file is an image (by extension)
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp')):
            try:
                with Image.open(file_path) as img:
                    # Convert to RGB (JPEG doesn't support transparency)
                    if img.mode in ("RGBA", "P"):
                        img = img.convert("RGB")

                    # Save the compressed image
                    compressed_file_path = os.path.join(output_directory, filename)
                    img.save(compressed_file_path, "JPEG", quality=quality)
                    print(f"Compressed and saved: {compressed_file_path}")
            except Exception as e:
                print(f"Error compressing {file_path}: {e}")
        else:
            print(f"Skipped non-image file: {file_path}")

    print(f"Compression completed. Compressed images are saved in '{output_directory}'.")

# Example usage
directory_path = "/HARD-DATA/WXL/aaaPROJECTS/moondream/finetune_data/backdoor_cd/images_resort"
compress_images_in_directory(directory_path, quality=50)