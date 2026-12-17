import subprocess

def add_custom_xmp_tag(image_path, tag_name, tag_value):
    """
    Adds a custom XMP tag to an image using ExifTool.

    Args:
        image_path (str): The path to the image file.
        tag_name (str): The name of the custom XMP tag (e.g., "MyCustomTag").
        tag_value (str): The value to assign to the custom tag.
    """
    # Construct the ExifTool command
    # -overwrite_original_in_place ensures the original file is modified directly
    # -XMP-dc:YourTagNamespace:TagName=Value is the format for XMP custom tags
    command = [
        "exiftool",
        "-config ./ExifTool_config.config",
        "-overwrite_original_in_place",
        f"-XMP-dc:{tag_name}={tag_value}",
        image_path
    ]

    try:
        # Execute the ExifTool command
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        print(f"Successfully added custom tag '{tag_name}' with value '{tag_value}' to '{image_path}'.")
        print("ExifTool Output:")
        print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"Error adding custom tag: {e}")
        print("ExifTool Error Output:")
        print(e.stderr)
    except FileNotFoundError:
        print("Error: ExifTool not found. Please ensure it is installed and in your system's PATH.")



def update_tags_value_for_pic_frames(image_path, tag_value):
    '''
    exiftool -overwrite_original \
    -IPTC:Caption-Abstract="Beach trip, August 2026" \
    -XMP-dc:Description="Beach trip, August 2026" \
    -EXIF:ImageDescription="Beach trip, August 2026" \
    photo.jpg
  
    '''

    command = [
    "exiftool",
    "-config ./ExifTool_config.config",
    "-overwrite_original_in_place",
    f"-IPTC:Caption-Abstract={tag_value}",
    f"-XMP-dc:Description={tag_value}",
    f"-EXIF:ImageDescription={tag_value}",
    image_path
    ]

    try:
        # Execute the ExifTool command
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        print(f"Successfully added with value '{tag_value}' to '{image_path}'.")
        print("ExifTool Output:")
        print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"Error adding custom tag: {e}")
        print("ExifTool Error Output:")
        print(e.stderr)
    except FileNotFoundError:
        print("Error: ExifTool not found. Please ensure it is installed and in your system's PATH.")