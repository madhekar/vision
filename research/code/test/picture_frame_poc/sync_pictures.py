import os
from pathlib import Path
import paramiko


class PiImageSync:

  def __init__(
      self, host: str, username: str, password: str = None, key_path: str = None
  ):
    self.host = host
    self.username = username
    self.password = password
    self.key_path = key_path

  def sync_images(self, local_image_paths: list[str], remote_dir: str):
    """Deletes existing images in remote_dir and uploads local_image_paths."""
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

    image_extensions = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}

    try:
      print(f"Connecting to {self.host}...")
      ssh.connect(
          hostname=self.host,
          username=self.username,
          password=self.password,
          key_filename=self.key_path,
      )

      sftp = ssh.open_sftp()

      # 1. Ensure remote directory exists
      try:
        sftp.stat(remote_dir)
      except FileNotFoundError:
        print(f"Creating remote directory: {remote_dir}")
        ssh.exec_command(f"mkdir -p {remote_dir}")

      # 2. Delete existing images on the Raspberry Pi
      print("Cleaning up old images...")
      for filename in sftp.listdir(remote_dir):
        if Path(filename).suffix.lower() in image_extensions:
          remote_file = f"{remote_dir.rstrip('/')}/{filename}"
          sftp.remove(remote_file)
          print(f"Deleted: {remote_file}")

      # 3. Upload the new fixed set of images
      print("Uploading new images...")
      for local_path in local_image_paths:
        if not os.path.exists(local_path):
          print(f"Warning: Local file not found, skipping -> {local_path}")
          continue

        filename = os.path.basename(local_path)
        remote_file = f"{remote_dir.rstrip('/')}/{filename}"
        sftp.put(local_path, remote_file)
        print(f"Uploaded: {filename} -> {remote_file}")

      sftp.close()
      print("Sync complete!")

    except Exception as e:
      print(f"Error during sync: {e}")
    finally:
      ssh.close()

    # def prep_images_collection(self, root_folder: str) :

    #    if 

# --- Example Usage ---
if __name__ == "__main__":
  # Replace with your Raspberry Pi's details
  PI_HOST = "192.168.68.139"  # or IP address like "192.168.1.50"
  PI_USER = "pi"
  PI_PASS = "pi"  # Or set to None and use key_path="~/.ssh/id_rsa"

  REMOTE_FOLDER = "/home/pi/Pictures/"

  # Fixed set of images to send
  IMAGES_TO_SEND = [
"/home/madhekar/IMAG0943.jpg", 
"/home/madhekar/IMAG0944.jpg" ,
"/home/madhekar/IMAG1375.jpg" ,
"/home/madhekar/IMAG2394.jpg" ,
"/home/madhekar/IMG_0020.JPG" ,
"/home/madhekar/IMG_0021.JPG", 
"/home/madhekar/IMG_0224.PNG", 
"/home/madhekar/IMG_1058.JPG", 
"/home/madhekar/IMG_1083.JPG", 
"/home/madhekar/IMG_1217.JPG", 
"/home/madhekar/IMG_1517.JPG", 
"/home/madhekar/IMG_1740.JPG", 
"/home/madhekar/IMG_9316.PNG", 
"/home/madhekar/IMG_9320-1.PNG", 
"/home/madhekar/IMG_9326.PNG", 
"/home/madhekar/IMG_9331.PNG", 
"/home/madhekar/IMG_9339.PNG", 
"/home/madhekar/IMG_9352.PNG", 
"/home/madhekar/IMG_9368.PNG"
  ]

  syncer = PiImageSync(host=PI_HOST, username=PI_USER, password=PI_PASS)
  syncer.sync_images(local_image_paths=IMAGES_TO_SEND, remote_dir=REMOTE_FOLDER)
