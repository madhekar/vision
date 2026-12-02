import os
import time
import subprocess
import shlex
import pandas as pd
from PIL import Image
import codecs
import pyiqa
import torch
from tqdm import tqdm
from torchvision.transforms import ToTensor
from utils.config_util import config
from utils.util import model_util as mu
from utils.util import statusmsg_util as sm
from utils.util import storage_stat as ss
from utils.util import location_util as lu
#from utils.filter_util import filter_inferance as fi
from utils.filter_util import filter_torch_inference as fti

from ast import literal_eval
import asyncio
import multiprocessing as mp
from multiprocessing import Pool
#import aiofiles
#import aiomultiprocess as aiomp
#from aiomultiprocess import Pool
from functools import partial
import streamlit as st

"""

In the context of the pyiqa library, the NIQE (Naturalness Image Quality Evaluator) metric typically outputs a score ranging from 0 to 100, 
where lower values indicate better perceptual quality.Because NIQE is a "completely blind" no-reference metric, there is no single universal 
"pass/fail" threshold. Instead, thresholds are context-dependent and often determined empirically for specific tasks:Common Threshold InterpretationsBest 
Possible Quality: A score of 0 represents the best possible theoretical quality.High Quality Filtering: 
Some research implementations use a threshold of <30 for dataset filtering (e.g., in super-resolution workflows) to exclude images with high 
blockiness or artifacts.Relative Comparison: Because scores are not absolute indicators of human preference across all datasets, they are best used to 
compare images within the same distribution or task (e.g., comparing different denoising algorithms).Implementation in pyiqaYou can use the pyiqa toolbox 
Read the Docs to calculate NIQE scores and apply your own thresholds as follows:pythonimport pyiqa
import torch

# Load the NIQE metric
metric = pyiqa.create_metric('niqe', device=torch.device('cuda'))

# Calculate score for an image (lower is better)
score = metric('path/to/image.jpg')

# Example threshold-based logic
THRESHOLD = 30.0
if score < THRESHOLD:
    print("Image passes quality check")
else:
    print("Image quality is below threshold")
Use code with caution.Key ConsiderationsPatch Size: PyIQA's implementation defaults to a patch size of 96x96, 
though values between 32 and 160 generally remain stable.Sensitivity: NIQE is highly sensitive to noise and blur, making it effective for identifying 
"unnatural" artifacts but potentially inconsistent when comparing images with different types of stylistic distortions

madhekar@madhekar-UM690:~/work/vision/research/code/test/multipage_app$ inxi -G
Graphics:
  Device-1: AMD Rembrandt driver: amdgpu v: kernel
  Display: x11 server: X.Org v: 1.21.1.4 driver: X: loaded: amdgpu,ati
    unloaded: fbdev,modesetting,vesa gpu: amdgpu resolution: 3840x2160~30Hz
  OpenGL:
    renderer: REMBRANDT (rembrandt LLVM 15.0.7 DRM 3.42 5.15.0-144-generic)
    v: 4.6 Mesa 23.2.1-1ubuntu3.1~22.04.3

     pip3 install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/rocm6.4/
"""

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
transform = ToTensor()

@st.cache_resource
def create_metric():
    print(pyiqa.list_models())
    iqa_metric = pyiqa.create_metric("niqe", device=device)
    return iqa_metric

iqa_metric = create_metric()

"""
    Writes user comments from a DataFrame to image files using exiftool in batch mode.
    Args: df (pd.DataFrame): DataFrame with 'filepath' and 'comment' columns.

    comment_string = "This is my comment."
# The first 8 bytes specify the character code (ASCII here)
user_comment_bytes = b'ASCII\x00\x00\x00' + comment_string.encode('ascii')
exif_dict['Exif'][37510] = user_comment_bytes
"""
# def batch_byte_write_comment(dl):
#     for row in dl:
#         try:
#           lu.setImgMetadata(row['img'],"",row['type'],"")
#         except Exception as e:
#             print(f"Exception in updating exif metadata in : {row['img']} - {e}")
#             sm.add_messages(
#                 "quality",
#                 f"e| Exception in updating exif metadata in : {row['img']} - {e}",
#             )    

def b_write_comment(dl):

    print(f'dl--- {dl}')
    for row in dl:
        try:
            im = Image.open(row["img"])
            e_data = im.getexif()
            im_type = b'ASCII\x00\x00\x00' + row['type'].encode('utf-8')
            #print(f'im_type: {im_type}')
            e_data[0x9286] = im_type
            im.save(row["img"], exif=e_data)
        except Exception as e:
            print(f"Exception in updating exif metadata in : {row['img']} - {e}")
            sm.add_messages("quality",f"e| Exception in updating exif metadata in : {row['img']} - {e}")
      
def is_valid_size_and_score(args, img):
      threshold, size_lmt, width_lmt, height_lmt = args
      try:  
        if img is not None:
            im = Image.open(img).convert("RGB")

            h, w = im.size

            if w < width_lmt or h < height_lmt or os.path.getsize(img) < size_lmt:
                sm.add_messages('quality', f"w| file: {img} does not qualify min width x height: {width_lmt} x {height_lmt} limits - actual dimentions: {h} x {w}")
                return img
            
            im_tensor = transform(im).unsqueeze(0).to(device)
            score = iqa_metric(im_tensor)
            f_score = score.item()

            print(f'{img} :: {h}:{w} :: {f_score} :: {threshold}')

            res = img if f_score > threshold else ""  # lower is better
            return res
        else:
            sm.add_messages('quality', f'e| unable to load null or low quality image at {img}')
      except Exception as e:
                sm.add_messages("quality", f"e| exception, {e} occurred while opening the image: {os.path.join(img[0], img[1])}")
      return ""    

fm, pp, cm, device = fti.load_filter_model()

'''
  infer the image type people, scenic & document
'''
def prep_img_infer(img):
    #print(f'here -> {img}')

    img_obj = Image.open(img).convert("RGB") # codecs.open(img, 'r', encoding='utf-8').convert('RGB')
    input_tensor = pp(img_obj)
    #print(input_tensor)

    input_batch = input_tensor.unsqueeze(0)
    input_batch = input_batch.to(device)

    out = fm(input_batch)

    probs = torch.nn.functional.softmax(out[0], dim=0)
    top_prob, top_catid = torch.topk(probs, 1)

    #print(f"class {top_catid}, prob: {top_prob.item()}")
    return cm[top_catid.item()]

'''
  determine to persist or remove image types in search
'''
def is_valid_file_type(filter_types, img):
    ret_img=""
    store_type = ""
    try:
        img_type = prep_img_infer(img)

        #print(f"--> {img_type} filter types {filter_types}")

        if img_type in filter_types:
          ret_img =  img   
        else:
          store_type = img + "::" + img_type

    except Exception as e:
        print(f"exception in prep_img_infer: {e}")
        sm.add_messages('quality',f"e| exception in prep_img_infer: {e}")
    #print(f'***{filter_types} key {img_type} {img} {ret_img}')    
    return (ret_img, store_type)    

"""
Archive quality images
"""
def archive_images(image_path, archive_path, quality_filter_img_list):                
    if len(quality_filter_img_list) != 0:
        space_saved = 0
        image_cnt =0 
        for quality in tqdm(quality_filter_img_list, total=len(quality_filter_img_list), desc='quality filter files'):
                space_saved += os.path.getsize(os.path.join(quality))
                image_cnt += 1
                #uuid_path = mu.create_uuid_from_string(quality[0]) 
                uuid_path = mu.extract_subpath(image_path, os.path.dirname(quality))
                print(uuid_path)
                if not os.path.exists(os.path.join(archive_path, uuid_path)):
                    os.makedirs(os.path.join(archive_path, uuid_path))
                os.rename( quality, os.path.join(archive_path, uuid_path, os.path.basename(quality)))
                print(f"{quality} Moved Successfully!")
                sm.add_messages("quality", f"s| file {quality} moved successfully.")

        print(f"\n\n saved {round(space_saved / 1000000)} mb of Space, {image_cnt} images archived.")
        sm.add_messages("quality",f"s| saved {round(space_saved / 1000000)} mb of Space, {image_cnt} images archived.")

        ss.remove_empty_files_and_folders(image_path)
    else:
        print("no quality or filtered images Found.:)")
        sm.add_messages("quality", "s| no quality or filtered images Found.")


def iq_work_flow(image_dir_path, archive_path, threshold,image_size_limit, image_width_limit, image_height_limit,chunk_size, filter_list):
    #print(f"%%% {filter_list}")
    str_filter = ' '.join(filter_list)
    nfiles = len(mu.getFiles(image_dir_path))
    #print(f'---> nfiles: {nfiles}')
    img_iterator = mu.getRecursive(image_dir_path,  chunk_size)
    result = []
    with tqdm(total=nfiles, desc='detecting poor quality files', unit='items', unit_scale=True) as pbar:
        #async with Pool(processes=chunk_size) as pool:
            for il in img_iterator:
                  if len(il) > 0:
                    fres = list(map(partial(is_valid_file_type, str_filter), il))
                    #print("***", fres)
                    
                    rfes, sfes = [], []
                    for e in fres:
                        #if e[0]:
                        rfes.append(e[0])
                        if not e[0]:
                            sfes.append({'img': e[1].split("::")[0], 'type': e[1].split("::")[1]})    
                            # update image types using exif api        
                            b_write_comment(sfes)
 
                    qres = list(map(partial(is_valid_size_and_score, [threshold, image_size_limit, image_width_limit, image_height_limit]),il))
                    #print(f"*-* {qres}") 
                    #print(f'filter {rfes}:{sfes} quality {qres}')

                    for fr, qr in zip(rfes, qres):
                      print(f"***check final result: {fr} --- {qr}")  
                      comr = fr or qr or ""
                      if comr != "":
                        result.append(comr)

                    #print(f'combined (quality & filtered): {res} len of batch: {len(il)}')
                    pbar.update(len(il))
        #pool.close()
        #pool.join()
    print("Result ===>",result)
    archive_images( image_dir_path, archive_path, result)
    ss.remove_empty_files_and_folders(image_dir_path)

def execute(source_name, filter_list, retro_quality):
    result = "success"
    try:
        print(filter_list)
        #mp.set_start_method("fork")
        #mp.freeze_support()
        (input_image_path, 
         input_video_path, 
         archive_quality_path, 
         image_quality_threshold, 
         image_size_limit, 
         image_width_limit, 
         image_height_limit) = config.image_quality_config_load(retro_quality)

        input_image_path_updated = os.path.join(input_image_path, source_name)
        input_video_path_updated = os.path.join(input_video_path, source_name)
        arc_folder_name = mu.get_foldername_by_datetime()     
        archive_quality_path = os.path.join(archive_quality_path, source_name, arc_folder_name)

        chunk_size = int(mp.cpu_count())
        # queue_count = chunk_size

        # sm.add_messages("quality", f"s| number of parallel processes {chunk_size}")

        start = time.time()
        try:
            iq_work_flow(
                input_image_path_updated,
                archive_quality_path,
                image_quality_threshold,
                image_size_limit, 
                image_width_limit, 
                image_height_limit,
                chunk_size,
                filter_list
            )
        except Exception as e:
            sm.add_messages("quality", f'e| exception: {e} occurred in quality execute function') 

        processing_duration = int(time.time() - start)
        print(f"processing duration: {processing_duration} seconds")
        sm.add_messages("quality", f"s| processing duration: {processing_duration} seconds")

        ss.remove_empty_files_and_folders(input_image_path_updated)

    except Exception as e:
        sm.add_messages("quality", f"e| Exception occurred {e}")
        result = "failed"
    return result 

    

if __name__ == "__main__":
    execute(source_name="madhekar")

