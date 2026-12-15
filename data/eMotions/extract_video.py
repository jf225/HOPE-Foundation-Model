# File that takes the 138 parquet files storing the eMotions dataset on huggingface (which the user should save to data_raw/files) and extracts every
# video, along with its audio and individual frames. The audio and individual frames will then be passed into 
# their respective models to create the feature representations of the videos. Run with 'python extract_video.py'
import os
import io
import pandas as pd
import numpy as np

import argparse
import sys
import subprocess

media_col = "video_data"
output_dir = "data_raw/video"



# # This chunk of code takes the 138 parquet files storing the video data (downloaded from
# # https://huggingface.co/datasets/Conna/eMotions/tree/main/data) are writes out their videos
# # into their own files.
for i in range(1, 138):
    df = pd.read_parquet(f"data_raw/files/eMotions_chunk_{i:03d}.parquet")
    for idx, row in df.iterrows():
        cell = row[media_col]
        if isinstance(cell, bytes):
            raw_bytes = cell
            filename = row["file_name"]
        else:
            print("Fuck :(")
            continue
        out_path = os.path.join(output_dir, filename)
        with open(out_path, "wb") as f:
            f.write(raw_bytes)
    print("check")

# # Chuck of code extracts the audio for each video using
# # (ffmpeg -i "data_raw/video/file_name.mp4" "data_raw/audio/file_name.mp3") and saves it into the audio directory.
def audio_process(dir_path, dst_dir_path):

    src_class_path = dir_path
    if not os.path.isdir(src_class_path):
        return

    dst_class_path = dst_dir_path
    if not os.path.exists(dst_class_path):
        os.makedirs(dst_class_path)

    for file_name in os.listdir(src_class_path):

        name, ext       = os.path.splitext(file_name)
        music_file_name = name + '.mp3'
        video_file_path = os.path.join(src_class_path, file_name)
        music_file_path = os.path.join(dst_class_path, music_file_name)

        cmd = 'ffmpeg -i \"{}\" \"{}\"'.format(video_file_path, music_file_path)
        print(cmd)
        subprocess.call(cmd, shell=True)
        print('\n')
        
        
audio_process("data_raw/video", "data_raw/audio")


# Chuck of code extracts the individual frames for each video using 
# (ffmpeg -i "data_raw/video/file_name.mp4" -vf scale=-1:240 "data_raw/frames/file_name.mp4/%06d.jpg")
# and saves the list of them into their own directory in the frames directory.
def frames_process(dir_path, dst_dir_path):

    class_path = dir_path
    if not os.path.isdir(class_path):
        return

    dst_class_path = dst_dir_path
    if not os.path.exists(dst_dir_path):
        os.mkdir(dst_class_path)


    for file_name in os.listdir(class_path):

        name, ext          = os.path.splitext(file_name)
        dst_directory_path = os.path.join(dst_class_path, name)
        video_file_path    = os.path.join(class_path, file_name)

        try:
            if os.path.exists(dst_directory_path):
                if not os.path.exists(os.path.join(dst_directory_path, '000001.jpg')):
                    subprocess.call('rm -r \"{}\"'.format(dst_directory_path), shell=True)
                    print('remove {}'.format(dst_directory_path))
                    os.makedirs(dst_directory_path)
                else:
                    continue
            else:
                os.mkdir(dst_directory_path)

        except:
            print(dst_directory_path)
            continue

        cmd = 'ffmpeg -i \"{}\" -vf scale=-1:240 \"{}/%06d.jpg\"'.format(video_file_path, dst_directory_path)
        print(cmd)
        subprocess.call(cmd, shell=True)
        print('\n')

frames_process("data_raw/video", "data_raw/frames")