import os
import sys
# Add the parent directory to sys.path
sys.path.insert(0, os.path.abspath('..'))
import pickle

from datetime import datetime
import subprocess
import itertools
import random

import numpy as np
import pandas as pd
import cv2 as cv

from loguru import logger
import rich as rc
from rich import print

from dataloader import utils as loader_utils

import os.path as osp
import argparse
import shutil

ava_idx = [28, 32, 33, 34, 35, 36, 37, 38, 39, 40, 44, 45, 46]





def rename_webm(webm_f, target_ext = ".mp4"):    
    assert webm_f.endswith(".webm")
    webm_n = webm_f.split(".")[0]
    webm_parts = webm_n.split("_")
    idx = webm_f.split("_")[0]
    new_webm_n = "_".join(webm_parts[1:]) + "_" + idx + target_ext
    return new_webm_n

def convert_webm_to_mp4(webm_p, mp4_p):
    assert webm_p.endswith(".webm")
    assert mp4_p.endswith(".mp4")
    assert os.path.exists(webm_p)
    if os.path.exists(mp4_p):
        return
    
    command = f"ffmpeg -i {webm_p} -c:v copy {mp4_p}"
    try:
        subprocess.run(command, check=True, shell=True)
        print(f"Conversion complete: {webm_p} -> {mp4_p}")

    except subprocess.CalledProcessError as e:
        print(f"Error during conversion: {e}")

def init_parser(parser: argparse.ArgumentParser):
    parser.add_argument("--mb_data_dir", type=str, default="../data/mb_data")
    parser.add_argument("--ground_truth_dir", type=str, default="../data/ground_truth")
    parser.add_argument("--output_dir", type=str, default="../data/data_gt")
    return parser

parser = argparse.ArgumentParser(description='Convert webm to mp4')
init_parser(parser)
args = parser.parse_args()
mb_data_dir = args.mb_data_dir
ground_truth_dir = args.ground_truth_dir
output_dir = args.output_dir

if not osp.exists(output_dir):
    os.makedirs(output_dir)
    

mb_data_files = os.listdir(mb_data_dir)



def retrieve_gt_folder(ground_truth_dir, ava_idx):
    return [fd for fd in os.listdir(ground_truth_dir) if os.path.isdir(os.path.join(ground_truth_dir, fd)) and 
                            any(fd.split("_")[0] == str(idx) for idx in ava_idx)]
gt_folders = retrieve_gt_folder(ground_truth_dir, ava_idx)
print(f"gt_folders: {gt_folders}")

target_files = []

for af in mb_data_files:
    ext = loader_utils.get_data_ext(af)
    af_n = af.split(".")[0]
    if ext == "webm":
        idx = af_n.split("_")[0]
        if int(idx) not in ava_idx:
            continue
        new_af_n = rename_webm(af)
        if new_af_n in target_files:
            continue
        new_af = osp.join(mb_data_dir, new_af_n)
        af = osp.join(mb_data_dir, af)
        convert_webm_to_mp4(af, new_af)
        target_files.append(new_af_n)
    elif ext == "mp4":
        idx = af_n.split("_")[-1]
        if int(idx) not in ava_idx:
            continue
        target_files.append(af)

    

print(f"target_files: {target_files}")


def retrieve_target_gt(gt_fd_p : str, target_idx: int, target_gt : str = "ecg"):
    assert target_gt in ["ecg", "hr"]
    assert os.path.isdir(gt_fd_p)
    gt_files = os.listdir(gt_fd_p)
    target_gt_f = [gtf for gtf in gt_files if gtf.split("_")[1] == str(target_gt) \
                                           and int(gtf.split("_")[0]) == int(target_idx)][0]
    return target_gt_f

for tf in target_files:
    tf_p = osp.join(mb_data_dir, tf)
    idx = tf.split(".")[0].split("_")[-1]
    device = tf.split("_")[0]
    new_folder_n = f"{idx}_{device}"
    new_folder_p = osp.join(output_dir, new_folder_n)
    if not osp.exists(new_folder_p):
        os.makedirs(new_folder_p)
    for gtf in gt_folders:
        gt_idx = gtf.split("_")[0]
        if gt_idx == str(idx):
            gt_folder_p = osp.join(ground_truth_dir, gtf)
            gt_f = retrieve_target_gt(gt_folder_p, idx, target_gt = "ecg")
            gt_f_p = osp.join(gt_folder_p, gt_f)
            new_gt_p = osp.join(new_folder_p, gt_f)
            shutil.copy(gt_f_p, new_gt_p)
            print(f"Copy {gt_f_p} to {new_gt_p}")
    new_tf_p = osp.join(new_folder_p, tf)
    shutil.copy(tf_p, new_tf_p)
    print(f"Copy {tf_p} to {new_tf_p}")


    







