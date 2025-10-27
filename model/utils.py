from matplotlib import pyplot as plt
import numpy as np
import torch
from scipy.signal import stft

def plot_34_line(data):
    # print(len(data))
    fig, axs = plt.subplots(3, 4, figsize=(16, 10))
    for i, ax in enumerate(axs.flatten()):
        # print(i*int(len(data)/12))
        ax.plot(data[i*int(len(data)/12)])
        ax.title.set_text(f"{i*int(len(data)/12)}")
    plt.show()

def plot_45_line(data):
    # print(len(data))
    fig, axs = plt.subplots(5, 4, figsize=(20, 16))
    for i, ax in enumerate(axs.flatten()):
        # print(i*int(len(data)/20))
        ax.plot(data[i*int(len(data)/20)])
        ax.title.set_text(f"{i*int(len(data)/20)}")
    plt.show()

def plot_34_img(data):
    # print(len(data))
    fig, axs = plt.subplots(3, 4, figsize=(16, 10))
    for i, ax in enumerate(axs.flatten()):
        # print(i*int(len(data)/12))
        ax.imshow(data[i*int(len(data)/12)])
        ax.title.set_text(f"{i*int(len(data)/12)}")
    plt.show()

def plot_45_img(data):
    # print(len(data))
    fig, axs = plt.subplots(5, 4, figsize=(20, 16))
    for i, ax in enumerate(axs.flatten()):
        # print(i*int(len(data)/20))
        ax.imshow(data[i*int(len(data)/20)])
        ax.title.set_text(f"{i*int(len(data)/20)}")
    plt.show()

def rgb2yuv(tensor):
    # Conversion matrix from RGB to YUV
    matrix = torch.tensor([[0.299, 0.587, 0.114], 
                           [-0.14713, -0.28886, 0.436],
                           [0.615, -0.51499, -0.10001]])
    yuv_frame = torch.tensordot(tensor, matrix, dims=([2], [0]))
    yuv_frame = yuv_frame.permute(0, 1, 4, 2, 3)
    return yuv_frame

def align_face(frame, face_landmarks):
    # Placeholder for face alignment
    # In practice, you need to detect landmarks and apply a transformation
    return frame  # Replace with actual alignment code

def divide_into_blocks(tensor, num_blocks=4):
    B, T, C, H, W = tensor.shape
    print(f"B: {B}, T: {T}, C: {C}, H: {H}, W: {W}")
    block_size_h = H // int(num_blocks**0.5)
    block_size_w = W // int(num_blocks**0.5)
    print(f"block_size_h: {block_size_h}, block_size_w: {block_size_w}")
    blocks = tensor.unfold(3, block_size_h, block_size_h).unfold(4, block_size_w, block_size_w)
    return blocks.contiguous().view(B, T, C, -1, block_size_h, block_size_w)

def average_pooling(blocks, dim=None):
    return blocks.mean(dim=dim)


    