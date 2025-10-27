
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torch_dct as dct
import torchaudio
from loguru import logger

import math

class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        
        logger.debug(f"[Bottleneck] {x.shape}")

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        logger.debug(f"[Bottleneck.Conv1] {out.shape}")

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        logger.debug(f"[Bottleneck.Conv2] {out.shape}")

        out = self.conv3(out)
        out = self.bn3(out)
        logger.debug(f"[Bottleneck.Conv3] {out.shape}")

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)
        return out


class CardioAudio(nn.Module):
    def __init__(self, num_classes=520, 
                 block=Bottleneck, layers=[3, 4, 6, 3], 
                 in_planes=[32, 64, 128, 256],  
                 dropout=0.5,
                 fs=8000, n_mels=64, n_fft=512, hop_length=256,
                 encoder_only=True,):
        super().__init__()
        self.encoder_only = encoder_only
        self.in_planes = in_planes.copy()
        
        self.fs = fs
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        
        self.conv1 = nn.Conv2d(1, self.in_planes[0], kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_planes[0])
        self.relu = nn.ReLU(inplace=True)
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = self._make_layer(block, in_planes[0], layers[0])
        self.layer2 = self._make_layer(block, in_planes[1], layers[1], stride=2)
        self.layer3 = self._make_layer(block, in_planes[2], layers[2], stride=2)
        self.layer4 = self._make_layer(block, in_planes[3], layers[3], stride=2)
        
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.fc = nn.Linear(self.in_planes[-1] * block.expansion, num_classes)
        
        self.to_mel = torchaudio.transforms.MelSpectrogram(sample_rate=fs, n_mels=n_mels, n_fft=n_fft)
        
        self.linear_1 = nn.Linear(1024, 8192)
        self.linear_2 = nn.Linear(8192, 21600)
        
    @property
    def out(self):
        return 180
    
    
    @staticmethod
    def make_mel_spectrum(audio, fs, n_mels=64, n_fft=512, hop_length=256,):
        mel = torchaudio.transforms.MelSpectrogram(sample_rate=fs, n_mels=n_mels, n_fft=n_fft)
        return mel(audio)
        
        

    def _make_layer(self, block, planes, blocks, stride=1, use_dtf=True):
        downsample = None
        if stride != 1 or self.in_planes[0] != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_planes[0], planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion)
            )
        
        layers = []
        layers.append(block(self.in_planes[0], planes, stride, downsample, ))
        self.in_planes[0] = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_planes[0], planes,))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        B, C, T = x.shape
        logger.debug(f"[Input] {x.shape}")
        x = self.to_mel(x)
        logger.debug(f"[MelSpectrogram] {x.shape}")
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.max_pool(x)
        logger.debug(f"[Conv1] {x.shape}")
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        logger.debug(f"[Layer4] {x.shape}")
        
        
        x = x.mean(dim=[2, 3])
        x = x.view(B, -1)
        logger.debug(f"[View] {x.shape}")
        
        if self.encoder_only:
            x = self.linear_1(x)
            x = self.linear_2(x)
            x = x.view(B, 120, 180)
        
        else:
            x = self.adaptive_pool(x)
            x = x.view(x.size(0), -1)
            x = self.fc(x)
            
        return x


        

if __name__ == "__main__":
    data_in = torch.randn(4, 1, 32000)
    data_fps = 8000
    model = CardioAudio(num_classes=520, encoder_only=True)
    out = model(data_in)
    # sincnet = SincNet(input_dim=data_in.shape[2], fs=data_fps)
    # out = sincnet(data_in)
    print(out.shape)
    from torchinfo import summary
    # summary(sincnet, input_data=data_in, depth=4)
    summary(model, input_data=data_in, depth=4)