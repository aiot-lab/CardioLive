import os
import sys
# Add the parent directory to sys.path
sys.path.insert(0, os.path.abspath('..'))
from model.resnet_tdn_dtf import CardioVideo
from model.dtf import DTFBlock
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

# from calflops import calculate_flops



def conv3x3x3(in_planes, out_planes, stride=1):
    return nn.Conv3d(in_planes,
                     out_planes,
                     kernel_size=3,
                     stride=stride,
                     padding=1,
                     bias=False)


def conv1x1x1(in_planes, out_planes, stride=1):
    return nn.Conv3d(in_planes,
                     out_planes,
                     kernel_size=1,
                     stride=stride,
                     bias=False)

def conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class D2Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, num_segments, in_planes, planes, stride=1, downsample=None):
        super().__init__()

        self.conv1 = conv1x1(in_planes, planes)
        self.conv2 = conv3x3(planes, planes, stride)
        self.conv3 = conv1x1(planes, planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.relu(out)

        out = self.conv3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

class D2DTFBottleneck(nn.Module):
    expansion = 4

    def __init__(self, num_segments, in_planes, planes, stride=1, 
                 downsample=None, use_dtf=True):
        super().__init__()

        self.conv1 = conv1x1(in_planes, planes)
        self.conv2 = conv3x3(planes, planes, stride)
        self.conv3 = conv1x1(planes, planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        
        self.use_dtf = use_dtf
        self.dtf = DTFBlock(dim=planes, factor_G=16, clip_len=120, grid_size=3, d3=False)

    def forward(self, x):
        residual = x
        logger.debug(f"[D2DTFBottleneck] x.shape: {x.shape}")
        # B, _, T, _, _ = x.shape 

        out = self.conv1(x)
        out = self.relu(out)

        out = self.conv2(out)
        if self.use_dtf:
            out = self.dtf(out)
            logger.debug(f"[D2DTFBottleneck-dtf] out.shape: {out.shape}")
        # out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        # out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

class CardioVideo_V5(nn.Module):
    
    def __init__(self,
                num_segments, block, layers=[3, 4, 6, 3], 
                 in_planes=[64, 128, 256, 512],  
                 input_size=(224, 224, 3),
                 dropout=0.5,
                 use_dtf=True,
                 encoder_only=True,
                 ):
        super().__init__()
        self.in_planes = in_planes.copy()
        self.input_size = input_size
        self.mean, self.std = None, None
        self.num_segments = num_segments
        
        self.alpha = nn.Parameter(torch.tensor(0.5), requires_grad=True)
        self.beta = nn.Parameter(torch.tensor(0.5), requires_grad=True)
        
        in_channels = self.input_size[2]
        
        self.encoder_only = encoder_only
        
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.avg_pool1 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.max_pool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)
        # self.conv_block_1 = nn.Sequential(
        #     nn.Conv2d((num_segments-1)*3,64,kernel_size=7,stride=2,padding=3,bias=False),
        #     nn.BatchNorm2d(64),
        #     nn.ReLU(inplace=True))
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(12, in_planes[0], kernel_size=7,stride=2,padding=3,bias=False),
            nn.BatchNorm2d(in_planes[0]),
            nn.ReLU(inplace=True)
        )
        
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(3, in_planes[0], kernel_size=7,stride=2,padding=3,bias=False),
            nn.BatchNorm2d(in_planes[0]),
            nn.ReLU(inplace=True)
        )
        
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(in_planes[0], in_planes[0], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(in_planes[0]),
            nn.ReLU(inplace=True),
        )
        
        self.attention_fc = nn.Linear(64, 1)
        
        
    

        self.layer2 = self._make_layer(self.num_segments, block, in_planes[1], layers[1], stride=2, use_dtf=use_dtf)
        self.layer3 = self._make_layer(self.num_segments, block, in_planes[2], layers[2], stride=2, use_dtf=use_dtf)
        self.layer4 = self._make_layer(self.num_segments, block, in_planes[3], layers[3], stride=2, use_dtf=use_dtf)
        
        if (input_size[0], input_size[1]) == (224, 224):
            out_h, out_w = 7, 7
        elif (input_size[0], input_size[1]) == (72, 72):
            out_h, out_w = 3, 3
        else:
            raise NotImplementedError(f"Input size {input_size} not supported")
        out_c = self.in_planes[-1] * block.expansion
        self.out_c = out_c
        self.dropout = nn.Dropout(dropout)
        
        self.upsample1 = nn.Upsample(size=(60, 3, 3), mode='trilinear', align_corners=False)

        self.upsample2 = nn.Upsample(size=(120, 3, 3), mode='trilinear', align_corners=False)
        
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.gru = nn.GRU(input_size=in_planes[-1]*4, hidden_size=in_planes[-1], num_layers=2, batch_first=True, dropout=0.5)
        self.fc = nn.Linear(in_planes[-1], in_planes[-1] // 2)
        self.fc2 = nn.Linear(in_planes[-1] // 2, 1)

        
    
    def _make_layer(self, num_segments, block, planes, blocks, stride=1, use_dtf=True):
        downsample = None
        if stride != 1 or self.in_planes[0] != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_planes[0], planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                # nn.BatchNorm3d(planes * block.expansion)
            )
        
        layers = []

        layers.append(block(num_segments, self.in_planes[0], planes, stride, downsample, use_dtf=use_dtf))
        self.in_planes[0] = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(num_segments, self.in_planes[0], planes, use_dtf=use_dtf))
        return nn.Sequential(*layers)
    
    def features(self, x):
        B, T, C, H, W = x.shape
        assert T == self.num_segments, f"Expected {self.num_segments} segments, but got {T}"
        
        # Create different versions of the input tensor
        # x1: Concatenate the first frame twice and the rest of the frames except the last two
        x1 = torch.cat([x[:, :1, :, :, :], x[:, :1, :, :, :], x[:, :T-2, :, :, :]], 1)

        # x2: Concatenate the first frame and all frames except the last one
        x2 = torch.cat([x[:, :1, :, :, :], x[:, :T-1, :, :, :]], 1)

        # x3: Original input tensor
        x3 = x

        # x4: Concatenate all frames except the first one and the last frame
        x4 = torch.cat([x[:, 1:, :, :, :], x[:, T-1:, :, :, :]], 1)

        # x5: Concatenate all frames except the first two and the last frame twice
        x5 = torch.cat([x[:, 2:, :, :, :], x[:, T-1:, :, :, :], x[:, T-1:, :, :, :]], 1)
        x_diff = torch.cat([x2 - x1, x3 - x2, x4 - x3, x5 - x4], 2).view(B * T, 12, H, W) # BT, 12, H, W
        x_diff = self.conv_block_1(x_diff) # BT, 64, H//2, W//2
        x_3 = x3.contiguous().view(B * T, C, H, W) # BT, C, H, W
        x = self.conv_block_2(x_3) # BT, 64, H//2, W//2
        
        logger.debug(f"x_diff.shape: {x_diff.shape}, x.shape: {x.shape}")
        
        #######################
        # Fusion layer 1
        # use attention mechanism to fuse x and x_diff
        # Compute attention weights
        
        # Aggregate x and x_diff using attention weights
        x = self.alpha * x + self.beta * x_diff  # BT, 64, H//4, W//4
        
        logger.debug(f"x_diff.shape: {x_diff.shape}, x.shape: {x.shape}")
        #######################
        
        
        x = self.conv_block3(x) # BT, 64, H//2, W//2
        x_diff = self.conv_block3(x_diff) # BT, 64, H//2, W//2
        #######################
        
        # Aggregate x and x_diff using attention weights
        x = self.alpha * x + self.beta * x_diff  # BT, 64, H//4, W//4
        logger.debug(f"x_diff.shape: {x_diff.shape}, x.shape: {x.shape}")
        #######################
      
        
        x_n = self.max_pool(x) # BT, 64, H//4, W//4
        x_n = x_n.view(B, x_n.size(1), T, x_n.size(2), x_n.size(3)) # B, C, T, H//4, W//4
        logger.debug(f"x_n.shape: {x_n.shape}")
        
        x_n = x_n.view(B*T, x_n.size(1), x_n.size(3), x_n.size(4)) # BT, 64, H//4, W//4
        
        
        x_n = self.layer2(x_n) # BT, 512, H//8, W//8
        logger.debug(f"[Layer2] x_n.shape: {x_n.shape}")
        x_n = self.layer3(x_n) # BT, 1024, H//16, W//16
        logger.debug(f"[Layer3] x_n.shape: {x_n.shape}")
        x_n = self.layer4(x_n) # BT, 2048, H//32, W//32
        logger.debug(f"[Layer4] x_n.shape: {x_n.shape}")
        
        x_n = self.dropout(x_n)
        
        logger.debug(f"[Layer4] x_n.shape: {x_n.shape}")
        
        # x_n = self.upsample1(x_n) # B, 512, T//2, H//16, W//16
        # x_n = self.upsample2(x_n) # B, 512, T, H//8, W//8
        
        
        # logger.debug(f"[Upsample] x_n.shape: {x_n.shape}")
        
        x_n = x_n.view(B, T, x_n.size(1), x_n.size(2), x_n.size(3)) # B, T, 2048, H//32, W//32
    
        return x_n 
    
    def predict(self, x):
        B, T, C, H, W = x.shape
        x = self.adaptive_pool(x)
        logger.debug(f"[Adaptive Pool] x.shape: {x.shape}")
        x = x.contiguous().view(B, T, -1)
        logger.debug(f"[View] x.shape: {x.shape}")
        x, _ = self.gru(x)
        logger.debug(f"[GRU] x.shape: {x.shape}")
        x = self.fc(x)
        x = self.fc2(x)
        x = x.squeeze(2)
        logger.debug(f"[FC2] x.shape: {x.shape}")
        
        return x

    def forward(self, x):
        x = self.features(x)
        if not self.encoder_only:
            x = self.predict(x)
        # x = self.predict(x)
        return x
    
if __name__ == "__main__":
    
    # in_planes = [16, 32, 64, 128]
    cardio_video = CardioVideo_V5(num_segments=120, 
                                block=D2DTFBottleneck, 
                                layers=[3, 4, 6, 3], 
                                in_planes=[16, 32, 64, 128],
                                input_size=(72, 72, 3), 
                                use_dtf=True,
                                
                                encoder_only=False)
    # print(f"in_planes: {in_planes}")

    data = torch.randn(4, 120, 3, 72, 72)
    
    data = data.to("cuda")
    cardio_video = cardio_video.to("cuda")
    # out = cardio_video(data)
    # print(f"out.shape: {out.shape}")
    
    from torchinfo import summary
    summary(cardio_video, input_data=data, depth=4)