
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

class SincConv(nn.Module):
    @staticmethod
    def to_mel(hz):
        return 2595 * np.log10(1 + hz / 700)
    
    @staticmethod
    def to_hz(mel):
        return 700 * (10 ** (mel / 2595) - 1)
    
    def __init__(self, out_channels, kernel_size, sampling_rate=16000,
                       in_channels=1, stride=1, padding=0, dilation=1,
                       groups=1, min_low_hz = 0, min_band_hz=2):
        
        super().__init__()
        
        self.out_channels = out_channels
        self.kernel_size = kernel_size if kernel_size % 2 else kernel_size + 1
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.min_low_hz = min_low_hz
        self.min_band_hz = min_band_hz
        self.sampling_rate = sampling_rate
        
        init_low_hz = 0
        init_high_hz = 20
        
        mel = np.linspace(self.to_mel(init_low_hz), self.to_mel(init_high_hz), self.out_channels + 1)
        hz = self.to_hz(mel)
        
        self.low_hz_ = nn.Parameter(torch.Tensor(hz[:-1]).view(-1, 1))
        self.band_hz_ = nn.Parameter(torch.Tensor(np.diff(hz)).view(-1, 1))
        
        n_lin = torch.linspace(0, (self.kernel_size / 2)-1, steps=int((self.kernel_size / 2))) # computing only half of the window
        self.window_ = 0.54 - 0.46 * torch.cos(2 * math.pi * n_lin/self.kernel_size)
        
        n = (self.kernel_size - 1) / 2.0
        self.n_ = 2 * math.pi * torch.arange(-n, 0).view(1, -1) / self.sampling_rate # Due to symmetry, I only need half of the time axes

    def forward(self, x):
        self.n_ = self.n_.to(x.device)
        self.window_ = self.window_.to(x.device)
        
        low = self.min_low_hz + torch.abs(self.low_hz_)
        high = torch.clamp(low + self.min_band_hz + torch.abs(self.band_hz_),self.min_low_hz,self.sampling_rate/2)
        band = (high-low)[:,0]
        # print(f"band: {band}")
        # print(f"high: {high}, low: {low}")
        
        f_times_t_low = torch.matmul(low, self.n_)
        f_times_t_high = torch.matmul(high, self.n_)
        
        band_pass_left = ((torch.sin(f_times_t_high)-torch.sin(f_times_t_low))/(self.n_/2))*self.window_ # Equivalent of Eq.4 of the reference paper (SPEAKER RECOGNITION FROM RAW WAVEFORM WITH SINCNET). I just have expanded the sinc and simplified the terms. This way I avoid several useless computations. 
        band_pass_center = 2*band.view(-1,1)
        band_pass_right = torch.flip(band_pass_left,dims=[1])
        
        
        band_pass = torch.cat([band_pass_left,band_pass_center,band_pass_right],dim=1)

        
        band_pass = band_pass / (2*band[:,None])
        
        self.filters = (band_pass).view(
            self.out_channels, 1, self.kernel_size)
        
        out = F.conv1d(x, self.filters, stride=self.stride,
                        padding=self.padding, dilation=self.dilation,
                        bias=None, groups=1)

        # self.filters = band_pass.view(self.out_channels, 1, self.kernel_size)
        
        # out = F.conv1d(x, self.filters, stride=self.stride,
        #                 padding=self.padding, dilation=self.dilation,
        #                 bias=None, groups=1)
        return out

class SincNet(nn.Module):
    
    @staticmethod
    def act_fun(act_type):
        if act_type=="relu":
            return nn.ReLU()
        elif act_type=="tanh":
            return nn.Tanh()
        elif act_type=="sigmoid":
            return nn.Sigmoid()
        elif act_type=="leaky_relu":
            return nn.LeakyReLU(0.2)
        elif act_type=="elu":
            return nn.ELU()
        elif act_type=="softmax":
            return nn.LogSoftmax(dim=1)
        elif act_type=="linear":
            return nn.LeakyReLU(1) # initializzed like this, but not used in forward
        else:
            print ("ERROR: activation function should be selected among 'relu', 'leaky_relu', 'tanh' and 'sigmoid'")
            return None
    
    
    def __init__(self, input_dim, fs, N_filt=[160, 120, 120], len_filt=[251, 5, 5], len_max_pool=[5, 7, 5],
                       act=["leaky_relu","leaky_relu","leaky_relu"], drop=[0.5, 0.5, 0.5],
                       use_layernorm=[True, True, True], use_batchnorm=[False, False, False],
                       use_layernorm_inp=True, use_batchnorm_inp=False,  **kwargs):
        super().__init__()
        
        self.N_filt = N_filt
        self.len_filt = len_filt
        self.len_max_pool = len_max_pool
        self.act = act
        
        self.T = input_dim // fs
        
        self.drop = drop
        self.use_layernorm = use_layernorm
        self.use_batchnorm = use_batchnorm
        self.use_layer_norm_inp = use_batchnorm_inp
        self.use_barchnorm_inp = use_batchnorm_inp
        
        self.N_layer = len(N_filt)
        
        self.input_dim = input_dim
        self.fs = fs
        
    
        self.dropout_0 = nn.Dropout(p=self.drop[0])
        self.dropout_1 = nn.Dropout(p=self.drop[1])
        self.dropout_2 = nn.Dropout(p=self.drop[2])
        
        self.act_0 = self.act_fun(act[0])
        self.act_1 = self.act_fun(act[1])
        self.act_2 = self.act_fun(act[2])
        
        self.layer_norm_pre = nn.LayerNorm(self.input_dim)
        self.batch_norm_pre = nn.BatchNorm1d([self.input_dim], momentum=0.05)
        
        self.layer_norm_0 = nn.LayerNorm([self.N_filt[0], 
                                          int((self.input_dim - self.len_filt[0] + 1)/self.len_max_pool[0])])
        out_ln_0 = int((self.input_dim - self.len_filt[0] + 1)/self.len_max_pool[0])
        
        self.layer_norm_1 = nn.LayerNorm([self.N_filt[1], 
                                          int((out_ln_0 - self.len_filt[1] + 1)/self.len_max_pool[1])])
        out_ln_1 = int((out_ln_0 - self.len_filt[1] + 1)/self.len_max_pool[1])
        
        self.layer_norm_2 = nn.LayerNorm([self.N_filt[2], 
                                          int((out_ln_1 - self.len_filt[2] + 1)/self.len_max_pool[2])])
        
        self.batch_norm_0 = nn.BatchNorm1d(self.N_filt[0], 
                                           int((self.input_dim - self.len_filt[0] + 1)/self.len_max_pool[0]), 
                                           momentum=0.5)
        out_bn_0 = int((self.input_dim - self.len_filt[0] + 1)/self.len_max_pool[0])
        
        
        self.batch_norm_1 = nn.BatchNorm1d(self.N_filt[1], 
                                           int((out_bn_0 - self.len_filt[1] + 1)/self.len_max_pool[1]), 
                                           momentum=0.5)
        
        out_bn_1 = int((out_bn_0 - self.len_filt[1] + 1)/self.len_max_pool[1])
        
        self.batch_norm_2 = nn.BatchNorm1d(self.N_filt[2], 
                                           int((out_bn_1 - self.len_filt[2] + 1)/self.len_max_pool[2]), 
                                           momentum=0.5)
        
        self.out_ln_0, self.out_ln_1, self.out_ln_2 = out_ln_0, out_ln_1, int((out_ln_1 - self.len_filt[2] + 1)/self.len_max_pool[2])
        self.out_bn_0, self.out_bn_1, self.out_bn_2 = out_bn_0, out_bn_1, int((out_bn_1 - self.len_filt[2] + 1)/self.len_max_pool[2])
        
        self.conv_0 = SincConv(out_channels=self.N_filt[0], kernel_size=self.len_filt[0], sampling_rate=self.fs, **kwargs)
        
        self.conv_1 = nn.Conv1d(in_channels=self.N_filt[0],
                                out_channels=self.N_filt[1],
                                kernel_size=self.len_filt[1])
        
        self.conv_2 = nn.Conv1d(in_channels=self.N_filt[1],
                                out_channels=self.N_filt[2],
                                kernel_size=self.len_filt[2])
        
        self.max_pool_0 = nn.MaxPool1d(kernel_size=self.len_max_pool[0])
        self.max_pool_1 = nn.MaxPool1d(kernel_size=self.len_max_pool[1])
        self.max_pool_2 = nn.MaxPool1d(kernel_size=self.len_max_pool[2])
    
    def forward(self, x):
        B, C, T = x.shape
        
        if self.use_layer_norm_inp:
            x = self.layer_norm_pre(x)
        
        if self.use_barchnorm_inp:
            x = self.batch_norm_pre(x)
            
    
        
        x = self.conv_0(x) # [B, N_filt[0], L_out_0]; L_out_0 = (T - len_filt[0] + 1) // len_max_pool[0] = 
        x = torch.abs(x)
        # x = F.max_pool1d(x, kernel_size=self.len_max_pool[0])
        x = self.max_pool_0(x)
        x = self.layer_norm_0(x) if self.use_layernorm[0] else self.batch_norm_0(x)
        x = self.act_0(x)
        x - self.dropout_0(x)
        
        x = self.conv_1(x)
        # x = F.max_pool1d(x, kernel_size=self.len_max_pool[1])
        x = self.max_pool_1(x)
        x = self.layer_norm_1(x) if self.use_layernorm[1] else self.batch_norm_1(x)
        x = self.act_1(x)
        x = self.dropout_1(x)
        
        x = self.conv_2(x)
        # x = F.max_pool1d(x, kernel_size=self.len_max_pool[2])
        x = self.max_pool_2(x)
        x = self.layer_norm_2(x) if self.use_layernorm[2] else self.batch_norm_2(x)
        x = self.act_2(x)
        x = self.dropout_0(x)
        
        x = x.view(B, self.N_filt[-1], -1)
        
        
        
        return x

class CardioSinc(nn.Module):
    def __init__(self, num_classes, **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.sincnet = SincNet(**kwargs)
        out_c = self.sincnet.N_filt[0] * self.sincnet.out_ln_0
        print(f"out_c: {out_c}")
        self.linear_1 = nn.Linear(out_c, out_c)
        self.linear_2 = nn.Linear(out_c, num_classes)
        
    def forward(self, x):
        x = self.sincnet(x)
        x = x.view(x.size(0), -1) # 
        x = self.linear_1(x)
        # x = x.view(x.size(0)*self.sincnet.T, -1)
        x = self.linear_2(x)
        return x

class CardioAudio(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.sincnet = SincNet(**kwargs)
    
    def forward(self, x):
        return self.sincnet(x)

if __name__ == "__main__":
    data_in = torch.randn(4, 1, 32000)
    data_fps = 8000
    # cardiosinc = CardioSinc(num_classes=240, input_dim=data_in.shape[2], fs=data_fps)
    # out = cardiosinc(data_in)
    sincnet = SincNet(input_dim=data_in.shape[2], fs=data_fps)
    # out = sincnet(data_in)
    # print(out.shape)
    from torchinfo import summary
    summary(sincnet, input_data=data_in, depth=4)