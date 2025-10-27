import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.fft import fft, rfft, irfft
import numpy as np

from loguru import logger


class FFTLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.complex_weight = nn.Parameter(torch.randn([out_features, in_features, 2], dtype=torch.float32) * 0.02)
        if bias:
            bias_shape = [1, out_features, 1, 1, 1, 2]
            self.complex_bias = nn.Parameter(torch.zeros(bias_shape, dtype=torch.float32))

    def extra_repr(self) -> str:
        return 'in_features={}, out_features={}, bias={}'.format(
            self.in_features, self.out_features, self.bias
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        w = torch.view_as_complex(self.complex_weight).unsqueeze(0).repeat(B, 1, 1).to(x.device)
        # w = self.complex_weight.unsqueeze(0).repeat(B, 1, 1).to(x.device)
        x = torch.bmm(w, x.reshape(B, C, T * H * W)).reshape(B, self.out_features, T, H, W)
        if self.bias:
            x = x + torch.view_as_complex(self.complex_bias)
        return x
    

# Optimized version of FFTLinear
class LowRankFFTLinear(nn.Module):
    def __init__(self, in_features, out_features, rank=32, bias=True):
        super().__init__()
        self.rank = rank
        self.in_features = in_features
        self.out_features = out_features
        self.complex_weight1 = nn.Parameter(torch.randn([rank, in_features, 2], dtype=torch.float32) * 0.02)
        self.complex_weight2 = nn.Parameter(torch.randn([out_features, rank, 2], dtype=torch.float32) * 0.02)
        self.bias = bias
        if bias:
            bias_shape = [1, out_features, 1, 1, 1, 2]
            self.complex_bias = nn.Parameter(torch.zeros(bias_shape, dtype=torch.float32))

    def forward(self, x):
        B, T, C, H, W = x.shape
        logger.debug(f"[LowRankFFTLinear] x shape: {x.shape}")
        w1 = torch.view_as_complex(self.complex_weight1).unsqueeze(0).repeat(B, 1, 1).to(x.device)  # Adjust batch size
        w2 = torch.view_as_complex(self.complex_weight2).unsqueeze(0).repeat(B, 1, 1).to(x.device)  # Adjust batch size
        logger.debug(f"[LowRankFFTLinear] w1 shape: {w1.shape}")
        logger.debug(f"[LowRankFFTLinear] w2 shape: {w2.shape}")
        x = torch.bmm(w1, x.reshape(B, C, T * H * W))  # [B, rank, T*H*W]
        x = torch.bmm(w2, x)  # [B, out_features, T*H*W]
        x = x.reshape(B, self.out_features, T, H, W)
        if self.bias:
            x = x + torch.view_as_complex(self.complex_bias)
        return x


class FFTBatchNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.norm = nn.BatchNorm3d(dim, affine=False)

    def extra_repr(self) -> str:
        return 'dim={}'.format(
            self.dim
        )

    def forward(self, x):
        B, C, T, H, W = x.shape
        x = torch.view_as_real(x).reshape(B, C, T, H, W * 2)
        x = self.norm(x)
        x = x.reshape(B, C, T, H, W, 2)
        x = torch.view_as_complex(x)
        return x


class EfficientDTFBlock(nn.Module):
    def __init__(self, dim, factor_G=16, clip_len=16, grid_size=3, d3=False):
        super(EfficientDTFBlock, self).__init__()
        # logger.debug(f"[dtf] dim: {dim}, factor_G: {factor_G}, clip_len: {clip_len}, grid_size: {grid_size}")
        self.clip_len = clip_len
        self.num_fft = self.clip_len // 2 + 1
        self.factor_G = factor_G
        self.grid_size = grid_size
        
        self.alpha = nn.Parameter(torch.zeros([1, dim, 1, 1, 1]))
        self.bias = nn.Parameter(torch.zeros([1, dim, 1, 1]))
        
        self.filter_g = nn.Conv2d(
                            in_channels=(dim + grid_size * grid_size) * self.clip_len,  # Original in_channels
                            out_channels=dim * self.num_fft * 2 // self.factor_G, 
                            kernel_size=1, 
                            groups=4,  # Applying grouped convolution for optimization
                            bias=False
                        )
        # self.linear = FFTLinear(in_features=dim, out_features=dim, bias=False)
        # self.linear = LowRankFFTLinear(in_features=dim, out_features=dim, bias=False)
        self.linear = FFTLinear(in_features=dim, out_features=dim, bias=False)
        self.norm = FFTBatchNorm(dim=dim)
    
    def forward(self, x):
        BT, C, H, W = x.size()
        identity = x

        x = x.view(-1, self.clip_len, C, H, W)
        B = BT // self.clip_len

        x, W_corr = self.frame_wise_agg(x, k=self.grid_size)
        out = self.dtf(x, W_corr, k=self.grid_size)

        out = identity + out + self.bias
        return out
    
    def dtf(self, x, W_corr, k):
        B, T, C, H, W = x.size()
        S = torch.fft.rfft(x, dim=1, norm="ortho")  # [B, M, C, H, W]
        M = self.num_fft

        x_c = torch.cat([x, W_corr], dim=2)  # [B, T, C+k*k, H, W]
        S_i = self.filter_g(x_c.view(B, (C+k*k)*self.clip_len, H, W))  # [B, C*M*2//factor_G, H, W]
        S_prime = S_i.unsqueeze(2).repeat(1, 1, self.factor_G, 1, 1)  # [B, C*M*2//factor_G, factor_G, H, W]
        S_prime = S_prime.view(B, C, M, 2, H, W).permute(0, 2, 1, 4, 5, 3).contiguous()  # [B, M, C, H, W, 2]

        y1 = S * torch.view_as_complex(S_prime)  # [B, M, C, H, W]
        y1 = self.norm(self.linear(y1))  # [B, C, M, H, W]

        out = torch.fft.irfft(y1 * self.alpha, n=self.clip_len, dim=2, norm="ortho")  # [B, T, C, H, W]
        out = out.contiguous().view(B * self.clip_len, C, H, W)
        return out

    def frame_wise_agg(self, x, k):
        B, clip_len, C, H, W = x.size()
        patches = F.unfold(x.view(-1, C, H, W), kernel_size=k, stride=1, padding=k // 2) # [B*T, C*k*k, H*W]
        patches = patches.view(B, clip_len, C, k * k, H, W) # [B, T, C, k*k, H, W]

        y = torch.zeros(B, clip_len, C, H, W).to(x.device) # [B, T, C, H, W]
        W_corr = torch.zeros(B, clip_len, k*k, H, W).to(x.device) # [B, T, k*k, H, W]

        for t in range(1, clip_len):
            y_t, W_corr_t, A_t_, K_t_, q_t = self.temporal_attention(x, patches, t)  
            y[:, t, :, :, :] = y_t # [B, C, H, W]
            W_corr[:, t, :, :, :] = W_corr_t # [B, k*k, H, W]

        # Deal with boundary conditions
        mask = torch.ones(x.size()).to(x.device) # [B, T, C, H, W]
        #!!!!!!!!!!!! Uncomment the following line to enable gradient flow through the mask
        # mask.requires_grad = False
        mask[:, -1, :, :, :] = 0
        y[:,:-1,:,:,:] = y[:, 1:, :, :, :].clone() # [B, T, C, H, W]
        y = y * mask # [B, T, C, H, W]
        x = x + y # [B, T, C, H, W]
        return x, W_corr
    
    @staticmethod
    def temporal_attention(x, patches, t):
        q_t = x[:, t, :, :, :]  # [B, C, H, W]
        K_t_ = patches[:, t-1, :, :, :, :]  # [B, C, k*k, H, W]

        # Get dimensions
        B, C, H, W = q_t.shape
        k_k = K_t_.shape[2]  # This is k*k
        logger.debug(f"B: {B}, C: {C}, H: {H}, W: {W}, k_k: {k_k}")

        # Reshape q_t and K_t_ for the first batch matrix multiplication
        q_t_flat = q_t.view(B, C, H * W)  # [B, C, H*W]
        K_t_flat = K_t_.view(B, C, k_k * H * W)  # [B, C, k*k*H*W]
        
        logger.debug(f"[temporal_attention] q_t_flat shape: {q_t_flat.shape}")
        logger.debug(f"[temporal_attention] K_t_flat shape: {K_t_flat.shape}")
        

        # Replace the first einsum: W_corr_t = torch.einsum("bchw, bcKhw->bKhw", q_t, K_t_)
        W_corr_t = torch.bmm(q_t_flat.transpose(1, 2), K_t_flat)  # [B, H*W, k*k]
        logger.debug(f"[temporal_attention] W_corr_t shape: {W_corr_t.shape}")
        W_corr_t = W_corr_t.view(B, H, W, k_k, H, W).sum(dim=(-1, -2)).permute(0, 3, 1, 2)  # [B, k*k, H, W]
        logger.debug(f"[temporal_attention] W_corr_t shape: {W_corr_t.shape}")

        # Apply softmax
        W_corr_t_ = F.softmax(W_corr_t, dim=1)  # [B, k*k, H, W]

        # Reshape K_t_ for the second batch matrix multiplication
        K_t_flat = K_t_.reshape(B*H*W, k_k, C)
        W_corr_t_flat = W_corr_t_.reshape(B*H*W, 1, k_k) 

        logger.debug(f"[temporal_attention] K_t_flat shape: {K_t_flat.shape}")
        logger.debug(f"[temporal_attention] W_corr_t_flat shape: {W_corr_t_flat.shape}")
        # Replace the second einsum: A_t_ = torch.einsum("bKhw, bcKhw->bchw", W_corr_t_, K_t_)
        A_t_ = torch.bmm(W_corr_t_flat, K_t_flat)  # [B*H*W, C, 1]
        logger.debug(f"[temporal_attention] A_t_ shape: {A_t_.shape}")
        A_t_ = A_t_.view(B, C, H, W)  # Reshape to [B, C, H, W]

        # Residual connection
        y_t = A_t_ + q_t  # [B, C, H, W]
        
        return y_t, W_corr_t, A_t_, K_t_, q_t
    
    # @staticmethod
    # def temporal_attention(x, patches, t):
    #     q_t = x[:, t, :, :, :]  # [B, C, H, W]
    #     K_t_ = patches[:, t-1, :, :, :, :]  # [B, C, k* k, H, W]
    #     W_corr_t = torch.einsum("bchw, bcKhw->bKhw", q_t, K_t_) # [B, k*k, H, W]
    #     W_corr_t_ = F.softmax(W_corr_t, dim=1) # [B, k*k, H, W], normalize along k*k
    #     A_t_ = torch.einsum("bKhw, bcKhw->bchw", W_corr_t_, K_t_) # [B, C, H, W]
    #     # print(f"A_t_ shape: {A_t_.shape}")
    #     y_t = A_t_ + q_t # [B, C, H, W]
    #     return y_t, W_corr_t, A_t_, K_t_, q_t

    
class DTFBlock(nn.Module):
    def __init__(self, dim, factor_G=16, clip_len=16, grid_size=3, d3=False):
        super(DTFBlock, self).__init__()
        # logger.debug(f"[dtf] dim: {dim}, factor_G: {factor_G}, clip_len: {clip_len}, grid_size: {grid_size}")
        self.clip_len = clip_len
        self.num_fft = self.clip_len // 2 + 1
        self.factor_G = factor_G
        self.grid_size = grid_size
        
        self.alpha = nn.Parameter(torch.zeros([1, dim, 1, 1, 1]))
        self.bias = nn.Parameter(torch.zeros([1, dim, 1, 1]))
        
        self.filter_g = nn.Conv2d(in_channels=(dim+grid_size*grid_size)*self.clip_len, 
                             out_channels=dim*self.num_fft*2//self.factor_G, 
                             kernel_size=1, 
                             bias=False)
        self.linear = FFTLinear(in_features=dim, out_features=dim, bias=False)
        self.norm = FFTBatchNorm(dim=dim)
        
        self.d3 = d3
        

    def forward(self, x):
        BT, C, H, W = x.size()
        logger.debug(f"[dtf] x shape: {x.shape}")
        identity = x # residual connection
        
        if self.d3:
            self.clip_len = BT // 4 # !changes the batch size
            self.num_fft = self.clip_len // 2 + 1
            self.filter_g = nn.Conv2d(in_channels=(C+self.grid_size*self.grid_size)*self.clip_len,
                                        out_channels=C*self.num_fft*2//self.factor_G,
                                        kernel_size=1,
                                        bias=False).to(x.device)
            
        
        x = x.view(-1, self.clip_len, C, H, W)
        B = BT // self.clip_len
        logger.debug(f"[dtf] x shape: {x.shape}, B: {B}")
        
        
        # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
        # 1. Frame-wise aggregation
        x, W_corr = self.frame_wise_agg(x, k=self.grid_size) # x: [B, T, C, H, W], W_corr: [B, T, k*k, H, W]
        
        # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
        # 2. FFT
        out = self.dtf(x, W_corr, k=self.grid_size) # [B*T, C, H, W]
        # print(f"identity shape: {identity.shape}, out shape: {out.shape}, bias shape: {self.bias.shape}")
        out = identity + out + self.bias # [B*T, C, H, W]
        return out
    
    def dtf(self, x, W_corr, k):
        B, T, C, H, W = x.size()
        S = rfft(x, dim=1, norm="ortho") # [B, M, C, H, W]
        M = self.num_fft
        
        x_c = torch.cat([x, W_corr], dim=2) # [B, T, C+K*K, H, W]
        
        logger.debug(f"[dtf] x_c shape: {x_c.shape}")
        logger.debug(f"[dtf] S shape: {S.shape}")
        logger.debug(f"[dtf] (C+k*k)*self.clip_lenshape: {(C+k*k)*self.clip_len}")
        logger.debug(f"[dtf] (C*M*2//factor_G): {C*M*2//self.factor_G}")
        logger.debug(f"x_c view shape: {x_c.view(B, (C+k*k)*self.clip_len, H, W).shape}")
        
        S_i = self.filter_g(x_c.view(B, (C+k*k)*self.clip_len, H, W)) # [B, C*M*2//factor_G, H, W]
        S_prime = S_i.unsqueeze(2).repeat(1, 1, self.factor_G, 1, 1) # [B, C*M*2//factor_G, factor_G, H, W]
        S_prime = S_prime.view(B, C, M, 2, H, W).permute(0, 2, 1, 4, 5, 3).contiguous() # [B, M, C, H, W, 2]
        
        y1 = S * torch.view_as_complex(S_prime) # [B, M, C, H, W]

        y1 = self.norm(self.linear(y1)) # [B, C, M, H, W]
        
        out = irfft(y1 * self.alpha, n=self.clip_len, dim=2, norm="ortho") # [B, T, C, H, W]
        out = out.contiguous().view(B * self.clip_len, C, H, W)
        return out
        
        
    def frame_wise_agg(self, x, k):
        B, clip_len, C, H, W = x.size()
        patches = F.unfold(x.view(-1, C, H, W), kernel_size=k, stride=1, padding=k // 2) # [B*T, C*k*k, H*W]
        patches = patches.view(B, clip_len, C, k * k, H, W) # [B, T, C, k*k, H, W]

        y = torch.zeros(B, clip_len, C, H, W).to(x.device) # [B, T, C, H, W]
        W_corr = torch.zeros(B, clip_len, k*k, H, W).to(x.device) # [B, T, k*k, H, W]

        for t in range(1, clip_len):
            y_t, W_corr_t, A_t_, K_t_, q_t = self.temporal_attention(x, patches, t)  
            y[:, t, :, :, :] = y_t # [B, C, H, W]
            W_corr[:, t, :, :, :] = W_corr_t # [B, k*k, H, W]

        # Deal with boundary conditions
        mask = torch.ones(x.size()).to(x.device) # [B, T, C, H, W]
        mask.requires_grad = False
        mask[:, -1, :, :, :] = 0
        y[:,:-1,:,:,:] = y[:, 1:, :, :, :].clone() # [B, T, C, H, W]
        y = y * mask # [B, T, C, H, W]
        x = x + y # [B, T, C, H, W]
        return x, W_corr

    @staticmethod
    def temporal_attention(x, patches, t):
        q_t = x[:, t, :, :, :]  # [B, C, H, W]
        K_t_ = patches[:, t-1, :, :, :, :]  # [B, C, k* k, H, W]
        W_corr_t = torch.einsum("bchw, bcKhw->bKhw", q_t, K_t_) # [B, k*k, H, W]
        W_corr_t_ = F.softmax(W_corr_t, dim=1) # [B, k*k, H, W], normalize along k*k
        A_t_ = torch.einsum("bKhw, bcKhw->bchw", W_corr_t_, K_t_) # [B, C, H, W]
        # print(f"A_t_ shape: {A_t_.shape}")
        y_t = A_t_ + q_t # [B, C, H, W]
        return y_t, W_corr_t, A_t_, K_t_, q_t
        