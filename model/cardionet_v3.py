import os
print(os.getcwd())
import sys
# Add the parent directory to sys.path
sys.path.insert(0, os.path.abspath('..'))
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import torch_dct as dct
from model.sincnet import CardioAudio
from model.time_embeddings import FrequencyTimeEmbedding
from model.cardio_video_v50 import CardioVideo_V5, D2DTFBottleneck

from loguru import logger

class CrossModalTemporalAttention(nn.Module):
    def __init__(self, query_dim, key_dim, value_dim, num_heads=1):
        super(CrossModalTemporalAttention, self).__init__()
        self.num_heads = num_heads
        self.query_dim = query_dim
        self.key_dim = key_dim
        self.value_dim = value_dim
        
        self.query_transform = nn.Linear(query_dim, value_dim * num_heads)
        self.key_transform = nn.Linear(key_dim, value_dim * num_heads)
        self.value_transform = nn.Linear(key_dim, value_dim * num_heads)
        self.softmax = nn.Softmax(dim=-1)
        
    def forward(self, query, key, value):
        batch_size, query_len, _ = query.size()
        _, key_len, _ = key.size()
        
        # Transform query, key, value
        query = self.query_transform(query).view(batch_size, query_len, self.num_heads, self.value_dim)
        key = self.key_transform(key).view(batch_size, key_len, self.num_heads, self.value_dim)
        value = self.value_transform(value).view(batch_size, key_len, self.num_heads, self.value_dim)
        
        # Compute scores
        scores = torch.einsum('bqhd,bkhd->bhqk', query, key)
        weights = self.softmax(scores / (self.value_dim ** 0.5))
        
        # Apply attention
        attended = torch.einsum('bhqk,bkhd->bqhd', weights, value).reshape(batch_size, query_len, -1)
        return attended
    
    
class MultiHeadAttention(nn.Module):
    def __init__(self, query_dim, key_dim, value_dim, num_heads):
        super(MultiHeadAttention, self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim=value_dim, num_heads=num_heads, batch_first=True)
        self.query_projection = nn.Linear(query_dim, value_dim)
        self.key_projection = nn.Linear(key_dim, value_dim)
        self.value_projection = nn.Linear(key_dim, value_dim)

    def forward(self, query, key, value):
        query = self.query_projection(query)
        key = self.key_projection(key)
        value = self.value_projection(value)
        output, _ = self.attention(query, key, value)
        logger.debug(f"output: {output.shape}, _: {_.shape}")
        return output


class Cardionet(nn.Module):
    def __init__(self, num_segments=120, num_classes=240, 
                       audio_input_dim=32000, audio_fps=8000, 
                       video_input_size=(72, 72, 3), 
                       N_filt=[120, 120, 120], len_filt=[251, 5, 5], len_max_pool=[5, 7, 5], 
                       min_low_hz=0, min_band_hz=1, 
                       layers=[3, 4, 6, 3], in_planes=[16, 32, 64, 128], 
                       dropout=0.5,
                       use_tse=True,
                       max_freq=3,
                       time_embedding_dim=64,
                       use_dtf=True,
                       cardio_video_version="v50"):
        super().__init__()
        
        self.num_classes = num_classes
        
        self.cardio_audio = CardioAudio(
            input_dim=audio_input_dim,
            fs=audio_fps,
            N_filt=N_filt,
            len_filt=len_filt,
            len_max_pool=len_max_pool,
            # act=["leaky_relu", "leaky_relu", "leaky_relu"],
            # use_layernorm=[True, True, True],
            min_low_hz=min_low_hz,
            min_band_hz=min_band_hz,
        )
        
        self.cardio_video = CardioVideo_V5(num_segments=num_segments,
                                           block=D2DTFBottleneck,
                                           layers=layers,
                                           in_planes=in_planes,
                                           input_size=video_input_size,
                                           use_dtf=use_dtf,
                                           encoder_only=True,)

        
        self.time_embedding = FrequencyTimeEmbedding(max_frequency=max_freq, 
                                                     embedding_dim=time_embedding_dim)
        
        self.use_tse = use_tse
        self.out_v = self.cardio_video.out_c
        self.out_a = self.cardio_audio.sincnet.out_ln_2
        
        logger.debug(f"out_v: {self.out_v}, out_a: {self.out_a}")
        
        if self.use_tse:
            self.linear_in_channels = self.out_v + time_embedding_dim
        else:
            self.linear_in_channels = self.out_v 
        self.adaptive_avg_pool = nn.AdaptiveAvgPool2d(1)
        
        self.linear_v = nn.Linear(self.out_v, self.out_v)
        self.linear_a = nn.Linear(self.out_a, self.out_a)
        self.linear_t = nn.Linear(time_embedding_dim, time_embedding_dim)
        
        if self.use_tse:
            self.attention_module = MultiHeadAttention(query_dim=self.out_v + time_embedding_dim, 
                                                        key_dim=self.out_a, 
                                                        value_dim=self.out_a, 
                                                        num_heads=2)
        else:
            self.attention_module = MultiHeadAttention(query_dim=self.out_v, 
                                                        key_dim=self.out_a, 
                                                        value_dim=self.out_a, 
                                                        num_heads=2)
        
        # self.attention_module = MultiHeadAttention(query_dim=self.out_a, 
        #                                                  key_dim=self.out_v + time_embedding_dim, 
        #                                                  value_dim=self.out_v + time_embedding_dim, 
        #                                                  num_heads=4)
        
        self.linear_attention = nn.Linear(self.out_a, 1)
        # self.linear_attention = nn.Linear(self.out_v + time_embedding_dim, 1)
        
        logger.debug(f"linear_in_channels: {self.linear_in_channels}")
        self.linear_o_channels = self.out_a // 3
        
        self.fc = nn.Linear(self.out_a, 1)
        
        self.fc_wo_audio = nn.Linear(self.out_v + time_embedding_dim, 1) if self.use_tse else nn.Linear(self.out_v, 1)
        
        self.linear_in_channels_2 = num_segments
        
        self.linear_1 = nn.Linear(self.linear_in_channels_2, num_classes)
        # self.linear_2 = nn.Linear(self.linear_in_channels_2, num_classes)

        
        self.dropout = nn.Dropout(p=dropout)
        
        # self.freeze_audio() # Freeze the audio model initially
    
    def freeze_audio(self):
        for param in self.cardio_audio.parameters():
            param.requires_grad = False
    
    def unfreeze_audio(self):
        for param in self.cardio_audio.parameters():
            param.requires_grad = True
            
    def load_video_weights(self, state_dict):
        logger.info("Loading video pretrained weights")
        self.cardio_video.load_state_dict(state_dict, strict=False)
    
    @property
    def audio_params(self):
        return self.cardio_audio.parameters()
    
    @property
    def video_params(self):
        video_params = list(self.cardio_video.parameters())
        time_embedding_params = list(self.time_embedding.parameters())
        return video_params + time_embedding_params
    
    @property
    def fusion_params(self):
        linear_v_params = list(self.linear_v.parameters())
        linear_a_params = list(self.linear_a.parameters())
        linear_t_params = list(self.linear_t.parameters())
        attention_params = list(self.attention_module.parameters())
        linear_attention_params = list(self.linear_attention.parameters())
        return linear_v_params + linear_a_params + linear_t_params + attention_params + linear_attention_params
    
    def mlp(self, video_out=None, audio_out=None, time_embedding=None):
        if video_out is not None:
            
            B, T, C = video_out.shape
            
        
            # audio_out = audio_out.view(B_a, T_a, C_a)
        
        if time_embedding is not None:
            time_embedding = time_embedding.view(B, T, -1)
        
        if video_out is not None:
            logger.debug(f"video_out: {video_out.shape}")
        if audio_out is not None:
            logger.debug(f"audio_out: {audio_out.shape}")
        if time_embedding is not None:
            logger.debug(f"time_embedding: {time_embedding.shape}")
        if time_embedding is not None:
            video_out = torch.cat([video_out, time_embedding], dim=-1)
        logger.debug(f"video_out: {video_out.shape}")
        if audio_out is not None: # Attention-based fusion
            # video_out = self.attention_module(audio_out, video_out, video_out)
            video_out = self.attention_module(video_out, audio_out, audio_out)
            video_out = video_out.squeeze()
            
            logger.debug(f"[attention] video_out: {video_out.shape}")
            
            video_out = self.dropout(video_out)
            # video_out = video_out.contiguous().view(B*T, -1)
            # video_out = self.linear_attention(video_out)
            # logger.debug(f"video_out: {video_out.shape}")
        
        # else:
        #     video_out = video_out.view(B*T, -1)
        #     video_out = self.linear_1(video_out) # C+C1 -> C+C1
        #     video_out = self.dropout(video_out) # C+C1 
        #     video_out = self.linear_2(video_out) # C+C1 -> 1
        
            logger.debug(f"[out] video_out: {video_out.shape}")
            video_out = self.fc(video_out.reshape(B*T, -1))
            video_out = video_out.reshape(B, -1) # B, T
        else:
            video_out = self.fc_wo_audio(video_out.reshape(B*T, -1))
            video_out = video_out.reshape(B, -1) # B, T
        logger.debug(f"[out] video_out: {video_out.shape}")
        
        logger.debug(f"[fc] video_out: {video_out.shape}")
        
        video_out = self.ppg2ecg(video_out)
        
            # video_out = self.fc(video_out)
        
        # logger.debug(f"out_stack: {out_stack.shape}")
        
        logger.debug(f"video_out: {video_out.shape}")
        return video_out
    
    def ppg2ecg(self, x):
        '''
            x: output of fc2
            output: 
        '''
        x = dct.dct(x)
        x = self.linear_1(x)
        logger.debug(f"[PPG2ECG-L1] x.shape: {x.shape}")
        x = dct.idct(x)
        if x.shape[1] != self.num_classes:
            x = F.interpolate(x.unsqueeze(1), size=(self.num_classes, ), mode='linear', align_corners=True).squeeze()
        logger.debug(f"[PPG2ECG-L2] x.shape: {x.shape}")
        return x
    
    
    def forward(self, video, audio, ts, enable_audio=False, enable_video=True):
        audio_out, video_out, time_embedding = None, None, None
        if enable_audio:
            audio_out = self.cardio_audio(audio)
        if enable_video:
            video_out = self.cardio_video(video)
        if self.use_tse:
            B1, T1, _ = ts.shape
            ts = ts.view(B1*T1, -1).squeeze()
            time_embedding = self.time_embedding(ts)
        if enable_video:
            logger.debug(f"[Video out] video_out: {video_out.shape}")
        if enable_audio:
            logger.debug(f"[Audio out] audio_out: {audio_out.shape}")
        if self.use_tse:
            logger.debug(f"[Time embedding] time_embedding: {time_embedding.shape}")
        
        x = self.mlp(video_out, audio_out, time_embedding)
        return x

if __name__ == "__main__":
    model = Cardionet(N_filt=[80, 60, 60], min_band_hz=10, min_low_hz=0.4, num_classes=520)
    video = torch.randn(4, 120, 3, 72, 72)
    audio = torch.randn(4, 1, 32000)
    ts = torch.randn(4, 120, 1)
    # model(video, audio, ts, enable_audio=True, enable_video=True)
    from torchinfo import summary
    summary(model, input_data=(video, audio, ts, True, True), depth=4)
    # print(model)
        
        

        
        

