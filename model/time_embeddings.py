import torch
import torch.nn as nn
import numpy as np


class FrequencyTimeEmbedding(nn.Module):
    def __init__(self, max_frequency, embedding_dim):
        super(FrequencyTimeEmbedding, self).__init__()
        self.max_frequency = max_frequency
        self.embedding_dim = embedding_dim // 2  # Half for sine, half for cosine

    def forward(self, time_in_seconds):
        # Compute the frequencies of the sine and cosine components
        # Using a geometric progression of frequencies up to the max_frequency
        frequencies = torch.exp(torch.linspace(0, np.log(self.max_frequency), self.embedding_dim)).to(time_in_seconds.device)
        
        # Calculate angles for each frequency
        angles = time_in_seconds.unsqueeze(-1) * frequencies.unsqueeze(0) * 2 * np.pi  # 2*pi*f*t
        
        # Trigonometric encoding
        embeddings = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
        return embeddings
