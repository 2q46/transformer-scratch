import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadAttention(nn.Module):

    def __init__(self, params, is_encoder, is_masked):

        super(MultiHeadAttention, self).__init__()

        self.params = params
        self.is_encoder = is_encoder
        self.is_masked = is_masked

        self.n_heads = params.n_heads
        self.d_k = params.d_k
        self.d_v = params.d_v
        self.d_model = params.d_model
        self.seq_len = params.seq_len

        self.query_projection = nn.Linear(
            in_features=params.d_model, out_features=self.n_heads*self.d_k, bias=False, device=params.device
        )
        self.key_projection = nn.Linear(
            in_features=params.d_model, out_features=self.n_heads*self.d_k, bias=False, device=params.device
        )
        self.value_projection = nn.Linear(
            in_features=params.d_model, out_features=self.n_heads*self.d_v, bias=False, device=params.device
        )
        self.output_projection = nn.Linear(
            in_features=params.d_model, out_features=self.n_heads*self.d_v, bias=False, device=params.device
        )

        if is_masked:

            self.mask = torch.triu(torch.ones(size=(self.seq_len, self.seq_len)), diagonal=1).to(torch.bool)
        

    def forward(self, x, encoder_output=None):
        '''
        x.shape -> (batch_size, seq_len, d_model)
        '''
        
        Q = self.query_projection(x).view(self.batch_size, self.seq_len, self.n_heads, self.d_k).transpose(1,2)
        K = self.query_projection(x if encoder_output else encoder_output).view(self.batch_size, self.seq_len, self.n_heads, self.d_k).transpose(1,2)
        V = self.query_projection(x if encoder_output else encoder_output).view(self.batch_size, self.seq_len, self.n_heads, self.d_v).transpose(1,2)
        # (batch_size, n_heads, seq_len, d_k/d_v)
        attn_scores = torch.matmul(Q, K.transpose(3,2)) / math.sqrt(self.d_k)
        # (batch_size, n_heads, seq_len, seq_len)
        normalised_attn_scores = F.softmax(attn_scores, dim=3) # normalise across the row dimension

        if self.is_masked:
            normalised_attn_scores = normalised_attn_scores.masked_fill(mask=self.mask, value=float('-inf'))

        values = torch.matmul(attn_scores, V).transpose(1,2)
        # (batch_size, n_heads, seq_len, d_v) -> (batch_size, seq_len, n_heads, d_v)
        values = values.contiguous()
        values = values.view(self.batch_size,  self.seq_len, self.n_heads * self.d_v)
        # (batch_size, seq_len, d_model) as self.n_heads * self.d_v = d_model
        output = self.output_projection(values)
        # (batch_size, seq_len, d_model)
        return output