import torch
import torch.nn as nn
import torch.nn.functional as F
from blocks.multheadattn import MultiHeadAttention
from blocks.feedforward import FeedForwardLayer

class Encoder(nn.Module):

    def __init__(self, params):

        super(Encoder, self).__init__()
        self.params = params

        self.multiheadattn = MultiHeadAttention(params=params, is_encoder=True, is_masked=False)
        self.fcl = FeedForwardLayer(params=params)

        self.layernorm1 = nn.LayerNorm(normalized_shape=params.d_model, eps=params.eps)
        self.layernorm2 = nn.LayerNorm(normalized_shape=params.d_model, eps=params.eps)

        self.dropout1 = nn.Dropout(p=params.p_dropout)
        self.dropout2 = nn.Dropout(p=params.p_dropout)
        
    def forward(self, x):
        
        residual = x
        attn_output = self.multiheadattn.forward(x)
        x = self.layernorm1(residual + self.dropout1(attn_output))

        residual = x
        fcl_output = self.fcl(x) 
        x = self.layernorm2(residual+ self.dropout2(fcl_output))
        return x
    

class Decoder(nn.Module):

    def __init__(self, params):

        super(Decoder, self).__init__()
        self.params = params

        self.maskedmultiheadattn = MultiHeadAttention(params=params, is_encoder=False, is_masked=True)
        self.multiheadattn = MultiHeadAttention(params=params, is_encoder=False, is_masked=False)

        self.fcl = FeedForwardLayer(params=params)

        self.layernorm1 = nn.LayerNorm(normalized_shape=params.d_model, eps=params.eps)
        self.layernorm2 = nn.LayerNorm(normalized_shape=params.d_model, eps=params.eps)
        self.layernorm3 = nn.LayerNorm(normalized_shape=params.d_model, eps=params.eps)

        self.dropout1 = nn.Dropout(p=params.p_dropout)
        self.dropout2 = nn.Dropout(p=params.p_dropout)
        self.dropout3 = nn.Dropout(p=params.p_dropout)

    def forward(self, encoder_x, decoder_x):
        
        residual = decoder_x
        masked_attn_output = self.maskedmultiheadattn.forward(decoder_x)
        decoder_x = self.layernorm1(residual + self.dropout1(masked_attn_output))

        residual = decoder_x
        attn_output = self.maskedmultiheadattn.forward(decoder_x, encoder_x)
        decoder_x = self.layernorm2(residual + self.dropout2(attn_output))

        fcl_output = self.fcl(decoder_x) 
        decoder_x = self.layernorm2(residual+ self.dropout2(fcl_output))

        return decoder_x