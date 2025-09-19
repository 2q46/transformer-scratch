
import math
import torch

from params.params import ModelParams as ModelParams

def getOneHotEncodings(seq):
    pass

def getPositionalEncodings(seq):

    seq_len = seq.shape[0]
    encoding_len = ModelParams.d_model # 512
    denominator = ModelParams.encoding_denominator # 10_000
    positional_encodings = torch.zeros(size=(seq_len, encoding_len))
    
    for token_idx in range(seq_len):

        for i in range(int(encoding_len//2)):
            '''
            PE_(pos, 2i) = sin(pos/(10_000^(2i/d_model)))
            PE_(pos, 2i+1) = cos(pos/(10_000^(2i/d_model)))
            '''
            positional_encodings[2*i] = math.sin(token_idx/(denominator**(2*i/encoding_len)))
            positional_encodings[2*i+1] = math.cos(token_idx/(denominator**(2*i/encoding_len)))

    return positional_encodings