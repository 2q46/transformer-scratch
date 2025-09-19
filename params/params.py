from dataclasses import dataclass
import torch

@dataclass
class ModelParams:

    n_stack: int = 3 # in the paper it is 6 encoder-decoder stacks
    n_heads: int = 8 # in the paper it is 8 attn heads
    d_model: int = 512
    d_k: int = 64
    d_v: int = 64
    d_ff: int = 2048
    dropout_p: float = 0.1
    eps: float = 0.1
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'