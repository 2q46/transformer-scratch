import torch
import torch.nn as nn
import torch.nn.functional as F

class FeedForwardLayer(nn.Module):

    def __init__(self, params):

        super(FeedForwardLayer, self).__init__()
        self.params = params

        self.linear1 = nn.Linear(in_features=params.d_model, out_features=params.d_ff)
        self.linear2 = nn.Linear(in_features=params.d_ff, out_features=params.d_model)

    def forward(self, x):

        output = F.relu(self.linear1(x))
        output = self.linear2(output)
                
        return output