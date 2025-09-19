import math
from torch.optim.lr_scheduler import _LRScheduler

class CustomScheduler(_LRScheduler):

    def __init__(self, optimizer, last_epoch = -1):

        super().__init__(optimizer, last_epoch)
     
    def step(self, epoch = None):

        return super().step(epoch)
    
    def get_lr(self):

        return super().get_lr()