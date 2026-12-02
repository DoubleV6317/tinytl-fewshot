# Fixed-resolution TinyTL uses the supported PyTorch DataLoader.
from torch.utils.data import DataLoader as MyDataLoader
from .my_distributed_sampler import *
from .my_random_resize_crop import *
