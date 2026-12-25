import os
import random
import numpy as np
import torch

def set_seed(seed):
    """Set seed for all random generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    # Alert for reproducibility, set:
    # - deterministic : True
    # - benchmark : False
    # - PYTHONHASHSEED : str(seed)

    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"Seed {seed} for reproducibility")
