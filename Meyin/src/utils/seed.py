import random
import numpy as np
from src.config.settings import SEED

def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
