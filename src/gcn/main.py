from src.gcn.train import trainMiniBatches
from src.core.argparser import *

# This main routine is only used for local debugging
if __name__ == "__main__":
    config.reload = False
    config.load_missing = True
    config.lib = 'sample'
    config.max_instance_mb_size = 0.01
    config.epochs = 500
    trainMiniBatches(config)