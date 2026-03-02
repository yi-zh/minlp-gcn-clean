from src.core.argparser import *
from src.classical.train import *

if __name__ == "__main__":
    # example: python barmladjf.py feature_file_name trace1_file_name trace2_file_name

    # Initialization
    # maskOffFeatures = [279, 280, 281, 337, 338, 339, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387, 132, 133, 134, 135]
    maskOffFeatures = []

    if config.trace_files is None:
        raise ValueError("Missing trace files")
    if config.feature_file is None:
        raise ValueError("Missing feature file")

    # if config.w != 0 or config.d != 0:
    #     config.disableGridSearch = True

    files = config.trace_files

    # 2) train the model
    train(config, files, maskOffFeatures)
