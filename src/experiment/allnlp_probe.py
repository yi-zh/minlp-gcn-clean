from src.core.argparser import *
from src.core.constant import AlgorithmType
from src.experiment.crossValidation import *

if __name__ == "__main__":
    #   Parse data set for comparison
    config.lib = "allnlp"
    config.trace_files = ["allnlp_noprobe", "allnlp_probe"]

    algo_types = [AlgorithmType.BEST, AlgorithmType.DEFAULT_CLASS_ZERO, AlgorithmType.DEFAULT_CLASS_ONE,
                  AlgorithmType.ALAMO, AlgorithmType.RF, AlgorithmType.NN, AlgorithmType.LR,
                  AlgorithmType.GCN_VCO, AlgorithmType.GCN_VCOP]
    algo_paths = ["best_allnlp_probe", "zero_allnlp_probe", "one_allnlp_probe",
                  "alamo_allnlp_probe", "rf_allnlp_probe", "nn_allnlp_probe", "lr_allnlp_probe",
                  "gcn_allnlp_probe", "gcnp_allnlp_probe"]

    config.cross_validation = True
    config.roc = True
    config.num_p_features = 24

    if config.cross_validation:
        cross_validation(config, algo_types)
    else:
        eval_matrix = run_one_round(config, algo_types, algo_paths)
