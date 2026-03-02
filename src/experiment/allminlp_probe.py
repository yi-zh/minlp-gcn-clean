from src.core.argparser import *
from src.core.constant import AlgorithmType
from src.experiment.crossValidation import *

if __name__ == "__main__":
    #   Parse data set for comparison
    config.lib = "allminlp"
    config.trace_files = ["allminlp_noprobe", "allminlp_probe"]

    algo_types = [AlgorithmType.BEST, AlgorithmType.DEFAULT_CLASS_ZERO, AlgorithmType.DEFAULT_CLASS_ONE,
                  AlgorithmType.ALAMO, AlgorithmType.RF, AlgorithmType.NN, AlgorithmType.LR,
                  AlgorithmType.GCN_VCO, AlgorithmType.GCN_VCOP]
    algo_paths = ["best_allminlp_probe", "zero_allminlp_probe", "one_allminlp_probe",
                  "alamo_allminlp_probe", "rf_allminlp_probe", "nn_allminlp_probe", "lr_allminlp_probe",
                  "gcn_allminlp_probe", "gcnp_allminlp_probe"]

    algo_types = [AlgorithmType.BEST, AlgorithmType.DEFAULT_CLASS_ZERO, AlgorithmType.DEFAULT_CLASS_ONE,
                  AlgorithmType.ALAMO]
    algo_paths = ["best_allminlp_probe", "zero_allminlp_probe", "one_allminlp_probe",
                  "alamo_allminlp_probe"]
    config.cross_validation = True
    config.roc = True
    config.num_p_features = 27 # 156

    if config.cross_validation:
        cross_validation(config, algo_types)
    else:
        eval_matrix = run_one_round(config, algo_types, algo_paths)
