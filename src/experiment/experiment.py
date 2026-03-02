from src.experiment.utils import *

class Experiment:

    def __init__(self, name, algorithms, criterion, trace_files, lib):
        self.name = name
        self.algorithms = algorithms
        self.criterion = criterion
        self.lib = lib
        self.trace_files = trace_files

    def run(self, config):
        if config.graph_raw_path is not None:
            path = config.graph_raw_path
        else:
            home_path = os.path.expanduser("~")
            path = "{}/testlibs/Testlibs/modelgraph/{}/".format(home_path, self.lib)
        all_problems, labels, time_matrix, model_stats_matrix = prepareDataSet(config, path, self.trace_files)
        processed_labels = [t.index(max(t)) if not all(tele == t[0] for tele in t) else -1 for t in labels]

        # Only evaluate on the test set
        if config.in_cv:
            all_indices = [all_problems.index(p) for p in config.test_set if p in all_problems]
            all_problems = [all_problems[i] for i in all_indices]
            labels = [labels[i] for i in all_indices]
            time_matrix = [time_matrix[i] for i in all_indices]
            processed_labels = [processed_labels[i] for i in all_indices]

        eval_matrix = {}
        for algo in self.algorithms:
            logging.critical(">>> Experimenting with {}".format(algo.name))
            outputs, roc_outputs = algo.run(self.lib, all_problems, labels, time_matrix)
            algo.eval_res = self.criterion(outputs, processed_labels, roc_outputs, time_matrix, config)
            logging.critical(">>> Evaluation matrix:")
            for e in ClassificationEvalMatrix:
                try:
                    logging.critical("    {}: {}".format(e.name, str(algo.eval_res[e])))
                except:
                    logging.warning("    {}: not found".format(e.name))
            eval_matrix[algo.type] = algo.eval_res
        return eval_matrix

'''
Perform one round of comparison experiment with given trained models
'''
def run_one_round(config, algo_types, algo_paths, experiment_name = "experiment", num_classes = 2):

    all_configs = {}
    algorithms = []
    for i in range(len(algo_types)):
        algo_type = algo_types[i]
        algo_path = algo_paths[i]
        all_configs[algo_type.name] = {}
        all_configs[algo_type.name]["file_name"] = algo_path
        if algo_type in [AlgorithmType.GCN_VCO, AlgorithmType.GCN_VCOP]:
            all_configs[algo_type.name]["num_classes"] = num_classes
        algo_handler = Algorithm(algo_type, algo_type.name, i, model_config=all_configs[algo_type.name])
        algorithms.append(algo_handler)

#   Set up criterion
    criterion = scoring_with_sgm

#   Set up experiment
    experiment = Experiment(experiment_name, algorithms, criterion, config.trace_files, config.lib)
    eval_matrix = experiment.run(config)

    return eval_matrix



