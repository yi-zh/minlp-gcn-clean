# %% [markdown]
# Tune options by simply looking through statistics of benefiting and deteriorating cases
from src.classical.utils import *

# def initialize_model_config(config):
#     model_config = {}
#     t = config.train_method
#     if t == 'RF':
#         model_config['weight'] = 0.1
#         model_config['delta'] = 0.05
#     elif t == 'LR':
#         model_config['delta'] = 0.05
#     elif t == 'NN':
#         model_config['delta'] = 0.05
#
#     elif t == 'ALAMO':
#         model_config['delta'] = 0.05
#
#     return model_config
#
# def configure_grid_search(config):
#     grid_config = {}
#     last_round = False
#     if config.train_method == 'RF':
#
#     return grid_config, last_round

# %%
def train(config, files, maskOffFeatures):
    print(">>> Reading features")
    feature_map, all_features = readFeatures(config)

    print(">>> Reading trace files")
    traces, all_problems = readTraceFile(config, files, feature_map, all_features)

    print(">>> Analyzing benefiting/deteriorating cases")
    prob0s = []
    prob1s = []
    default_times = []
    best_times = []
    for prob in all_problems:
        times = []
        for file in files:
            try:
                t = float(traces[file].loc[prob, 'time'])
            except:
                t = 2 * config.max_time
            times.append(t)
        best_t = min(times)
        if max(times) <= config.min_time or min(times) > config.max_time:
            continue
        tie = True
        if times[0] <= 1.1*best_t and times[1] <= 1.1*best_t:
            continue
        elif times[0] <= 1.1*best_t:
            prob0s.append(prob)
            tie = False
        elif times[1] <= 1.1*best_t:
            prob1s.append(prob)
            tie = False
        if tie:
            continue
        try:
            t = float(traces[config.default_trace_file].loc[prob, 'time'])
        except:
            t = 2 * config.max_time
        default_times.append(t)
        best_times.append(min(times[0], times[1]))
    print(">>> Filtered {} problems ".format(len(default_times)))

    def_t = sgm(config, default_times)
    print("Solver default - Shifted geometric means of CPU Time (s): {}".format(def_t))
    best_t = sgm(config, best_times)
    print("Virtual best - Shifted geometric means of CPU Time (s): {}".format(best_t))

    print("{0}/{1} problems prefer version {2}/{3}".format(len(prob0s), len(prob1s), files[0], files[1]))

    # print(">>> Analyzing {0} for benefiting/deteriorating cases".format(config.extra_column))
    # ana_extra(config, traces, files, prob0s, prob1s)

    print(">>> Analyzing all attributes for deteriorating/benefiting cases")
    features = ana_all_attr(config, feature_map, traces, files, all_problems, maskOffFeatures, prob0s, prob1s)
    print(features)

    print(">>> Writing out the features for classification")
    sheet, magnitudes, feature_keys = outputFeature(config, traces, files, all_problems, features)
    # print(sheet.head())

    print(">>> Learning the classification model")

    # # best_config = initialize_model_config()
    # if not config.disableGridSearch:
    #     print(">>> Grid search")
    #     # grid_config, last_round = configure_grid_search(config)
    #     best_score = -LARGE
    #     score = binaryClassify(config, traces, files, sheet, feature_keys, ["Label_1"], magnitudes, grid_config)
    #     if score > best_score:
    #         best_config = grid_config
    #
    # print(">>> Evaluating the best configuration: {}".format(best_config))
    # if not config.in_cv:
    #     config.showRFgraph = True
    #     config.tree2Code = True
    config.save_model = True
    binaryClassify(config, traces, files, sheet, feature_keys, ["Label_1"], magnitudes, None)
