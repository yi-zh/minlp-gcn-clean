import logging
import math
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d
from collections import defaultdict
import statistics
from src.core.argparser import *
from src.core.constant import ClassificationEvalMatrix, AlgorithmType, confidence_zscore_map
from src.experiment.algorithm import *
from src.gcn.utils import readTraceFile
from sklearn.metrics import accuracy_score, f1_score
import os
import gzip
import pickle

def scoring_with_sgm(y_pred, y_target, y_pred_roc, time_matrix, config):
    n = len(y_pred)
    score = 1.0
    baseline = 1.0
    if config.ignore_ties:
        nignores = y_target.count(-1)
    else:
        nignores = 0

    if nignores < n:
        for i in range(n):
            if config.ignore_ties and y_target[i] < 0:
                continue
            if y_pred[i] < 0:
                t = min(time_matrix[i])
                y_pred[i] = 0
            else:
                t = time_matrix[i][y_pred[i]]
            # t_base = time_matrix[i][y_target[i]]
            t_base = time_matrix[i][1]
            score *= math.pow(t + config.shift, 1.0/(n-nignores))
            baseline *= math.pow(t_base + config.shift, 1.0/(n-nignores))
        score -= config.shift
        baseline -= config.shift
    else:
        logging.error("Failed at calculating shifted geometric means: all instances are tied!")

    result = calculate_all_measures(y_target, y_pred, config)
    result[ClassificationEvalMatrix.SCALED_TIME] = score / baseline
    # accuracy = calculate_accuracy(y_target, y_pred, config)
    #
    # f1 = calculate_f1_score(y_target, y_pred, config)

    if config.roc and y_pred_roc != None:
        roc = []
        auc = 0.0
        p_fpr = 0.0
        p_tpr = 0.0
        for i in range(len(y_pred_roc)):
            this_y = y_pred_roc[i]
            this_result = calculate_all_measures(y_target, this_y, config)
            roc.append([this_result[ClassificationEvalMatrix.FPR], this_result[ClassificationEvalMatrix.TPR]])
            auc += (1.0*(this_result[ClassificationEvalMatrix.FPR]-p_fpr)*this_result[ClassificationEvalMatrix.TPR] + 0.5*(p_tpr-this_result[ClassificationEvalMatrix.TPR])*(this_result[ClassificationEvalMatrix.FPR]-p_fpr))
            p_fpr = this_result[ClassificationEvalMatrix.FPR]
            p_tpr = this_result[ClassificationEvalMatrix.TPR]

        result[ClassificationEvalMatrix.ROC] = roc
        result[ClassificationEvalMatrix.AUC] = auc

    return result

def calculate_all_measures(y_true, y_pred, config):
    # Initialize counts
    TP = 0  # True Positives
    TN = 0  # True Negatives
    FP = 0  # False Positives
    FN = 0  # False Negatives
    PP = 0
    NN = 0

    for true, pred in zip(y_true, y_pred):
        if config.ignore_ties and true < 0:
            continue
        if true == 1:
            PP += 1
        elif true == 0:
            NN += 1
        if (true == 1 and pred == 1) or true < 0:
            TP += 1
        elif true == 0 and pred == 1:
            FP += 1
        elif true == 1 and pred == 0:
            FN += 1
        elif true == 0 and pred == 0:
            TN += 1

    output = {}

    if TP+TN+FP+FN == 0:
        return output

    try:
        output[ClassificationEvalMatrix.SENSITIVITY] = 1.0*TP/(TP+FN)
    except:
        output[ClassificationEvalMatrix.SENSITIVITY] = None

    try:
        output[ClassificationEvalMatrix.SPECIFICITY] = 1.0*TN/(TN+FP)
    except:
        output[ClassificationEvalMatrix.SPECIFICITY] = None

    try:
        output[ClassificationEvalMatrix.POSITIVE_PREDICTIVE_VALUE] = 1.0*TP/(TP+FP)
    except:
        output[ClassificationEvalMatrix.POSITIVE_PREDICTIVE_VALUE] = None

    try:
        output[ClassificationEvalMatrix.NEGATIVE_PREDICTIVE_VALUE] = 1.0*TN/(TN+FN)
    except:
        output[ClassificationEvalMatrix.NEGATIVE_PREDICTIVE_VALUE] = None

    try:
        output[ClassificationEvalMatrix.PRECISION] = output[ClassificationEvalMatrix.NEGATIVE_PREDICTIVE_VALUE]
    except:
        output[ClassificationEvalMatrix.PRECISION] = None

    try:
        output[ClassificationEvalMatrix.RECALL] = 1.0*TP/(TP+FN)
    except:
        output[ClassificationEvalMatrix.RECALL] = None

    try:
        output[ClassificationEvalMatrix.POSITIVE_LIKELIHOOD_RATIO] = output[ClassificationEvalMatrix.SENSITIVITY]/(1.0-output[ClassificationEvalMatrix.SPECIFICITY])
    except:
        output[ClassificationEvalMatrix.POSITIVE_LIKELIHOOD_RATIO] = None

    try:
        output[ClassificationEvalMatrix.NEGATIVE_LIKELIHOOD_RATIO] = (1.0-output[ClassificationEvalMatrix.SENSITIVITY])/output[ClassificationEvalMatrix.SPECIFICITY]
    except:
        output[ClassificationEvalMatrix.NEGATIVE_LIKELIHOOD_RATIO] = None

    try:
        output[ClassificationEvalMatrix.YOUDEN_INDEX] = output[ClassificationEvalMatrix.SENSITIVITY] + output[ClassificationEvalMatrix.SPECIFICITY] - 1.0
    except:
        output[ClassificationEvalMatrix.YOUDEN_INDEX] = None

    try:
        output[ClassificationEvalMatrix.MATTHEWS_CORRELATION] = 1.0*(TP*TN - FP*FN)/math.sqrt((TP+FP)*(TP+FN)*(TP+FP)*(TN+FN))
    except:
        output[ClassificationEvalMatrix.MATTHEWS_CORRELATION] = None

    try:
        output[ClassificationEvalMatrix.F1] = (2.0 * (output[ClassificationEvalMatrix.PRECISION] * output[ClassificationEvalMatrix.RECALL])
                                           / (output[ClassificationEvalMatrix.PRECISION] +
                                              output[ClassificationEvalMatrix.RECALL])) if (output[ClassificationEvalMatrix.PRECISION] +
                                                                                            output[ClassificationEvalMatrix.RECALL] != 0) else 0.0
    except:
        output[ClassificationEvalMatrix.F1] = None

    try:
        output[ClassificationEvalMatrix.FPR] = 1.0*FP/(NN)
    except:
        output[ClassificationEvalMatrix.FPR] = None

    try:
        output[ClassificationEvalMatrix.TPR] = 1.0*TP/(PP)
    except:
        output[ClassificationEvalMatrix.TPR] = None

    try:
        output[ClassificationEvalMatrix.ACCURACY] = 1.0*(TP+TN)/(PP+NN)
    except:
        output[ClassificationEvalMatrix.ACCURACY] = None

    return output

def prepareDataSet(config, path, trace_files):
    logging.critical(">>> Traversing all models in : {}".format(path))

    all_problems = []
    labels = []
    time_matrix = []
    model_stats_matrix = []
    for item in os.listdir(path):
        file_path = os.path.join(path, item)
        if not item.endswith("graph"):
            continue
        if os.path.isfile(file_path):
            all_problems.append(item.split('.')[0])

    y_map = parseLabelMatrix(config, trace_files)
    for prob in all_problems:
        if not y_map.__contains__(prob):
            logging.warning("No data is found for problem {}".format(prob))
            labels.append([0]*len(trace_files))
            time_matrix.append([config.max_time]*len(trace_files))
            model_stats_matrix.append(None)
        else:
            labels.append(y_map[prob][0])
            time_matrix.append(y_map[prob][1])
            model_stats_matrix.append(y_map[prob][2:])

    return all_problems, labels, time_matrix, model_stats_matrix

def parseLabelMatrix(config, trace_files):

    logging.critical(">>> Parsing trace files")
    traces = {}
    all_problems = set()
    for i in range(len(trace_files)):
        trace_file = trace_files[i]
        stats, probs = readTraceFile(config, trace_file)
        traces[trace_files[i]] = stats
        all_problems.update(probs)

    res_map = {}
    logging.critical(">>> Labeling instances with multi-hot encodings")
    for prob in all_problems:
        times = []
        for trace_file in trace_files:
            try:
                t = float(traces[trace_file].loc[prob, 'time'])
            except:
                t = 2*config.max_time
            times.append(t)
        best_time = min(times)
        worst_time = max(times)
        if worst_time <= config.min_time or best_time >= config.max_time:
            res_map[prob] = [[0]*len(times), times]
            continue
        this_label = []
        for i in range(len(times)):
            if times[i] <= 1.1*best_time:
                this_label.append(1)
            else:
                this_label.append(0)
        if all(e == 1 for e in this_label):
            this_label = [0]*len(times)
        nvar = int(traces[trace_files[0]].loc[prob, 'nvar'])
        ncons = int(traces[trace_files[0]].loc[prob, 'ncons'])
        nintro = int(traces[trace_files[0]].loc[prob, 'n']) - nvar
        nnz = int(traces[trace_files[0]].loc[prob, 'nnz'])
        res_map[prob] = [this_label, times, nvar, ncons, nintro, nnz]

    return res_map

def calculate_accuracy(y_true, y_pred, config):
    correct = 0
    if config.ignore_ties:
        nignore = 0
        for true, pred in zip(y_true, y_pred):
            if true < 0:
                nignore += 1
            elif true == pred:
                correct += 1
        acc = correct / (len(y_true) - nignore)
    else:
        for true, pred in zip(y_true, y_pred):
            if true == pred or true < 0:
                correct += 1
        acc = correct / len(y_true)

    return acc

def calculate_f1_score(y_true, y_pred, config):
    # Initialize counts
    TP = 0  # True Positives
    FP = 0  # False Positives
    FN = 0  # False Negatives

    for true, pred in zip(y_true, y_pred):
        if config.ignore_ties and true < 0:
            continue
        if (true == 1 and pred == 1) or true < 0:
            TP += 1
        elif true == 0 and pred == 1:
            FP += 1
        elif true == 1 and pred == 0:
            FN += 1

    # Calculate precision and recall
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0

    # Calculate F1 score
    if precision + recall == 0:
        return 0
    f1 = 2 * (precision * recall) / (precision + recall)

    return f1

def plot_roc(config, algo_types, algo_eval_summary):
    # Create a list of model names and colors
    model_names = [a.name for a in algo_types]
    aucs = [algo_eval_summary[a][ClassificationEvalMatrix.AUC] for a in algo_types]
    n_classifiers = len(algo_types)

    # Dynamically assign colors using a colormap
    cmap = plt.get_cmap('tab10')  # You can use other colormaps like 'viridis', 'plasma', 'rainbow', etc.
    colors = [cmap(i) for i in np.linspace(0, 1, n_classifiers)]
    # colors = ['b', 'g', 'r', 'c', 'm', 'y']

    # Create subplots: One for mean ROC curves and another for CI gap
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Loop through each model
    for idx, model_name in enumerate(model_names):
        # Store the TPR and FPR for each classifier in a dictionary
        n_points = len(algo_eval_summary[algo_types[idx]][ClassificationEvalMatrix.ROC][0])
        tprs_dict = {
            a.name: [[row[i][1] for row in algo_eval_summary[algo_types[idx]][ClassificationEvalMatrix.ROC]] for i in
                     range(n_points)] for a in algo_types}
        fprs_dict = {
            a.name: [[row[i][0] for row in algo_eval_summary[algo_types[idx]][ClassificationEvalMatrix.ROC]] for i in
                     range(n_points)] for a in algo_types}

        tprs = tprs_dict[model_name]
        fprs = fprs_dict[model_name]

        # Compute the mean and standard deviation for TPR at each FPR point
        accurate_aucs = []
        for i in range(len(aucs[idx])):
            this_tpr = [a[i] for a in tprs]
            this_fpr = [a[i] for a in fprs]
            auc = 0.0
            p_fpr = 0.0
            p_tpr = 0.0
            for j in range(len(this_fpr)):
                auc += (1.0*(this_fpr[j]-p_fpr)*this_tpr[j] + 0.5*(p_tpr-this_tpr[j])*(this_fpr[j]-p_fpr))
                p_fpr = this_fpr[j]
                p_tpr = this_tpr[j]
            accurate_aucs.append(auc)
        this_aucs = accurate_aucs
        # this_aucs = aucs[idx]
        median_auc = np.median(this_aucs)
        target_curve_id = this_aucs.index(sorted(this_aucs)[int(len(this_aucs)/2)])
        print(target_curve_id)
        mean_tpr = [0.0]
        mean_tpr.extend([a[target_curve_id] for a in tprs])
        std_tpr = [0.0]
        std_tpr.extend(np.std(tprs, axis=1).tolist())
        mean_fpr = [0.0]
        mean_fpr.extend([a[target_curve_id] for a in fprs])

        x_common = np.linspace(0, 1, 100)
        y_interpolated = []
        x = mean_fpr
        y = mean_tpr
        y_grouped = defaultdict(list)
        for xi, yi in zip(x, y):
            y_grouped[xi].append(yi)
        # Calculate average y for each unique x
        x_unique = sorted(y_grouped.keys())
        y_unique = [np.max(y_grouped[xi]) for xi in x_unique]
        x_unique.extend([0.0, 1.0])
        y_unique.extend([0.0, 1.0])
        interp_func = interp1d(x_unique, y_unique, kind='linear', bounds_error=False)
        y_interpolated.append(interp_func(x_common))

        # Calculate mean y-values across all curves
        y_mean = y_interpolated[0]

        #
        # x_common = np.linspace(0, 1, 100)
        # y_interpolated = []
        # for i in range(len(aucs)):
        #     x = [a[i] for a in fprs]
        #     y = [a[i] for a in tprs]
        #     y_grouped = defaultdict(list)
        #     for xi, yi in zip(x, y):
        #         y_grouped[xi].append(yi)
        #     # Calculate average y for each unique x
        #     x_unique = sorted(y_grouped.keys())
        #     y_unique = [np.max(y_grouped[xi]) for xi in x_unique]
        #     x_unique.extend([0.0, 1.0])
        #     y_unique.extend([0.0, 1.0])
        #     interp_func = interp1d(x_unique, y_unique, kind='linear', bounds_error=False)
        #     y_interpolated.append(interp_func(x_common))
        #
        # # Calculate mean y-values across all curves
        # y_mean = np.mean(y_interpolated, axis=0)

        # Compute the confidence intervals
        zscore = 1.28
        try:
            zscore = confidence_zscore_map[config.confidence_level]
        except:
            logging.warning("Invalid confidence level, please use one of [50, 68, 80, 85, 90, 95, 98, 99, 99.5, 99.9]")

        ci_lower = np.maximum(mean_tpr - zscore * np.array(std_tpr), 0)
        ci_upper = np.minimum(mean_tpr + zscore * np.array(std_tpr), 1)
        ci_gap = ci_upper - ci_lower  # Difference between upper and lower bounds

        # Plot mean ROC curve in the first subplot (ax1)
        auc = 0.0
        p_fpr = 0.0
        p_tpr = 0.0
        for j in range(len(x_common)):
            auc += (1.0 * (x_common[j] - p_fpr) * y_mean[j] + 0.5 * (p_tpr - y_mean[j]) * (x_common[j] - p_fpr))
            p_fpr = x_common[j]
            p_tpr = y_mean[j]
        ax1.plot(x_common, y_mean, color=colors[idx], lw=2, label=f"{model_name} (AUC = {auc:.2f})")  # Mean curve
        # ax1.plot(x_smooth, y_smooth, color=colors[idx], lw=2, label=f"{model_name} (AUC = {median_auc:.2f})")
        # ax1.plot(mean_fpr, mean_tpr, color=colors[idx], lw=2, label=f"{model_name} (AUC = {median_auc:.2f})")

        # Plot the gap between upper and lower bounds in the second subplot (ax2)
        # Smoothing the curve
        xy_dict = defaultdict(list)
        for xi, yi in zip(mean_fpr, ci_gap):
            xy_dict[xi].append(yi)
        unique_x = list(xy_dict.keys())
        mean_y = [np.mean(yi_list) for yi_list in xy_dict.values()]
        unique_x.extend([0.0, 1.0])
        mean_y.extend([0.0, 0.0])
        linear_interp = interp1d(unique_x, mean_y, kind='linear')
        x_smooth = np.linspace(min(unique_x), max(unique_x), 100)  # 100 points for a smoother curve
        y_smooth = linear_interp(x_smooth)
        ax2.plot(x_smooth, y_smooth, color=colors[idx], lw=2, label=f"{model_name}")
        # ax2.plot(mean_fpr, ci_gap, color=colors[idx], lw=2, label=f"{model_name}")

    # Configure the ROC curve plot (first subplot)
    ax1.plot([0, 1], [0, 1], linestyle='--', lw=2, color='k', label='Chance')
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel('False Positive Rate', fontsize = 20)
    ax1.set_ylabel('True Positive Rate', fontsize = 20)
    ax1.set_title('ROC Curves for Classifiers', fontsize = 20)
    ax1.tick_params(axis='both', which='major', labelsize=20)
    ax1.legend(loc="lower right", fontsize = 20)

    # Configure the CI gap plot (second subplot)
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])  # Adjust based on the range of gaps
    ax2.set_xlabel('False Positive Rate', fontsize = 20)
    ax2.set_ylabel('Confidence Interval Gap', fontsize = 20)
    ax2.set_title('Gap Between Upper and Lower Confidence Bounds', fontsize = 20)
    ax2.tick_params(axis='both', which='major', labelsize=20)
    ax2.legend(loc="upper right", fontsize = 20)

    # Show the combined plots
    plt.tight_layout()
    plt.savefig('ROC_curves.png', format='png', dpi=300, bbox_inches='tight')
    plt.show()

def print_eval_summary(algo_eval_summary):
    print("Summary of evaluation matrices for all compared algorithms:")
    print("Algorithm, Accuracy, Recall, Precision, F1, AUC-ROC, Scaled_Time")
    for key, value in algo_eval_summary.items():
        algo_eval_res = algo_eval_summary[key]
        aucs = algo_eval_res[ClassificationEvalMatrix.AUC]
        aucs = [a for a in aucs if a is not None]
        if len(aucs) > 0:
            auc_stats = [statistics.mean(aucs) if len(aucs) > 0 else None,
             statistics.variance(aucs) if len(aucs) > 1 else None]
        else:
            auc_stats = [None]*2
        print("{}: {}({}), {}({}), {}({}), {}({}), {}({}), {}({})".format(
            key.name,
            algo_eval_res[ClassificationEvalMatrix.ACCURACY][0], algo_eval_res[ClassificationEvalMatrix.ACCURACY][1],
            algo_eval_res[ClassificationEvalMatrix.RECALL][0], algo_eval_res[ClassificationEvalMatrix.RECALL][1],
            algo_eval_res[ClassificationEvalMatrix.PRECISION][0], algo_eval_res[ClassificationEvalMatrix.PRECISION][1],
            algo_eval_res[ClassificationEvalMatrix.F1][0], algo_eval_res[ClassificationEvalMatrix.F1][1],
            auc_stats[0], auc_stats[1],
            algo_eval_res[ClassificationEvalMatrix.SCALED_TIME][0],
            algo_eval_res[ClassificationEvalMatrix.SCALED_TIME][1],
        ))
    print("*****LATEX FORMAT*****")
    print("Algorithm, Accuracy, Recall, Precision, F1, AUC-ROC, Scaled_Time")
    for key, value in algo_eval_summary.items():
        algo_eval_res = algo_eval_summary[key]
        aucs = algo_eval_res[ClassificationEvalMatrix.AUC]
        aucs = [a for a in aucs if a is not None]
        if len(aucs) > 0:
            auc_stats = [statistics.mean(aucs) if len(aucs) > 0 else None,
             statistics.variance(aucs) if len(aucs) > 1 else None]
        else:
            auc_stats = [None]*2
        print("{} & {}({}\%)& {}({}\%)& {}({}\%)& {}({}\%)& {}({}\%)\\\\".format(
            key.name,
            round_if_notnan(algo_eval_res[ClassificationEvalMatrix.ACCURACY][0]), round_if_notnan(algo_eval_res[ClassificationEvalMatrix.ACCURACY][1], mul=100.0),
            round_if_notnan(algo_eval_res[ClassificationEvalMatrix.RECALL][0]), round_if_notnan(algo_eval_res[ClassificationEvalMatrix.RECALL][1], mul=100.0),
            # round_if_notnan(algo_eval_res[ClassificationEvalMatrix.PRECISION][0]), round_if_notnan(algo_eval_res[ClassificationEvalMatrix.PRECISION][1], mul=100.0),
            round_if_notnan(algo_eval_res[ClassificationEvalMatrix.F1][0]), round_if_notnan(algo_eval_res[ClassificationEvalMatrix.F1][1], mul=100.0),
            round_if_notnan(auc_stats[0]), round_if_notnan(auc_stats[1], mul=100.0),
            round_if_notnan(algo_eval_res[ClassificationEvalMatrix.SCALED_TIME][0]),
            round_if_notnan(algo_eval_res[ClassificationEvalMatrix.SCALED_TIME][1], mul=100.0)
        ))

def round_if_notnan(a, mul=1.0, decimals=2):
    return np.round(a*mul, decimals=decimals) if a is not None else None

def dumpEvalMatrix(round, fold, eval_matrix):
    folder_path = config.cv_checkpoint_path
    file_path = "{}/eval-{}-{}.pkl.gz".format(config.cv_checkpoint_path, round, fold)
    if not os.path.exists(folder_path):
        # Create the folder
        os.makedirs(folder_path)
    # Store object in compressed format
    with gzip.open(file_path, 'wb') as f:
        pickle.dump(eval_matrix, f, protocol=4)

def loadAndSummary(config, algo_types):
    if not os.path.exists(config.cv_checkpoint_path):
        print(f"Folder '{config.cv_checkpoint_path}' does not exist.")
        return

    all_eval_matrix = []
    for filename in os.listdir(config.cv_checkpoint_path):
        if filename.endswith('.pkl.gz'):
            file_path = os.path.join(config.cv_checkpoint_path, filename)
            with gzip.open(file_path, 'rb') as f:
                data = pickle.load(f)
                all_eval_matrix.append(data)

    # Summarize cross validation results
    summary(algo_types, all_eval_matrix)

def summary(algo_types, all_eval_matrix):
    # Summarize cross validation results
    algo_eval_merge= {}
    for algo_type in algo_types:
        algo_eval_merge[algo_type] = {}
        for e in ClassificationEvalMatrix:
            algo_eval_merge[algo_type][e] = []

    for eval_mat in all_eval_matrix:
        for algo_type in algo_types:
            algo_eval = eval_mat[algo_type]
            for e in ClassificationEvalMatrix:
                if algo_eval.__contains__(e):
                    algo_eval_merge[algo_type][e].append(algo_eval[e])
                else:
                    algo_eval_merge[algo_type][e].append(None)

    algo_eval_summary = {}
    roc_algo_types = []
    for algo_type in algo_types:
        algo_eval_summary[algo_type] = {}
        has_roc = False
        for e in ClassificationEvalMatrix:
            trace = algo_eval_merge[algo_type][e]
            pre_trace = [x for x in trace if x is not None]
            if e == ClassificationEvalMatrix.ROC or e == ClassificationEvalMatrix.AUC:
                algo_eval_summary[algo_type][e] = algo_eval_merge[algo_type][e]
                if len(pre_trace) > 0:
                    has_roc = True
            else:
                algo_eval_summary[algo_type][e] = [statistics.mean(pre_trace) if len(pre_trace) > 0 else None,
                                                   statistics.variance(pre_trace) if len(pre_trace) > 1 else None]
        if has_roc:
            roc_algo_types.append(algo_type)

    print_eval_summary(algo_eval_summary)
    plot_roc(config, roc_algo_types, algo_eval_summary)
