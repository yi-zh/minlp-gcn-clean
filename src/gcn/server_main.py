import torch
import torch.nn as nn
from pandas import DataFrame
from torch.utils.data import DataLoader
from skmultilearn.model_selection import IterativeStratification
import math
import pandas as pd
import gzip
import pickle
import random
import numpy as np
import os
import time
from src.core.constant import NodeType, SenseType, INFTY, VariableType, OperatorType, SplitMethodType
from src.core.parser import parse
from src.core.argparser import *
from model import GCNModel
from visualization import *
from datetime import datetime
import shutil
import csv

'''
    utils
'''

'''
    Utility functions for data preparation
'''
def loadData(config):
    """
    Loads the graph data for MINLP datasets
    """
    if config.graph_raw_path is not None:
        folder_path = config.graph_raw_path
    else:
        home_path = os.path.expanduser("~")
        folder_path = "{}/testlibs/Testlibs/modelgraph/{}/".format(home_path, config.lib)

    inputs = []
    labels = []
    for root, dirs, files in os.walk(folder_path):
        k = 0
        allt0 = time.time()
        logging.critical(">>> Start parsing all model in lib {}".format(config.lib))
        checkpoints = {int((a) / 100.0 * len(files)): a for a in range(0, 100, 1)}
        checkpoints[1] = 0
        checkpoints[len(files)] = 100
        for file in files:
            # logging.info("    Parsing file {}: {}".format(k, file))
            if k in checkpoints.keys():
                logging.info(">>> Progress {}%, running for {} sec".format(checkpoints[k], round(time.time() - allt0), 2))
            try:
                t0 = time.time()
                if config.reload and isPickleFileExist(config, file.replace('.', '_')):
                    input = pickleLoad(config, file.replace('.', '_'))
                else:
                    G = parse(folder_path + file)
                    input = translateGraphToInput(G)
                    pickleDump(config, input, file.replace('.', '_'))
                    G.kill()
                    del G
                v_features, c_features, o_features, v_c_adj, v_o_adj = input
                # if len(c_features) == 0 or len(o_features) == 0:
                #     logging.warning("    Skipping model {}: {} - {} constraints, {} operators"
                #             .format(k, file, len(c_features), len(o_features)))
                #     continue
                inputs.append(input)
                t = time.time() - t0
                if t >= 10:
                    logging.warning("    Time consuming model {}: {} - {} sec".format(k, file, t))
            except:
                logging.warning(">>> Found error while parsing {}/{}".format(config.lib, file))
            k += 1
            labels.append(random.randint(0, 1))
    logging.critical(">>> Finish parsing all model in lib {}".format(config.lib))
    labels = torch.tensor(labels)

    return (inputs, labels)

def prepareDataset(labels, num_classes, config):
    """
    Split the loaded dataset into train/validation/test sets
    """
    train_set = []
    validation_set = []
    test_set = []
    classes = [ind for ind in range(num_classes)]
    # Construct train set (indices) out of 20 samples per each class
    counts = {}
    for class_label in classes:
        # target_indices = torch.nonzero(labels == class_label, as_tuple=False).tolist()
        target_indices = (labels[:, class_label] == 1).nonzero(as_tuple=True)[0]
        counts[class_label] = len(target_indices)
    if config.use_class_weight:
        w = torch.tensor([len(labels)/float(counts[class_label]) for class_label in classes])
        norm = torch.norm(w)
        if norm.item() == 0:
           normalized_class_weights = torch.ones_like(w) / len(w)
        else:
            normalized_class_weights = w/norm
        config.class_weights = normalized_class_weights
        logging.critical("    Class weights: {}".format(config.class_weights))

    if config.split_method == SplitMethodType.PYGCN:
        # Follow train/val/test indices as in the official implementation
        # on GitHub: https://github.com/tkipf/pygcn
        train_set = range(int(0.1*len(labels)))
        validation_set = range(int(0.1*len(labels))+1, int(len(labels)/3.0))
        test_set = range(int(len(labels)/3.0)+1, len(labels))
    elif config.split_method == SplitMethodType.ARXIV:
        # https://arxiv.org/pdf/1609.02907.pdf
        # The original paper proposes that the training set is composed
        # out of 20 samples per class -> 140 samples, but the indices
        # above (range(140)) do not contain 20 samples per class
        # The remaining val/test indices were selected empirically
        for class_label in classes:
            # target_indices = torch.nonzero(labels == class_label, as_tuple=False).tolist()
            target_indices = (labels[:, class_label] == 1).nonzero(as_tuple=True)[0]
            train_set += [target_indices[i] for i in random.sample(range(len(target_indices)), min(len(target_indices),
                                                    int(config.train_proportion_per_class * len(labels))))]

        # Extract the remaining samples
        validation_test_set = [ind for ind in range(len(labels)) if ind not in train_set]
        # Split the remaining samples into validation/test set
        validation_set = random.sample(validation_test_set, min(len(validation_test_set), int(config.validation_proportion*len(labels))))
        leftover = [ind for ind in range(len(labels)) if ind not in train_set and ind not in validation_set]
        test_set = random.sample(leftover, min(len(leftover), int(config.test_proportion*len(labels))))
    elif config.split_method == SplitMethodType.SKMULTILEARN:
        stratifier = IterativeStratification(n_splits=2, order=2, sample_distribution_per_fold=[config.train_proportion_per_class*num_classes, config.validation_proportion+config.test_proportion])
        validation_set, train_set = next(stratifier.split(np.zeros((len(labels), 2)), np.ones((len(labels), 1))))
        test_set = []
    else:
        logging.error("Invalid split method")
    logging.critical("    Train set: {}, Test set: {}, Validation set: {}".format(len(train_set), len(test_set),
                                                                                  len(validation_set)))
    for class_label in classes:
        logging.critical("    Class {} in training set: {}".format(class_label, counts[class_label]))
    return train_set, validation_set, test_set

def translateGraphToInput(graph):
    v_features = []
    c_features = []
    o_features = []
    num_vnode = 0
    num_cnode = 0
    num_onode = 0

    num_range_cnode = 0
    rangeConsToNewId = {}
    auxFeatures = []
    for n in graph.nodes:
        if n.type == NodeType.VARIABLE:
            features = n.features
            features[:2] = [log(a) for a in features[:2]]
            features[2] = features[2].value
            features[3] = log(features[3])
            v_features.append(features)
            num_vnode += 1
        elif n.type == NodeType.CONSTRAINT:
            sense = n.features[2]
            isRG = False
            if sense == SenseType.EQ or sense == SenseType.GE:
                features = [n.features[0], sense.value]
            elif sense == SenseType.LE:
                features = [n.features[1], sense.value]
            else:
                features = [n.features[0], SenseType.GE.value]
                isRG = True
            features[0] = log(features[0])
            c_features.append(features)
            num_cnode += 1
            if isRG:
                features = [log(n.features[1]), SenseType.LE.value]
                auxFeatures.append(features)
                rangeConsToNewId[num_cnode-1] = num_range_cnode
                num_range_cnode += 1
        else:
            features = n.features
            features[1] = log(features[1])
            o_features.append(features)
            num_onode += 1
    ori_num_cnode = num_cnode
    num_cnode += num_range_cnode

    v_features = torch.tensor(v_features)
    for aux in auxFeatures:
        c_features.append(aux)
    c_features = torch.tensor(c_features)
    o_features = torch.tensor(o_features)

    v_c_row_indices = []
    v_c_col_indices = []
    v_c_values = []
    v_o_row_indices = []
    v_o_col_indices = []
    v_o_values = []
    for e in graph.edges:
        n0 = e.nodes[0]
        n1 = e.nodes[1]
        [type0, ind0] = [int(a) for a in n0.split('-')]
        [type1, ind1] = [int(a) for a in n1.split('-')]
        if max(type0, type1) == NodeType.CONSTRAINT.value:
            if type0 > type1:
                cind = ind0
                vind = ind1
            else:
                cind = ind1
                vind = ind0
            v_c_row_indices.append(vind)
            v_c_col_indices.append(cind)
            v_c_values.append(log(e.features[0]))
            if rangeConsToNewId.__contains__(cind):
                v_c_row_indices.append(vind)
                v_c_col_indices.append(rangeConsToNewId[cind] + ori_num_cnode)
                v_c_values.append(log(e.features[0]))
        else:
            if type0 > type1:
                oind = ind0
                vind = ind1
            else:
                oind = ind1
                vind = ind0
            v_o_row_indices.append(vind)
            v_o_col_indices.append(oind)
            v_o_values.append(log(e.features[0]))

    if len(c_features) == 0:
        v_c_adj = None
    else:
        v_c_adj = formCSRmatrix(len(v_features), v_c_row_indices, v_c_col_indices, v_c_values)
    if len(o_features) == 0:
        v_o_adj = None
    else:
        v_o_adj = formCSRmatrix(len(v_features), v_o_row_indices, v_o_col_indices, v_o_values)

    input = (v_features, c_features, o_features, v_c_adj, v_o_adj)

    return input

def markDataSet(config):
    """
        Mark sorted and labelled dataset
    """
    if config.graph_raw_path is not None:
        folder_path = config.graph_raw_path
    else:
        home_path = os.path.expanduser("~")
        folder_path = "{}/testlibs/Testlibs/modelgraph/{}/".format(home_path, config.lib)
    instances = []
    labels = []
    weights = []
    global_features = []

    # Loading labels (Y)
    prob_label_weight_map, all_global_features = parseLabelWeight(config, config.trace_files)

    # Loading features (X) and attach Y to X
    for root, dirs, files in os.walk(folder_path):
        k = 0
        allt0 = time.time()
        logging.critical(">>> Start marking all models in lib {}".format(config.lib))
        checkpoints = {int((a) / 100.0 * len(files)): a for a in range(0, 100, 1)}
        checkpoints[1] = 0
        checkpoints[len(files)] = 100
        for file in files:
            logging.debug("    Marking file {}: {}".format(k, file))
            prob = file.split('.')[0]
            keep = True
            if k in checkpoints.keys():
                logging.info(">>> Progress {}%, running for {} sec".format(checkpoints[k], round(time.time() - allt0), 2))
            k += 1
            try:
            # if True:
                t0 = time.time()
                if not prob_label_weight_map.__contains__(prob):
                    logging.warning("    Skipping model {}: {} - no label is found".format(k, file))
                    continue
                if config.with_global_features and not all_global_features.index.__contains__(prob):
                    logging.warning("    Skipping model {}: {} - no global feature is found".format(k, file))
                    continue
                this_label = prob_label_weight_map[prob][0]
                this_weight = prob_label_weight_map[prob][1]
                if all(x == this_label[0] for x in this_label) or abs(this_weight) <= config.min_weight:
                    logging.warning("    Skipping model {}: {} - all labels are the same".format(k, file))
                    continue
                if config.reload and isPickleFileExist(config, file.replace('.', '_')):
                    if getFileSize(config, file.replace('.', '_')) > config.max_instance_mb_size:
                        continue
                    input = pickleLoad(config, file.replace('.', '_'))
                else:
                    if not config.load_missing:
                        continue
                    G = parse(folder_path + file)
                    input = translateGraphToInput(G)
                    pickleDump(config, input, file.replace('.', '_'))
                    input = pickleLoad(config, file.replace('.', '_'))
                    G.kill()
                    del G
                v_features, c_features, o_features, v_c_adj, v_o_adj = input
                # if len(c_features) == 0 or len(o_features) == 0:
                #     logging.warning("    Skipping model {}: {} - {} variables, {} constraints, {} operators"
                #           .format(k, file, len(v_features), len(c_features), len(o_features)))
                #     keep = False
                if len(v_features)*len(c_features) > 1E8:
                    logging.warning("    Skipping model {}: {} - {} variables, {} constraints, {} operators"
                          .format(k, file, len(v_features), len(c_features), len(o_features)))
                    keep = False
                t = time.time() - t0
                if t >= 10:
                    logging.warning("    Time consuming model {}: {} - {} sec".format(k, file, t))
                for a in input:
                    del a
                if not keep:
                    continue
                instances.append(file)
                labels.append(prob_label_weight_map[prob][0])
                weights.append(prob_label_weight_map[prob][1])
                if config.with_global_features:
                    res = all_global_features.loc[prob].values
                    global_features.append(res)
            except:
                logging.warning(">>> Found error while marking {}/{}".format(config.lib, file))
    labels = torch.tensor(labels)
    weights = torch.tensor(weights)
    logging.critical(">>> Finish marking all models in lib {}".format(config.lib))

    return (instances, labels, weights, global_features)

def loadBatchData(files, all_labels, all_weights, all_global_features, indices, config):
    """
        Load indexed files in a batch
    """
    if config.graph_raw_path is not None:
        folder_path = config.graph_raw_path
    else:
        home_path = os.path.expanduser("~")
        folder_path = "{}/testlibs/Testlibs/modelgraph/{}/".format(home_path, config.lib)

    features = []
    labels = []
    weights = []
    for i in indices:
        file = files[i]
        logging.debug("    Loading file {}: {}".format(i, file))
        try:
        # if True:
            t0 = time.time()
            input = pickleLoad(config, file.replace('.', '_'))
            if all_global_features != None:
                global_features = all_global_features[i]
            else:
                global_features = []
            processed_input = preprocessInput(input, global_features)
            features.append(processed_input)
            if all_labels != None:
                labels.append(all_labels[i])
            if all_weights != None:
                weights.append(all_weights[i])
            t = time.time() - t0
            if t >= 10:
                logging.warning("    Time consuming model {}: {} - {} sec".format(i, file, t))
        except:
            logging.warning(">>> Found error while parsing {}/{}".format(config.lib, file))
    labels = torch.stack(labels).float()

    return (features, labels, weights)

def loadBatchData_problems(files, all_labels, all_weights, all_global_features, batch_problems, config):
    """
        Load indexed files in a batch
    """
    if config.graph_raw_path is not None:
        folder_path = config.graph_raw_path
    else:
        home_path = os.path.expanduser("~")
        folder_path = "{}/testlibs/Testlibs/modelgraph/{}/".format(home_path, config.lib)

    features = []
    labels = []
    weights = []
    not_found_problems = []
    for i in batch_problems:
        file = "{}_graph".format(i)
        # logging.debug("    Loading file {}: {}".format(i, file))
        try:
        # if True:
            t0 = time.time()
            input = pickleLoad(config, file.replace('.', '_'))
            if all_global_features != None:
                global_features = all_global_features[i]
            else:
                global_features = []
            processed_input = preprocessInput(input, global_features)
            features.append(processed_input)
            if all_labels != None:
                labels.append(all_labels[i])
            if all_weights != None:
                weights.append(all_weights[i])
            t = time.time() - t0
            if t >= 10:
                logging.warning("    Time consuming model {}: {} - {} sec".format(i, file, t))
        except:
            logging.warning(">>> Found error while parsing {}/{}".format(config.lib, file))
            not_found_problems.append(i)
    if all_labels != None:
        labels = torch.stack(labels).float()

    return (features, labels, weights, not_found_problems)

def readTraceFile(config, trace_file):
    logging.info("Reading trace file: {}".format(trace_file))
    h = 21
    statskey = ['time', 'iter', 'LB', 'UB']
    traces = {}
    problems = []
    with open("{}/{}".format(config.trace_path, trace_file), 'r') as fr:
        input = {}
        row = []
        outcol = statskey
        outid = [15, 11, 6, 7]
        for i in range(0, len(outcol)):
            input[outcol[i]] = []
        for line in fr.readlines():
            res = line.split(',')
            if len(res) < h:
                continue
            probname = res[h+1]
            problems.append(probname)
            row.append(probname)
            for i in range(len(outcol)):
                input[outcol[i]].append(res[h+outid[i]])

    df = pd.DataFrame(data = input, index = row)

    return (df, problems)

def readFeatureMap(config):
    featureMap = {}
    with open('{}/feature_outline.csv'.format(config.feature_path), mode='r') as file:
        csv_reader = csv.DictReader(file)
        for row in csv_reader:
            featureMap[row['ID']] = row['Feature']
    return featureMap

def readFeatures(config):
    feature_map = readFeatureMap(config)
    # min_id = max(0, min_id)
    # max_id = min(len(featureMap.keys()), max_id)
    feature = {}
    row = []
    with open("{}/{}".format(config.feature_path, config.feature_file), 'r') as fr:
        for k in feature_map.keys():
            kk = int(k)
            if kk <= 1:
                continue
            feature[feature_map[k]] = []
        for line in fr.readlines():
            res = line.split(',')
            for k in feature_map.keys():
                kk = int(k)
                if kk <= 1:
                    continue
                try:
                    if res[kk] in ['Infinity', 'bigint']:
                        this_a = INFTY
                    else:
                        this_a = float(res[kk])
                except:
                    this_a = 0.0
                feature[feature_map[k]].append(this_a)
            row.append(res[1])
    # store features in a separate structure
    all_features = pd.DataFrame(data=feature, index=row)
    return feature_map, all_features

def parseLabelWeight(config, trace_files):

    logging.critical(">>> Parsing trace files")
    traces = {}
    all_problems = set()
    for i in range(len(trace_files)):
        trace_file = trace_files[i]
        stats, probs = readTraceFile(config, trace_file)
        traces[trace_files[i]] = stats
        all_problems.update(probs)

    label_weight_map = {}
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
            label_weight_map[prob] = [[0]*len(times), 0.0]
            continue
        this_label = []
        for i in range(len(times)):
            if times[i] <= 1.1*best_time:
                this_label.append(1)
            else:
                this_label.append(0)
        if all(e == 1 for e in this_label):
            this_label = [0]*len(times)
            this_weight = 0.0
        else:
            this_weight = abs(worst_time - best_time)/(worst_time + config.shift)
        label_weight_map[prob] = [this_label, this_weight]

    if config.with_global_features:
        global_feature_map, global_features = readFeatures(config)
        min_max_global_features = {}
        clip_value = 1e6
        for col in global_features.columns:
            min_max_global_features[col] = [INFTY, -INFTY]
        for index, row in global_features.iterrows():
            for col in global_features.columns:
                value = row.loc[col]
                value = max(value, -clip_value)
                value = min(value, clip_value)
                min_max_global_features[col] = [min(value, min_max_global_features[col][0]), max(value, min_max_global_features[col][1])]
        rows = []
        input = {}
        for col in global_features.columns:
            input[col] = []
        for index, row in global_features.iterrows():
            rows.append(index)
            for col in global_features.columns:
                if min_max_global_features[col][0] == min_max_global_features[col][1]:
                    value = float(0.0)
                elif row.loc[col] <= min_max_global_features[col][0]:
                    value = float(0.0)
                elif row.loc[col] >= min_max_global_features[col][1]:
                    value = float(1.0)
                else:
                    value = float(row.loc[col]-min_max_global_features[col][0])/(min_max_global_features[col][1]-min_max_global_features[col][0])
                input[col].append(np.float32(value))
                # row.loc[col] = value
        global_features = DataFrame(data=input, index=rows)
        global_features = global_features.astype(np.float32)
    else:
        global_features = None

    return (label_weight_map, global_features)

def preprocessInput(input, p_features):

    v_features, c_features, o_features, v_c_adj, v_o_adj = input
    scale_base_coef = int(math.log10(INFTY))+1
    has_c_node = len(c_features) > 0
    has_o_node = len(o_features) > 0
    has_p_node = len(p_features) > 0

    # preprocess variable features
    scale_base_var_type = max(t.value for t in VariableType)
    v_features[:, :2] = (v_features[:, :2] + scale_base_coef)/(2.0*scale_base_coef)
    v_features[:, 2] = v_features[:, 2]/scale_base_var_type
    v_features[:, 3] = (v_features[:, 3] + scale_base_coef)/(2.0*scale_base_coef)

    # preprocess constraint features
    if has_c_node:
        scale_base_cons_sense = max(t.value for t in SenseType)
        c_features[:, 0] = c_features[:, 0]/scale_base_cons_sense
        c_features[:, 1] = (c_features[:, 1] + scale_base_coef)/(2.0*scale_base_coef)

    # preprocess operator features
    if has_o_node:
        scale_base_ope_type = max(t.value for t in OperatorType)
        o_features[:, 0] = o_features[:, 0]/scale_base_ope_type
        o_features[:, 1] = (o_features[:, 1] + scale_base_coef)/(2.0*scale_base_coef)

    # preprocess edge features
    if has_c_node:
        v_c_adj.values()[:] = (v_c_adj.values()[:] + scale_base_coef)/(2.0*scale_base_coef)
    if has_o_node:
        v_o_adj.values()[:] = (v_o_adj.values()[:] + scale_base_coef)/(2.0*scale_base_coef)

    # preprocess problem features
    if has_p_node:
        p_features = torch.tensor(p_features)

    return (v_features, c_features, o_features, p_features, v_c_adj, v_o_adj)

'''
    Utility functions for training
'''
def accuracy(output, labels, threshold=0.5):
    # y_pred = output.max(1)[1].type_as(labels)
    # correct = y_pred.eq(labels).double()
    # correct = correct.sum()
    # return correct / len(labels)

    # Convert probabilities to binary predictions based on the threshold
    y_pred_bin = (output > threshold).float()

    # Check if there is at least one match per sample
    correct_preds = (y_pred_bin * labels).sum(dim=1) > 0

    # Calculate accuracy by checking how many samples have at least one match
    accuracy = correct_preds.float().mean().item()

    correct_preds = 0
    y_pred_bin = torch.argmax(output, dim=1)
    for i in range(len(y_pred_bin)):
        correct_preds += int(labels[i][y_pred_bin[i]].item() == 1)

    accuracy = correct_preds*1.0/output.size()[0]
    return accuracy

# def weighted_loss(output, target, weights):
#     criterion = nn.BCEWithLogitsLoss(reduction='none')  # Compute loss without reduction
#     loss = criterion(output, target)
#     this_weights = torch.stack(weights).unsqueeze(1)
#     this_weights_normalized = (this_weights - this_weights.min()) / (this_weights.max() - this_weights.min())
#     # Compute the per-sample loss
#     weighted_loss = loss * this_weights_normalized  # Apply sample weights
#     # weighted_loss = loss
#     # return weighted_loss.mean()
#     return weighted_loss.sum()/len(weighted_loss) # Compute the mean loss

def standard_loss(output, target, weights = None):
    criterion = nn.BCEWithLogitsLoss(reduction='none', weight=weights)  # Compute loss without reduction
    loss = criterion(output, target)
    return loss.mean()

def weighted_loss(output, target, weights = None):
    criterion = nn.BCEWithLogitsLoss(reduction='none')  # Compute loss without reduction
    loss = criterion(output, target)
    loss = loss * torch.stack(weights).unsqueeze(1)
    return loss.mean()

# def weighted_loss(output, target, weights, n_base=100):
    # predictions = torch.argmax(output, dim=1)  # shape: (n,)
    # true_labels = torch.argmax(target, dim=1)  # shape: (n,)
    # correct_predictions = (predictions == true_labels).long()
    # this_weights = torch.stack(weights)# shape: (n,)
    # a = correct_predictions.float() * this_weights  # shape: (n,)
    # prod_score = torch.pow((1 - a), 1.0/n_base).prod()  # Adding small value for numerical stability
    # # sum_log_one_minus_a = log_one_minus_a.sum()
    # loss = torch.log(prod_score + 1.0)
    # print(loss.item())
    # loss.requires_grad = True
    # return loss.mean()

    # probs = torch.softmax(output, dim=1)  # shape: (n, 2)
    # true_probs = torch.sum(probs * target, dim=1)  # shape: (n,)
    # this_weights = torch.tensor(weights)  # shape: (n,)
    # a = true_probs * this_weights  # shape: (n,)
    # b = torch.pow(1 - a, 1.0/n_base).prod()
    #
    # # Final loss computation
    # loss = torch.log(b + 1.0)
    # print(loss.item())
    # return loss

def blend_loss(output, target, weights = None, blend_ratio = 0.1):
    return standard_loss(output, target) + blend_ratio*weighted_loss(output, target, weights)

def save_checkpoint(config, model, optimizer, epoch, file_name = "model_checkpoint.pth"):
    folder_path = config.checkpoint_path
    path = "{}/{}".format(folder_path, file_name)
    if not os.path.exists(folder_path):
        # Create the folder
        os.makedirs(folder_path)
    logging.critical(f">>> Saving checkpoint to {path}")
    config.latest_checkpoint = path
    checkpoint = {
        'epoch': epoch,  # Current epoch
        'model_state_dict': model.state_dict(),  # Model parameters
        'optimizer_state_dict': optimizer.state_dict(),  # Optimizer parameters
    }
    torch.save(checkpoint, path)
    logging.info(f"Checkpoint saved at epoch {epoch} to {path}")

def load_checkpoint(model, optimizer, file_name="model_checkpoint.pth"):

    path = "../../src/gcn/model_checkpoint/{}".format(file_name)

    logging.critical(f">>> Loading checkpoint from {path}")
    checkpoint = torch.load(path, weights_only=True)

    # Load the state dictionaries into the model and optimizer
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer != None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # Restore the epoch value
    epoch = checkpoint['epoch']

    logging.info(f"Checkpoint loaded from {path}, starting from epoch {epoch}")
    return epoch  # Return the last saved epoch

'''
    Basic utility functions
'''
def getFileSize(config, object_file_name):
    file_path = "{}/{}/{}.pkl.gz".format(config.graph_path, config.lib, object_file_name)
    file_size = os.path.getsize(file_path) / (1024 * 1024)
    return file_size

def log(value):
    if value >= 0.0:
        thisvalue = value + 1.0
    else:
        thisvalue = value - 1.0
    return math.log10(abs(thisvalue)) * math.copysign(1, thisvalue)

def shifted_geometric_mean(values):
    # Shift all values to be positive
    shift = abs(min(values)) + 1  # Find the minimum value and shift by at least 1
    shifted_values = [v + shift for v in values]

    # Calculate geometric mean of shifted values
    geometric_mean_shifted = np.exp(np.mean(np.log(shifted_values)))

    # Subtract the shift to get the shifted geometric mean
    geometric_mean = geometric_mean_shifted - shift

    # Count positive and negative numbers
    pos_count = sum(1 for v in values if v > 0)
    neg_count = sum(1 for v in values if v < 0)

    return geometric_mean, pos_count, neg_count

def formCSRmatrix(m, row_indices, col_indices, values):
    # Sort the indices based on the row indices first, then column indices
    row_indices = torch.tensor(row_indices)
    col_indices = torch.tensor(col_indices)
    values = torch.tensor(values)
    sorted_indices = torch.argsort(row_indices * (max(row_indices.max(), col_indices.max())+1) + col_indices)

    # Apply the sorting to row_indices, col_indices, and values
    sorted_row_indices = row_indices[sorted_indices]
    sorted_col_indices = col_indices[sorted_indices]
    sorted_values = values[sorted_indices]

    # Compute crow_indices for CSR format
    crow_indices = torch.zeros(m + 1, dtype=torch.int64)
    crow_indices.index_add_(0, sorted_row_indices+1, torch.ones_like(sorted_row_indices, dtype=torch.int64))
    crow_indices = crow_indices.cumsum(0)

    # # Validate if input are correct
    # for i in range(m):
    #     first = crow_indices[i]
    #     last = crow_indices[i+1]
    #     if last < first:
    #         print("error")
    #     for j in range(first, last):
    #         if j > first:
    #             if sorted_col_indices[j] == sorted_col_indices[j-1]:
    #                 print("duplicate")
    #             if sorted_col_indices[j] < sorted_col_indices[j-1]:
    #                 print("wrong sort")

    # Create the CSR sparse tensor
    csr_matrix = torch.sparse_csr_tensor(crow_indices, sorted_col_indices, sorted_values)
    return csr_matrix

def transposeCSRmatrix(csr_matrix):
    # Step 1: Convert the CSR matrix to COO format
    coo_matrix = csr_matrix.to_sparse()

    # Step 2: Transpose the COO matrix
    coo_matrix_T = coo_matrix.transpose(0, 1)

    # Step 3: Convert the transposed COO matrix back to CSR format
    csr_matrix_T = coo_matrix_T.to_sparse_csr()

    return csr_matrix_T

'''
    Pickle utility functions
'''
def pickleDump(config, object, object_file_name):
    folder_path = "{}/{}".format(config.graph_path, config.lib)
    file_path = "{}/{}.pkl.gz".format(folder_path, object_file_name)
    if not os.path.exists(folder_path):
        # Create the folder
        os.makedirs(folder_path)
    # Store object in compressed format
    with gzip.open(file_path, 'wb') as f:
        pickle.dump(object, f, protocol=4)

def pickleLoad(config, object_file_name):
    # Load object from compressed format
    with gzip.open("{}/{}/{}.pkl.gz".format(config.graph_path, config.lib, object_file_name), 'rb') as f:
        loaded_data = pickle.load(f)

    return loaded_data

def isPickleFileExist(config, object_file_name):
    return os.path.exists("{}/{}/{}.pkl.gz".format(config.graph_path, config.lib, object_file_name))

'''
    Utility functions for auxiliary analysis
'''
def finalFullValidation(model, instances, all_labels, all_weights, all_global_features, config):

    logging.critical(">>> Starting full validation")

    batches = []
    for i in range(0, len(instances), config.batch_size):
        batches.append(list(range(i, min(i + config.batch_size, len(instances)))))

    # Final full validation
    scores = []
    with torch.no_grad():
        model.eval()
        for indices in batches:
            features, labels, weights = loadBatchData(instances, all_labels, all_weights, all_global_features, indices, config)
            if config.cuda:
                model.cuda()
                for f in features:
                    f.cuda()
                labels = labels.cuda()
                weights = weights.cuda()
            y_pred = model(features)
            for j in range(len(y_pred)):
                if torch.isnan(y_pred[j]).any():
                    logging.warning("Found troubling instance {}".format(instances[indices[j]]))
            # Convert probabilities to binary predictions based on the threshold
            for k in range(len(indices)):
                y_pred_label = np.argmax(y_pred[k])
                if labels[k][y_pred_label] > 0:
                    logging.debug("    Correct: {} , weight = {}".format(instances[indices[k]], weights[k]))
                    scores.append(weights[k])
                else:
                    logging.debug("    Wrong  : {}, weight = {}".format(instances[indices[k]], -weights[k]))
                    scores.append(-weights[k])

    geometric_mean, pos_count, neg_count = shifted_geometric_mean(scores)
    logging.critical(">>> Prediction results: {} correct v.s. {} wrong instances, scoring {}".format(pos_count, neg_count, geometric_mean))

'''
    train
'''
def trainingLoop(model, instances, all_labels, all_weights, all_global_features, trainSetInd, valSetInd, config):

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    if config.loss_function_type == 1:
        criterion = standard_loss
    elif config.loss_function_type == 2:
        criterion = weighted_loss
    else:
        criterion = blend_loss

    # Load the checkpoint (if it exists)
    checkpoint_file_name = "checkpoint.pth"
    try:
        if config.load_from_checkpoint:
            epoch = load_checkpoint(model, optimizer, checkpoint_file_name)
            logging.critical(f"Resuming training from epoch {epoch}")
    except FileNotFoundError:
        logging.error(f"No checkpoint found at {checkpoint_file_name}, starting from scratch.")
        epoch = 0  # Start from scratch

    validationAcc = []
    validationLoss = []

    if config.use_early_stopping:
        last_min_val_loss = float('inf')
        patience_counter = 0
        stopped_early = False

    train_loader = DataLoader(trainSetInd, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(valSetInd, batch_size=config.batch_size, shuffle=True)

    t_start = time.time()
    for epoch in range(config.epochs):
        optimizer.zero_grad()
        model.train()

        total_train_loss = 0.0
        total_train_acc = 0.0
        # total_train_loss = log(2.0)

        # gradually shift to weighted loss
        blend_ratio = config.loss_blend_ratio + epoch*0.9/config.epochs

        for indices in train_loader:
            features, labels, weights = loadBatchData(instances, all_labels, all_weights, all_global_features, indices, config)
            if config.cuda:
                model.cuda()
                for f in features:
                    f.cuda()
                labels = labels.cuda()
                weights = weights.cuda()
            optimizer.zero_grad()
            y_pred = model(features)
            for j in range(len(y_pred)):
                if torch.isnan(y_pred[j]).any():
                    logging.warning("Found troubling instance {}".format(instances[indices[j]]))
            if len(labels[0]) == 2:
                c_labels = labels[:, 1].unsqueeze(1)
            else:
                c_labels = labels
            if config.loss_function_type == 3:
                train_loss = criterion(y_pred, c_labels, weights, blend_ratio = blend_ratio)
            elif config.loss_function_type == 2:
                train_loss = criterion(y_pred, c_labels, weights)
            else:
                train_loss = criterion(y_pred, c_labels, config.class_weights)
            train_acc = accuracy(y_pred, c_labels, threshold=config.threshold)
            train_loss.backward()
            optimizer.step()

            total_train_loss += train_loss.item() * len(features)
            # total_train_loss = torch.log((torch.exp(train_loss) - 1.0) *
            #                                  (math.exp(total_train_loss) - 1.0) + 1.0)
            total_train_acc += train_acc * len(features)

        avg_train_loss = total_train_loss / len(trainSetInd)
        avg_train_acc = total_train_acc / len(trainSetInd)

        # Validation
        total_val_loss = 0.0
        total_val_acc = 0.0
        # total_val_loss = log(2.0)
        with torch.no_grad():
            model.eval()
            for indices in val_loader:
                features, labels, weights = loadBatchData(instances, all_labels, all_weights, all_global_features, indices, config)
                if config.cuda:
                    model.cuda()
                    for f in features:
                        f.cuda()
                    labels = labels.cuda()
                    weights = weights.cuda()
                y_pred = model(features)
                for j in range(len(y_pred)):
                    if torch.isnan(y_pred[j]).any():
                        logging.warning("Found troubling instance {}".format(instances[indices[j]]))
                if len(labels[0]) == 2:
                    c_labels = labels[:, 1].unsqueeze(1)
                else:
                    c_labels = labels
                if config.loss_function_type == 3:
                    val_loss = criterion(y_pred, c_labels, weights, blend_ratio=blend_ratio)
                elif config.loss_function_type == 2:
                    val_loss = criterion(y_pred, c_labels, weights)
                else:
                    val_loss = criterion(y_pred, c_labels, config.class_weights)
                val_acc = accuracy(y_pred, c_labels, threshold=config.threshold)
                # total_val_loss = torch.log((torch.exp(val_loss) - 1.0) *
                #                            (math.exp(total_val_loss) - 1.0) + 1.0)
                total_val_loss += val_loss.item() * len(features)
                total_val_acc += val_acc * len(features)

        avg_val_loss = total_val_loss / len(valSetInd)
        avg_val_acc = total_val_acc / len(valSetInd)

        validationLoss.append(avg_val_loss)
        validationAcc.append(avg_val_acc)

        if config.use_early_stopping:
            if avg_val_loss < last_min_val_loss:
                last_min_val_loss = avg_val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter == config.patience:
                    stopped_early = True
                    t_end = time.time()

        # Save the checkpoint every 10 epochs or when early stopping condition is met
        if epoch % config.checkpoint_save_freq == 0 or (config.use_early_stopping and stopped_early):
            save_checkpoint(config, model, optimizer, epoch, file_name="model_checkpoint_{}.pth".format(str(epoch)))

        if not config.multiple_runs:
            logging.critical(" | ".join([f"Epoch: {epoch:4d}", f"Train loss: {avg_train_loss:.3f}",
                              f"Train acc: {avg_train_acc:.2f}",
                              f"Val loss: {avg_val_loss:.3f}",
                              f"Val acc: {avg_val_acc:.2f}",
                              f"Time (s): {time.time()-t_start:.2f}"]))

        if config.use_early_stopping and stopped_early:
            break

    if (not config.multiple_runs) and config.use_early_stopping and stopped_early:
        logging.critical(f"EARLY STOPPING condition met. Stopped at epoch: {epoch}.")
    else:
        t_end = time.time()

    if not config.multiple_runs:
        logging.critical(f"Total training time: {t_end-t_start:.2f} seconds")

    config.loss_blend_ratio = blend_ratio
    return validationAcc, validationLoss

def evaluateOnTest(model, instances, all_labels, all_weights, all_global_features, testSetInd, config):

    blend_ratio = config.loss_blend_ratio
    if config.loss_function_type == 1:
        criterion = standard_loss
    elif config.loss_function_type == 2:
        criterion = weighted_loss
    else:
        criterion = blend_loss

    test_loader = DataLoader(testSetInd, batch_size=config.batch_size, shuffle=True)

    total_test_loss = 0.0
    total_test_acc = 0.0
    # total_test_loss = log(2.0)

    output = []
    with torch.no_grad():
        model.eval()
        for indices in test_loader:
            features, labels, weights = loadBatchData(instances, all_labels, all_weights, all_global_features, indices, config)
            if config.cuda:
                model.cuda()
                for f in features:
                    f.cuda()
                labels = labels.cuda()
                weights = weights.cuda()
            y_pred = model(features)
            output.append(y_pred)
            if len(labels[0]) == 2:
                c_labels = labels[:, 1].unsqueeze(1)
            else:
                c_labels = labels
            if config.loss_function_type == 3:
                test_loss = criterion(y_pred, c_labels, weights, blend_ratio=blend_ratio)
            elif config.loss_function_type == 2:
                test_loss = criterion(y_pred, c_labels, weights)
            else:
                test_loss = criterion(y_pred, c_labels, config.class_weights)
            test_acc = accuracy(y_pred, c_labels, threshold=config.threshold)
            total_test_loss += test_loss.item() * len(features)
            total_test_acc += test_acc * len(features)

    avg_test_loss = total_test_loss / len(testSetInd)
    avg_test_acc = total_test_acc / len(testSetInd)

    if not config.multiple_runs:
        logging.critical("")
        logging.critical(f"Test loss: {avg_test_loss:.3f}  |  Test acc: {avg_test_acc:.2f}")
        output = torch.cat(output)
        return output
    else:
        return avg_test_acc, avg_test_loss


def multiple_runs(model, instances, labels, weights, global_features, indices, config):
    trainSetInd, valSetInd, testSetInd = indices
    acc = []
    loss = []

    t1 = time.time()
    for i in range(config.num_of_runs):
        logging.critical("Run:", i+1)
        model.initialize_weights()
        trainingLoop(model, instances, labels, weights, global_features, trainSetInd, valSetInd, config)

        acc_curr, loss_curr = evaluateOnTest(model, instances, labels, weights, global_features, testSetInd, config)
        acc.append(acc_curr)
        loss.append(loss_curr)

    logging.critical(f"ACC:  mean: {np.mean(acc):.2f} | std: {np.std(acc):.2f}")
    logging.critical(f"LOSS: mean: {np.mean(loss):.2f} | std: {np.std(loss):.2f}")
    logging.critical(f"Total training time: {time.time()-t1:.2f} seconds")

def trainMiniBatches():
    # indexing all samples in the dataset (no loading)
    instances, labels, weights, global_features = markDataSet(config)

    # features, labels = loadData(config)
    # numClass = int(labels.max().item() + 1)
    numClass = labels[0].size()[0]
    logging.critical("Data size: {} instances in {} classes".format(len(instances), numClass))
    if config.with_global_features:
        num_p_features = len(global_features[0])
    else:
        num_p_features = 0

    if config.in_cv:
        all_problems = [p.split('.')[0] for p in instances]
        trainSetInd = [all_problems.index(p) for p in config.train_set if p in all_problems]
        valSetInd = [all_problems.index(p) for p in config.test_set if p in all_problems]
        testSetInd = []
    else:
        trainSetInd, valSetInd, testSetInd = prepareDataset(labels, numClass, config)

    model = GCNModel(config.num_v_features, config.num_c_features, config.num_o_features, num_p_features, config.embed_dim, num_classes=numClass, dropout=config.dropout, use_bias=config.use_bias)

    if not config.multiple_runs:
        logging.critical(">>> Started training with 1 run.")
        logging.info(f"Early stopping: {'Yes' if config.use_early_stopping else 'No'}")
        val_acc, val_loss = trainingLoop(model, instances, labels, weights, global_features, trainSetInd, valSetInd, config)
        out_features = evaluateOnTest(model, instances, labels, weights, global_features, testSetInd, config)

        t = datetime.now().strftime('%Y-%m-%d-%H:%M')
        file_path = "{}/{}.pth".format(config.checkpoint_path, config.output_model_file)
        shutil.copy(config.latest_checkpoint, file_path)

        visualizeValidationPerformance(val_acc, val_loss)
        # visualizeEmbeddingTSNE(labels, out_features, numClass)
    else:
        logging.critical(f">>> Started training with {config.num_of_runs} runs.")
        logging.info(f"Early stopping: {'Yes' if config.use_early_stopping else 'No'}")
        multiple_runs(model, instances, labels,weights, global_features, [trainSetInd, valSetInd, testSetInd], config)

    finalFullValidation(model, instances, labels, weights, global_features, config)

if __name__ == "__main__":
    trainMiniBatches()