import logging
import torch
import numpy as np
from torch.utils.data import DataLoader

from src.core.constant import AlgorithmType
from src.gcn.utils import (
    loadGlobalFeatures as load_features_gcn,
    load_checkpoint as load_gcn,
    loadBatchData_problems as load_dataset_gcn)
from src.gcn.model import GCNModel
from src.gcn.train import trainMiniBatches as gcn_train
from src.classical.utils import (
    load_model as load_classical,
    loadBatchData as load_dataset_classical)
from src.classical.train import train as classical_train
from src.core.argparser import *

class Algorithm:

    def __init__(self, type, name, id, model_config=None):
        self.type = type
        self.name = name
        self.id = id
        self.model_config = model_config
        self.model = None
        self.score = 0.0
        self.eval_res = None

    def run(self, lib, problems, labels, time_matrix):
        # Load the trained model
        if self.type in [AlgorithmType.RF, AlgorithmType.SVM, AlgorithmType.NN, AlgorithmType.LR, AlgorithmType.ALAMO]:
            config.output_model_file = self.model_config["file_name"]
            self.model = load_classical(config)
        elif self.type in [AlgorithmType.GCN_VCO, AlgorithmType.GCN_VCOP]:
            if self.type == AlgorithmType.GCN_VCO:
                config.with_global_features = False
                all_global_features = None
                self.model = GCNModel(config.num_v_features, config.num_c_features, config.num_o_features,
                                      0, config.embed_dim,
                                      num_classes=self.model_config["num_classes"], dropout=config.dropout,
                                      use_bias=config.use_bias)
            else:
                config.with_global_features = True
                self.model = GCNModel(config.num_v_features, config.num_c_features, config.num_o_features,
                                      config.num_p_features, config.embed_dim,
                                      num_classes=self.model_config["num_classes"], dropout=config.dropout,
                                      use_bias=config.use_bias)
                all_global_features = load_features_gcn(config)
            load_gcn(config, self.model, None, file_name="{}.pth".format(self.model_config["file_name"]))
        elif self.type == AlgorithmType.CONSTANT:
            return [self.model_config["value"]]*len(problems), None
        elif self.type == AlgorithmType.BEST:
            return [row.index(min(row)) for row in time_matrix], None
        elif self.type == AlgorithmType.DEFAULT_CLASS_ZERO:
            return [0]*len(time_matrix), None
        elif self.type == AlgorithmType.DEFAULT_CLASS_ONE:
            return [1] * len(time_matrix), None
        else:
            logging.error("Invalid algorithm type!")
            return None, None

        # Run experiment in mini-batch mode
        results = {}
        roc_results = {}
        batch_loader = DataLoader(range(0, len(problems)), batch_size=config.batch_size, shuffle=True)
        for batch in batch_loader:
            batch_problems = [problems[i] for i in batch]
            roc_output = []
            if self.type in [AlgorithmType.RF, AlgorithmType.SVM, AlgorithmType.NN, AlgorithmType.LR, AlgorithmType.ALAMO]:
                features, not_found_probs = load_dataset_classical(batch_problems, config)
                if len(not_found_probs) < len(batch_problems):
                    features = features.drop(['Unnamed: 0', 'Label_1', 'Label_-1', 'Label_0'], axis=1)
                    # output = self.model.predict(features)
                    if self.type == AlgorithmType.ALAMO:
                        y_proba = np.array(self.model.predict_proba(features))
                    else:
                        y_proba = self.model.predict_proba(features)[:, 1]
                    output = (y_proba > config.threshold).astype(int)
                    if config.roc:
                        roc_output.extend(y_proba)
            elif self.type in [AlgorithmType.GCN_VCO, AlgorithmType.GCN_VCOP]:
                all_problems = ['.'.join([prob, "graph"]) for prob in problems]
                config.lib = lib
                features, batch_labels, batch_weights, not_found_probs = (
                    load_dataset_gcn(all_problems, None, None, all_global_features, batch_problems, config))
                if len(not_found_probs) < len(batch_problems):
                    y_proba = self.model(features)
                    if len(labels[0]) == 2:
                        output = [1 if i.item() > config.threshold else 0 for i in y_proba]
                    else:
                        output = [torch.argmax(i).item() for i in y_proba] # todo: use threshold for multi-label problem?
                    if config.roc:
                        roc_output.extend([i.item() for i in y_proba])
            else:
                logging.error("Invalid algorithm type!")

            i = 0
            for p in batch_problems:
                if p in not_found_probs:
                    results[p] = -1
                    if config.roc:
                        roc_results[p] = 1.0 # These missing cases will not be classified as positive class unless the threshold reaches 1.0
                else:
                    results[p] = output[i]
                    if config.roc:
                        roc_results[p] = roc_output[i]
                    i += 1

            for p in not_found_probs:
                logging.warning(">>> {} failed at labeling probelm {}".format(self.name, p))
        list_results = []
        for p in problems:
            list_results.append(results[p])
            logging.debug("    GCN predicts {} with label {}".format(p, results[p]))

        list_roc_results = []
        if config.roc:
            all_prob = []
            neg_prob = []
            for i in range(len(problems)):
                p = problems[i]
                l = labels[i]
                nneg = 0
                if len(l) == 2:
                    if l[0] == 1:
                        neg_prob.append(roc_results[p])
                        nneg += 1
                    all_prob.append(roc_results[p])
            roc_levels = np.quantile(neg_prob, np.arange(0.0, 1.0 + config.roc_step, config.roc_step)[::-1])
            for delta in roc_levels:
                list_roc_results.append((all_prob >= delta).astype(int))
        return list_results, list_roc_results

    def train(self, config, round = 0, fold = 0):
        model_name = "{}_R{}_F{}".format(self.type.name, round, fold)
        config.output_model_file = model_name
        if self.type in [AlgorithmType.RF, AlgorithmType.SVM, AlgorithmType.NN, AlgorithmType.LR, AlgorithmType.ALAMO]:
            config.save_model = False
            config.train_method = self.type.name
            classical_train(config, config.trace_files, [])
        elif self.type in [AlgorithmType.GCN_VCO, AlgorithmType.GCN_VCOP]:
            config.save_model = True
            config.use_early_stopping = True
            config.multiple_runs = False
            if self.type == AlgorithmType.GCN_VCO:
                config.with_global_features = False
            else:
                config.with_global_features = True
            gcn_train(config)
        elif self.type in [AlgorithmType.CONSTANT, AlgorithmType.BEST, AlgorithmType.DEFAULT_CLASS_ZERO, AlgorithmType.DEFAULT_CLASS_ONE]:
            return model_name
        else:
            logging.error("Invalid algorithm type!")

        return model_name



