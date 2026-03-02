import random

import torch
import shutil
from torch.utils.data import DataLoader
from src.core.argparser import *
from src.gcn.model import GCNModel
from src.gcn.train import *
from src.gcn.visualization import *

from src.gcn.utils import *
import numpy as np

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
            epoch = load_checkpoint(config, model, optimizer, checkpoint_file_name)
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
            else:
                train_loss = criterion(y_pred, c_labels, weights)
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
                else:
                    val_loss = criterion(y_pred, c_labels, weights)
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
            else:
                test_loss = criterion(y_pred, c_labels, weights)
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

def trainMiniBatches(config):
    # indexing all samples in the dataset (no loading)
    instances, labels, weights, global_features = markDataSet(config)

    # features, labels = loadData(config)
    # numClass = int(labels.max().item() + 1)
    # numClass = int(labels.max(dim=0)[0].item() + 1)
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
        if not config.in_cv:
            out_features = evaluateOnTest(model, instances, labels, weights, global_features, testSetInd, config)
            visualizeValidationPerformance(val_acc, val_loss)
        # visualizeEmbeddingTSNE(labels, out_features, numClass)
    else:
        logging.critical(f">>> Started training with {config.num_of_runs} runs.")
        logging.info(f"Early stopping: {'Yes' if config.use_early_stopping else 'No'}")
        multiple_runs(model, instances, labels,weights, global_features, [trainSetInd, valSetInd, testSetInd], config)

    if not config.in_cv:
        finalFullValidation(model, instances, labels, weights, global_features, config)
    file_path = "{}/{}.pth".format(config.checkpoint_path, config.output_model_file)
    shutil.copy(config.latest_checkpoint, file_path)

    if config.with_global_features:
        w = model.get_p_weights()
        logging.critical(">>> Importance of global features")
        logging.critical("    Weights: {}".format(w.flatten().tolist()))
        sorted_feature_indices = torch.argsort(torch.abs(w), descending=True)
        logging.critical("    Ranks  : {}".format(sorted_feature_indices.flatten().tolist()))

