import logging

from src.core.argparser import *
from src.gcn.utils import *
from src.gcn.model import GCNModel

def analyzeTrainedGCN():
    # indexing all samples in the dataset (no loading)

    instances, labels, weights = markDataSet(config)

    numClass = int(labels.max().item() + 1)

    logging.critical("Data size: {} instances in {} classes".format(len(instances), numClass))

    model = GCNModel(config.num_v_features, config.num_c_features, config.num_o_features, config.embed_dim,
                     num_classes=numClass, dropout=config.dropout, use_bias=config.use_bias)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    epoch = load_checkpoint(config, model, optimizer, file_name="model_checkpoint_3600.pth")

    finalFullValidation(model, instances, labels, weights, config)

analyzeTrainedGCN()
