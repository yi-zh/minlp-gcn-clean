import statistics

from sklearn.model_selection import StratifiedKFold

from src.classical.utils import sgm_shift
from src.core.argparser import *
from src.experiment.algorithm import *
from src.experiment.experiment import *
from src.experiment.utils import *
import shutil

def cross_validation(config, algo_types, num_classes = 2):

    nRound = config.cv_round
    nFold = config.cv_fold
    logging.critical(">>> Perform {} Rounds of {}-Fold cross validation".format(nRound, nFold))

    config.in_cv = True
    if os.path.exists(config.cv_checkpoint_path) and os.path.isdir(config.cv_checkpoint_path):
        # Remove the folder and all its contents
        shutil.rmtree(config.cv_checkpoint_path)

    # Parse features and labels
    if config.graph_raw_path is not None:
        path = config.graph_raw_path
    else:
        home_path = os.path.expanduser("~")
        path = "{}/testlibs/Testlibs/modelgraph/{}/".format(home_path, config.lib)
    all_problems, labels, time_matrix, model_stats_matrix = prepareDataSet(config, path, config.trace_files)
    y = [t.index(max(t)) if not all(tele == t[0] for tele in t) else -1 for t in labels]
    ori_all_problems = all_problems
    if config.ignore_ties:
        y, all_problems = zip(*[(yi, problem) for yi, problem in zip(y, all_problems) if yi != -1])
        y = list(y)
        all_problems = list(all_problems)

    # print model statistics for all filtered problems
    all_indices = [ori_all_problems.index(p) for p in all_problems if p in ori_all_problems]
    nvar = []
    ncons = []
    nintro = []
    nnz = []
    for k in all_indices:
        if model_stats_matrix[k] is not None:
            nvar.append(model_stats_matrix[k][0])
            ncons.append(model_stats_matrix[k][1])
            nintro.append(model_stats_matrix[k][2])
            nnz.append(model_stats_matrix[k][3])
    logging.critical("   >>> Model statistics:")
    logging.critical("                    Min: V {}, C {}, O {}, E {}".format(min(nvar), min(ncons), min(nintro), min(nnz)))
    logging.critical("                   Mean: V {}, C {}, O {}, E {}".format(int(np.mean(nvar)), int(np.mean(ncons)), int(np.mean(nintro)), int(np.mean(nnz))))
    logging.critical("                    Max: V {}, C {}, O {}, E {}".format(max(nvar), max(ncons), max(nintro), max(nnz)))
    # logging.critical("                    Var: V {}, C {}, O {}, E {}".format(np.var(nvar), np.var(ncons), np.var(nintro), np.var(nnz)))

    X = np.zeros(len(y)) # dummy input X

    all_eval_matrix = []
    for i in range(nRound):
        cv = StratifiedKFold(n_splits=nFold)

        # Train all models with n-Fold cross-validation
        for fold, (train, test) in enumerate(cv.split(X, y)):
            logging.critical("    Working on Round {}, Fold {}".format(i, fold))
            config.train_set = [all_problems[k] for k in train]
            config.test_set = [all_problems[k] for k in test]
            algo_paths = []
            for algo_type in algo_types:
                logging.critical("    >>> Training {}".format(algo_type.name))
                algo_handler = Algorithm(algo_type, algo_type.name, i)
                algo_model_name = algo_handler.train(config, i, fold)
                algo_paths.append(algo_model_name)
            logging.critical("    >>> Evaluating all algorithms")
            eval_matrix = run_one_round(config, algo_types, algo_paths, num_classes=num_classes)
            dumpEvalMatrix(i, fold, eval_matrix)
            all_eval_matrix.append(eval_matrix)

    # Summarize cross validation results
    summary(algo_types, all_eval_matrix)

