import logging
import torch
from argparse import ArgumentParser, FileType

from src.core.constant import SplitMethodType

parser = ArgumentParser()
'''
Basic arguments
'''
parser.add_argument("--batch_size", type=int, default=100)
parser.add_argument("--max_time", type=float, default=500)
parser.add_argument("--min_time", type=float, default=1)
parser.add_argument("--min_weight", type=float, default=1e-3)
parser.add_argument("--shift", type=float, default=10.0)
parser.add_argument("--trace_path", type=str, default="../../test/data/trace")
parser.add_argument("--graph_path", type=str, default="../../test/data/graph")
parser.add_argument("--graph_raw_path", type=str, default=None,
                    help='Path to raw model graph files. Overrides ~/testlibs/Testlibs/modelgraph/{lib}/')
parser.add_argument("--checkpoint_path", type=str, default="../gcn/model_checkpoint")
parser.add_argument("--classical_model_path", type=str, default="../classical/result")
parser.add_argument("--classical_feature_path", type=str, default="../classical/result")
parser.add_argument("--ignore_ties", type=bool, default=True)
parser.add_argument("--lib", type=str, default="allnlp")
parser.add_argument("--max_instance_mb_size", type=float, default=0.1)
parser.add_argument("trace_files", nargs='*', help='Path to all trace files separated by a space',
                        default = [])
parser.add_argument("--split_method", type=int, default=1)
parser.add_argument("--threshold", type=float, default=0.5)
parser.add_argument("--roc", action='store_true', default=False)
parser.add_argument("--roc_step", type=float, default=0.025)
parser.add_argument("--output_model_file", type=str, default="classical")
parser.add_argument("--cross_validation", action='store_true', default=False)
parser.add_argument("--cv_round", type=int, default=10)
parser.add_argument("--cv_fold", type=int, default=5)
parser.add_argument("--in_cv", type=bool, default=False)
parser.add_argument("--cv_checkpoint_path", type=str, default="checkpoint")


'''
    CRITICAL = 50
    FATAL = CRITICAL
    ERROR = 40
    WARNING = 30
    WARN = WARNING
    INFO = 20
    DEBUG = 10
    NOTSET = 0
'''
parser.add_argument("--log_level", type=int, default=logging.CRITICAL)

'''
    GCN arguments
'''
use_cuda = torch.cuda.is_available()

parser.add_argument("--cuda", type=bool, default=use_cuda)
parser.add_argument("--dropout", type=float, default=0.1) # 0.1
parser.add_argument("--use_bias", type=bool, default=True)
parser.add_argument("--train_proportion_per_class", type=float, default=0.35) # 0.35
parser.add_argument("--validation_proportion", type=float, default=0.2) # 0.2
parser.add_argument("--test_proportion", type=float, default=0.1) # 0.1
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--weight_decay", type=float, default=5e-3)
parser.add_argument("--patience", type=int, default=100)
parser.add_argument("--epochs", type=int, default=5000)
parser.add_argument("--use_early_stopping", type=bool, default=True)
parser.add_argument("--multiple_runs", type=bool, default=False)
parser.add_argument("--num_of_runs", type=int, default=100)
parser.add_argument("--follow_paper", type=bool, default=True)
parser.add_argument("--num_c_features", type=int, default=2)
parser.add_argument("--num_v_features", type=int, default=4)
parser.add_argument("--num_o_features", type=int, default=2)
parser.add_argument("--num_p_features", type=int, default=156)
parser.add_argument("--embed_dim", type=int, default=40)
parser.add_argument("--reload", type=bool, default=True)
parser.add_argument("--load_missing", action='store_true', default=False)
parser.add_argument("--checkpoint_save_freq", type=int, default=50)
parser.add_argument("--load_from_checkpoint", type=bool, default=False)
parser.add_argument("--loss_function_type", type=int, default=1)
parser.add_argument("--loss_blend_ratio", type=float, default=0.3)
parser.add_argument("--with_global_features", action='store_true', default=False)

'''
    Classical classifiers' arguments
'''
parser.add_argument("--feature_file", action="store", type=str,
                    help='Name of the feature file', default="feature_allminlp.dat")
parser.add_argument("--feature_path", action="store", type=str,
                    help='Path to the feature file', default="../../test/data/feature")
parser.add_argument("--names", nargs='+', help='Names to be used in legend. Default is to use file name')
parser.add_argument("--t", nargs='+', help='Type of learning task binary_classification',
                    default="binclass")
parser.add_argument("-m", "--min-val", action="store", type=float,
                        help="All metric values less than --min-val are "
                             "replaced by --min-val. (Default: 0.01)",
                        default=0.01)
parser.add_argument("-M", "--max-val", action="store", type=float,
                        help="All metric values greater than --max-val are "
                             "considered failures. Set to timelimit used in "
                             "tests (Default: 500)")
parser.add_argument("--tp", "--test-percent", action="store", type=float,
                        help="Percentage of test instances. (Default: 0.3)",
                        default=0.3)
parser.add_argument("--w", "--weight", action="store", type=float,
                        help="Weight of the positive class. (Default: 0)",
                        default=0)
parser.add_argument("--d", "--delta", action="store", type=float,
                        help="Delta of the positive class. (Default: 0)",
                        default=0)
parser.add_argument("--extra_id", type=int, default=393)
parser.add_argument("--extra_column", type=str, default='n_pre')
parser.add_argument("--min_id", type=int, default=2)
parser.add_argument("--max_id", type=int, default=157)
parser.add_argument("--abnormal_value", type=int, default=-1)
parser.add_argument("--docheck", action='store_true', default=False)
parser.add_argument("--dosgmClip", type=bool, default=True)
parser.add_argument("--filterFeature", type=bool, default=True)
parser.add_argument("--abs_sta_gap", type=float, default=1e-3)
parser.add_argument("--rel_sta_gap", type=float, default=1e-3)
parser.add_argument("--train_method", type=str, default='RF') # LR, SVM, RF, NN
parser.add_argument("--showRFgraph", action='store_true', default=False)
parser.add_argument("--tree2Code", action='store_true', default=False)
parser.add_argument("--keepNaive", action='store_true', default=False)
parser.add_argument("--disableGridSearch", action='store_true', default=False)
parser.add_argument("--num_grids", type=int, default=20)
parser.add_argument("--only_show_best_model", action='store_true', default=False)
parser.add_argument("--save_model", action='store_true', default=False)
parser.add_argument("--output_feature_file", type=str, default="dataset.csv")
parser.add_argument("--use_class_weight", action='store_true', default=False)
parser.add_argument("--class_weights", type=str, default=None)
parser.add_argument("--latest_checkpoint", type=str, default=None)
parser.add_argument("--alamo_print", type=int, default=0)
parser.add_argument("--default_trace_file", type=str, default=None)
parser.add_argument("--pca_variance_threshold", type=float, default=0.90)
parser.add_argument("--disablePCA", action='store_true', default=False)

config = parser.parse_args()

if config.only_show_best_model:
    config.showRFgraph = True
    config.tree2Code = True
    config.disableGridSearch = True
else:
    config.showRFgraph = False
    config.tree2Code = False
config.split_method = SplitMethodType(config.split_method)

logging.basicConfig(level=config.log_level,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S')

