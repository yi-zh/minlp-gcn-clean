from enum import Enum

class NodeType(Enum):
    VARIABLE = 1
    CONSTRAINT = 2
    OPERATOR = 3

class OperatorType(Enum):
    SUM = 1
    MULTIPLY = 2
    DIVIDE = 3
    LOG = 4
    POWER = 5
    MONOMIAL = 6

class SenseType(Enum):
    LE = 1
    GE = 2
    EQ = 3
    RG = 4

class VariableType(Enum):
    BINARY = 1
    INTEGER = 2
    CONTINUOUS = 3

class ParserStage(Enum):
    VAR = "$V"
    CONS = "$C"
    OPERA = "$O"

class SideType(Enum):
    UPPER = 1
    LOWER = -1

class LayoutType(Enum):
    SPRING = 1
    MULTIPARTITE = 2

class AlgorithmType(Enum):
    DEFAULT_CLASS_ONE = -3
    DEFAULT_CLASS_ZERO = -2
    BEST = -1
    CONSTANT = 0
    RF = 1
    SVM = 2
    NN = 3
    LR = 4
    GCN_VCO = 5
    GCN_VCOP = 6
    ALAMO = 7

class SplitMethodType(Enum):
    PYGCN = 0
    ARXIV = 1
    SKMULTILEARN = 2

class ClassificationEvalMatrix(Enum):
    SENSITIVITY = 0
    SPECIFICITY = 1
    POSITIVE_PREDICTIVE_VALUE = 2
    NEGATIVE_PREDICTIVE_VALUE = 3
    PRECISION = 4
    RECALL = 5
    POSITIVE_LIKELIHOOD_RATIO = 6
    NEGATIVE_LIKELIHOOD_RATIO = 7
    YOUDEN_INDEX = 8
    MATTHEWS_CORRELATION = 9
    F1 = 10
    SCALED_TIME = 11
    FPR = 12
    TPR = 13
    ROC = 14
    AUC = 15
    ACCURACY = 16

confidence_zscore_map = {
            50: 0.674,
            68: 1.000,
            80: 1.282,
            85: 1.440,
            90: 1.645,
            95: 1.960,
            98: 2.326,
            99: 2.576,
            99.5: 2.807,
            99.9: 3.291
        }

INFTY = 1e50
LARGE = 1e10