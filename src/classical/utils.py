from logging import DEBUG

# %%
import pandas as pd
import numpy as np
import itertools
import csv
import pydotplus
import matplotlib.pyplot as plt
import os
import dill
import re

from future.backports.datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Build model
# import skmultilearn
# ML Packages
from sklearn.metrics import hamming_loss
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn import svm
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
# from skmultilearn.problem_transform import BinaryRelevance
# from skmultilearn.problem_transform import ClassifierChain
# from skmultilearn.problem_transform import LabelPowerset
# from skmultilearn.adapt import MLkNN
from sklearn.model_selection import train_test_split
from sklearn import tree
from sklearn.tree import export_text
from sklearn.model_selection import GridSearchCV

from src.alamo.alamoapi import AlamoModel
from src.core.constant import LARGE, INFTY
from src.core.argparser import logging
from src.alamo import almain as alamo, almplot

# %%
def sgm(config, vec):
    vvec = []
    for v in vec:
        if config.dosgmClip:
            vvec.append(min(max(v, -1e3), 1e3))
        else:
            vvec.append(vec)
    l = len(vvec)
    shift = max(0.0, -min(vvec)) + 10.0
    res = 1.0
    for v in vvec:
        res *= (v + shift) ** (1.0 / l)
    res = res - shift
    return res


# %%
def sgm_shift(config, vec, shift):
    vvec = []
    for v in vec:
        if config.dosgmClip:
            vvec.append(min(max(v, -1e3), 1e3))
        else:
            vvec.append(vec)
    l = len(vvec)
    res = 1.0
    for v in vvec:
        res *= (v + shift) ** (1.0 / l)
    res = res - shift
    return res


# %%
def calculate_score(x, y, shift):
    res = 1.0
    for i in range(len(x)):
        res *= (1.0 + y[i] / (x[i] + shift))
    return res - 1.0


# %%
def ana_extra(config, traces, files, p0, p1):
    sta0 = []
    for prob in p0:
        try:
            v = float(traces[files[0]].loc[prob, 'extra'])
        except:
            v = config.abnormal_value
        sta0.append(v)
    sta1 = []
    for prob in p1:
        try:
            v = float(traces[files[1]].loc[prob, 'extra'])
        except:
            v = config.abnormal_value
        sta1.append(v)
    if config.log_level <= logging.DEBUG:
        print(sta0)
        print(sta1)
    cnt = 0
    for e in sta1:
        if e >= 1:
            cnt += 1
    if config.log_level <= logging.DEBUG:
        print(">>> The average value of {0} for two versions are: {1}, {2}".format(config.extra_column, np.mean(sta0),
                                                                                   np.mean(sta1)))


# %%
def ana_all_attr(config, feature_map, traces, files, all_problems, maskOffFeatures, p0, p1):
    allgap = {}
    for i in range(config.min_id, config.max_id):
        if i in maskOffFeatures:
            continue
        # print(i, featureMap.get(str(i)))
        # attr = '_'.join(["attr", featureMap.get(str(i))])
        attr = feature_map.get(str(i))
        sta0 = []
        for prob in p0:
            try:
                v = float(traces[files[0]].loc[prob, attr])
            except:
                v = config.abnormal_value
            sta0.append(v)
        sta1 = []
        for prob in p1:
            try:
                v = float(traces[files[1]].loc[prob, attr])
            except:
                v = config.abnormal_value
            sta1.append(v)
        m0 = sgm(config, sta0)
        m1 = sgm(config, sta1)
        absgap = abs(m0 - m1)
        relgap = absgap / abs(m1) if m1 > 1e-6 else absgap
        if config.filterFeature:
            if absgap > config.abs_sta_gap and relgap > config.rel_sta_gap:
                allgap[i] = max(absgap, relgap)
                if config.log_level <= logging.DEBUG:
                    print(">>> The average value of {0} for two versions are: {1}, {2}".format(attr, m0, m1))
        else:
            allgap[i] = max(absgap, relgap)
    sortedgap = dict(sorted(allgap.items(), key=lambda item: item[1], reverse=True))
    if config.log_level <= logging.CRITICAL:
        print(">>> Found {0} features that varies the most between two versions".format(len(sortedgap.keys())))

    if not config.filterFeature:
        features = []
        for i in sortedgap.keys():
            features.append(feature_map.get(str(i)))
    else:
        # filter features that are not static model statistics
        features = []
        for i in sortedgap.keys():
            keep = True
            vs = {}
            for file in files:
                vs[file] = []
            for prob in all_problems:
                try:
                    # v0 = float(traces[files[0]].loc[prob, '_'.join(["attr", featureMap.get(str(i))])])
                    v0 = float(traces[files[0]].loc[prob, feature_map.get(str(i))])

                except:
                    v0 = config.abnormal_value
                try:
                    # v1 = float(traces[files[1]].loc[prob, '_'.join(["attr", featureMap.get(str(i))])])
                    v1 = float(traces[files[1]].loc[prob, feature_map.get(str(i))])
                except:
                    v1 = config.abnormal_value
                if v0 != v1:
                    # print('inconsistency', prob, i, v0, v1)
                    keep = False
            if keep:
                features.append(feature_map.get(str(i)))
        if config.log_level <= logging.CRITICAL:
            print(">>> Filtered {0} valid features for classification".format(len(features)))

    return features

def performPCA (data, variance_threshold):
    """
    Apply PCA on a DataFrame.

    Parameters:
    - data: pd.DataFrame - The input DataFrame where each column is a feature.
    - n_components: int - Number of principal components to retain.

    Returns:
    - pd.DataFrame - Transformed DataFrame with principal components.
    """
    # Standardize the data
    scaler = StandardScaler()
    standardized_data = scaler.fit_transform(data)

    # Apply PCA
    pca = PCA(n_components=variance_threshold)
    principal_components = pca.fit_transform(standardized_data)

    # Explained variance (eigenvalues) for each principal component
    print("Explained variance (eigenvalues) of each principal component:")
    print(pca.explained_variance_)

    # Percentage of variance explained by each principal component
    print("\nExplained variance ratio (coverage) of each principal component:")
    print(pca.explained_variance_ratio_)

    # Cumulative explained variance
    print("\nCumulative explained variance:")
    print(pca.explained_variance_ratio_.cumsum())

    # Principal components (coefficients of the original features in each component)
    print("\nPrincipal components (each row corresponds to a component):")
    print(pca.components_)

    # Additional option: Singular values (for each component, the square root of the eigenvalues)
    print("\nSingular values of each component:")
    print(pca.singular_values_)

    loadings = pd.DataFrame(pca.components_, columns=list(data.columns),
                            index=[f"PC{i + 1}" for i in range(len(pca.components_))])

    # Display top features for each component
    n_top_features = 10  # Number of top features to display per component
    for pc in loadings.index:
        print(f"\nTop {n_top_features} features for {pc}:")
        top_features = loadings.loc[pc].abs().sort_values(ascending=False).head(n_top_features)
        for feature, loading in top_features.items():
            print(f"{feature}: {loading:.4f}")

    # Create a DataFrame with the principal components
    columns = [f'PC{i + 1}' for i in range(principal_components.shape[1])]
    pca_df = pd.DataFrame(principal_components, columns=columns, index=data.index)
    num_components = pca.n_components_

    return pca_df, num_components

def labelProb(config, t0, t1):
    tt0 = min(config.max_time, t0)
    tt1 = min(config.max_time, t1)
    bestTime = min(tt0, tt1)
    worstTime = max(tt0, tt1)
    if worstTime <= config.min_time or bestTime >= config.max_time or worstTime <= 1.1 * bestTime:
        return 0
    if tt1 <= 1.1 * bestTime:
        return 1
    elif tt0 <= 1.1 * bestTime:
        return -1
    else:
        return 0

def normalize(vector):
    # Calculate the magnitude of the vector
    magnitude = np.linalg.norm(vector)

    # Check if the magnitude is not zero to avoid division by zero
    if magnitude != 0:
        # Normalize the vector by dividing each component by the magnitude
        normalized_vector = vector / magnitude
        return normalized_vector, magnitude
    else:
        # If the magnitude is zero, return the original vector (avoid division by zero)
        return vector, 1.0

def outputFeature(config, traces, files, all_problems, features):
    row = []
    res = {}
    magnitudes = {}
    for i in features:
        res['_'.join(['fea', str(i)])] = []
    res['Label_1'] = []
    res['Label_-1'] = []
    res['Label_0'] = []
    for prob in all_problems:
        try:
            label = labelProb(config, float(traces[files[0]].loc[prob, "time"]), float(traces[files[1]].loc[prob, "time"]))
        except:
            print(traces[files[0]].loc[prob], traces[files[1]].loc[prob])
        if label == 0:
            if not config.keepNaive:
                continue
            else:
                res['_'.join(['Label', str(1)])].append(0)
                res['_'.join(['Label', str(-1)])].append(0)
                res['_'.join(['Label', str(label)])].append(1)
        for i in features:
            # v = traces[files[0]].loc[prob, '_'.join(["attr", str(i)])]
            v = traces[files[0]].loc[prob, i]
            try:
                v = float(v)
                v = min(max(v, -LARGE), LARGE)
            except:
                v = LARGE
            res['_'.join(['fea', str(i)])].append(v)
        if label != 0:
            res['_'.join(['Label', str(label)])].append(1)
            res['_'.join(['Label', str(-label)])].append(0)
            res['_'.join(['Label', str(0)])].append(0)
        row.append(prob)
    for i in features:
        vec = res['_'.join(['fea', str(i)])]
        res['_'.join(['fea', str(i)])], magnitude = normalize(vec)
        magnitudes['_'.join(['fea', str(i)])] = magnitude

    if config.disablePCA:
        final_features = pd.DataFrame(data=res, index=row)
        feature_keys = ['_'.join(['fea', str(i)]) for i in features]
    else:
        this_features = pd.DataFrame(data=res, index=row)
        # Drop the final labels
        drop_columns = ['Label_1', 'Label_-1', 'Label_0']
        dropped_data = this_features[drop_columns]
        this_features = this_features.drop(columns=drop_columns)
        final_features, n_features = performPCA(this_features, variance_threshold=config.pca_variance_threshold)
        # Append the labels back to the feature matrix
        final_features = pd.concat([final_features, dropped_data], axis=1)
        feature_keys = ['PC'+str(i+1) for i in range(n_features)]
        print(">>> PCA output {0} orthogonal features".format(n_features))

    folder_path = config.classical_model_path
    if not os.path.exists(folder_path):
        # Create the folder
        os.makedirs(folder_path)
    final_features.to_csv("{}/dataset.csv".format(folder_path))
    return final_features, magnitudes, feature_keys

'''
    Utility functions for visualizations
'''
def plotRF(RF, x_train, config):
    Estimators = RF.estimators_
    folder_path = config.classical_model_path
    for index, model in enumerate(Estimators):
        filename = "{}/RF_{}.pdf".format(folder_path, str(index))
        if not os.path.exists(folder_path):
            # Create the folder
            os.makedirs(folder_path)
        dot_data = tree.export_graphviz(model, out_file=None,
                                        feature_names=list(x_train.columns.values),
                                        class_names=['0', '1'],
                                        rounded=True, special_characters=True,
                                        precision=2, filled=True)
        graph = pydotplus.graph_from_dot_data(dot_data)
        graph.write_pdf(filename)

# Function to convert tree to if-else conditions
def transformTreeToCode(tree, feature_names, magnitudes):
    tree_ = tree.tree_
    # print(tree_)
    feature_name = [feature_names[i] for i in tree_.feature]

    def getThreshold(node):
        if node < 0:
            return
        name = feature_name[node]
        return tree_.threshold[node] * magnitudes[name]

    path = {}

    def recurse(node):
        # if node > 0 and (tree_.children_left[node] < 0 or tree_.children_right[node] < 0):
        #     return
        if node < 0:
            return
        name = feature_name[node]
        res = 0 if tree_.value[node][0][0] > tree_.value[node][0][1] else 1
        # print(f'Node {node}: class {res}')
        # print(node, tree_.children_left[node], tree_.children_right[node])
        threshold = tree_.threshold[node] * magnitudes[name]
        # print(f'if {name} <= {threshold}:')
        if res == 1:
            if tree_.children_left[node] < 0 or tree_.children_right[node] < 0:
                if "fort" not in path.keys():
                    path["fort"] = f'if (({path[node]})'
                else:
                    path["fort"] += f' \n $ .or. ({path[node]})'
                # print(f'\n {path[node]} -> {res}')
        # name = feature_name[tree_.children_left[node]]
        # threshold = getThreshold(tree_.children_left[node])
        # print(f'\n    L_Node {tree_.children_left[node]}: if {name} <= {threshold}:')
        # name = feature_name[tree_.children_right[node]]
        # threshold = getThreshold(tree_.children_right[node])
        # print(f'\n    R_Node {tree_.children_right[node]}: if {name} <= {threshold}:')

        name = feature_name[node]
        threshold = round(tree_.threshold[node] * magnitudes[name], 2)
        rname = name[4:]
        if node == 0:
            path[tree_.children_left[node]] = f'{rname} <= {threshold}'
        else:
            path[tree_.children_left[node]] = path[node] + f' \n $ .and. {rname} <= {threshold}'
        recurse(tree_.children_left[node])
        if node == 0:
            path[tree_.children_right[node]] = f'{rname} > {threshold}'
        else:
            path[tree_.children_right[node]] = path[node] + f' \n $ .and. {rname} > {threshold}'
        recurse(tree_.children_right[node])

    recurse(0)
    path["fort"] += ") \n $ v1 = v1 + 1"
    print(f'\n {path["fort"]}')

'''
    Utility functions for training
'''
def binaryClassify(config, traces, files, comb, inputs, output, magnitudes, model_config):
    # split data
    xx = comb[inputs]
    yy = comb[output]

    if config.in_cv:
        x_train = xx.iloc[comb.index.get_indexer(config.train_set)]
        x_test = xx.iloc[comb.index.get_indexer(config.test_set)]
        y_train = yy.iloc[comb.index.get_indexer(config.train_set)]
        y_test = yy.iloc[comb.index.get_indexer(config.test_set)]
    else:
        x_train, x_test, y_train, y_test = train_test_split(xx, yy, test_size=config.tp, random_state=42, stratify=yy)

    # print(comb.shape, y_train.shape, y_test.shape)
    # print('1-class ratio train: {0}'.format(np.count_nonzero(y_train)/len(y_train)))
    # print('1-class ratio test: {0}'.format(np.count_nonzero(y_test)/len(y_test)))
    # print("ytrain", np.array(y_train))
    score = 0
    class_weights = []
    for i in range(config.num_grids+1):
        class_weights.append({0: 1, 1: 0.1+(1.0-0.1)/config.num_grids*i})
    if config.train_method == 'LR':
        # Logistic regression
        if not config.disableGridSearch:
            parameters = {'penalty': ['l2', None], 'tol': [1e-3, 1e-4, 1e-5, 1e-6], 'class_weight': (class_weights)}
            clf = GridSearchCV(LogisticRegression(random_state = 0, max_iter=1000, solver='lbfgs'), parameters)
            LR = clf.fit(x_train, y_train.values.ravel())
        else:
            LR = LogisticRegression(random_state=0, solver='lbfgs', multi_class='ovr').fit(x_train, y_train.values.ravel())
            LR.fit(x_train, y_train.values.ravel())
        LR.predict(x_test)
        if config.log_level <= logging.INFO:
            print(LR.predict_proba(x_test))
        print("Logistic regression score: {0}".format(str(round(LR.score(x_test, y_test), 4))))
        if config.save_model:
            folder_path = config.classical_model_path
            file_path = "{}/{}.pkl.gz".format(config.classical_model_path, config.output_model_file)
            if not os.path.exists(folder_path):
                # Create the folder
                os.makedirs(folder_path)
            # Store object in compressed format
            with open(file_path, 'wb') as f:
                dill.dump(LR, f, protocol=4)
    elif config.train_method == 'SVM':
        # SVM
        if not config.disableGridSearch:
            parameters = {'kernel': ['linear', 'poly', 'rbf', 'sigmoid'], 'degree': [2, 3], 'gamma': ['scale', 'auto'], 'tol': [1e-3, 1e-4, 1e-5, 1e-6], 'class_weight': (class_weights)}
            clf = GridSearchCV(svm.SVC(), parameters)
            SVM = clf.fit(x_train, y_train.values.ravel())
        else:
            SVM = svm.SVC()
            SVM.fit(x_train, y_train.values.ravel())
        SVM.predict(x_test)
        # if config.log_level <= logging.INFO:
        print("SVM score: {0}".format(str(round(SVM.score(x_test, y_test), 4))))
        if config.save_model:
            folder_path = config.classical_model_path
            file_path = "{}/{}.pkl.gz".format(config.classical_model_path, config.output_model_file)
            if not os.path.exists(folder_path):
                # Create the folder
                os.makedirs(folder_path)
            # Store object in compressed format
            with open(file_path, 'wb') as f:
                dill.dump(SVM, f, protocol=4)
    elif config.train_method == 'RF':
        # Random forest
        if not config.disableGridSearch:
            parameters = {'n_estimators': [3,5,10], 'criterion': ['gini', 'entropy', 'log_loss'], 'max_depth': [3, 5, None],
                          'max_features': ['sqrt', 'log2', None], 'class_weight': (class_weights)}
            clf = GridSearchCV(RandomForestClassifier(random_state=0), parameters)
            RF = clf.fit(x_train, y_train.values.ravel())
        else:
            RF = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=0, class_weight=class_weights[0])
            RF.fit(x_train, y_train.values.ravel())
        if config.save_model:
            folder_path = config.classical_model_path
            file_path = "{}/{}.pkl.gz".format(config.classical_model_path, config.output_model_file)
            if not os.path.exists(folder_path):
                # Create the folder
                os.makedirs(folder_path)
            # Store object in compressed format
            with open(file_path, 'wb') as f:
                dill.dump(RF, f, protocol=4)
        y_res = RF.predict(xx)

        # Get probabilities for Class 1
        y_proba = RF.predict_proba(xx)[:, 1]
        # Adjust the decision threshold (higher threshold for being classified as class 1)
        threshold = config.threshold  # Example threshold
        if config.log_level <= logging.DEBUG:
            print(model_config['weight'], threshold)
        y_res = (y_proba > threshold).astype(int)

        if config.log_level <= logging.INFO:
            print(RF.predict_proba(x_test))
        print("Random forest score: {0}".format(str(round(RF.score(x_test, y_test), 4))))
        # score = RF.score(x_test, y_test)
        # return score
        correct = 0
        wrong = 0
        vecc = []
        vecw = []
        vecall = []
        vecori = []
        cnt1 = 0
        cnt0 = 0
        # print('a', y_test['Label_1'].values)
        # print('b', y_res)
        for i in range(len(y_res)):
            if y_res[i] == 1:
                prob = list(yy.index)[i]
                vecori.append(float(traces[files[1]].loc[prob, 'time']))
                if yy['Label_1'].values[i] == 1:
                    correct += 1
                    if config.disableGridSearch and config.log_level <= DEBUG:
                        print("Correct prediction:", prob)
                    # print(y_test.index[i])
                    vecc.append(float(traces[files[0]].loc[prob, 'time']) - float(traces[files[1]].loc[prob, 'time']))
                    vecall.append(float(traces[files[0]].loc[prob, 'time']) - float(traces[files[1]].loc[prob, 'time']))
                else:
                    wrong += 1
                    vecw.append(float(traces[files[1]].loc[prob, 'time']) - float(traces[files[0]].loc[prob, 'time']))
                    vecall.append(
                        -float(traces[files[1]].loc[prob, 'time']) - float(traces[files[0]].loc[prob, 'time']))
            if yy['Label_1'].values[i] == 1:
                cnt1 += 1
        # if config.log_level >= 30:
        #     print('vecc', vecc)
        #     print('vecw', vecw)
        #     print('vecall', vecall)
        score = calculate_score(vecori, vecall, 2 * config.max_time)
        if config.log_level <= DEBUG:
            print("Random forest 1-class score: correct {0}/{2} v.s. wrong {1}/{3}".format(correct, wrong, cnt1, len(y_res)-cnt1))
            # print("Random forest time improvement {0} v.s. deterioration {1}".format(sgm(vecc), sgm(vecw)))
            # score = sgm_shift(vecall, 2*maxTime)
            print("Random forest time improvement {0}".format(score))

        if config.showRFgraph:
            plotRF(RF, x_train, config)
        if score > 0 and config.tree2Code:
            print(f'>>> Fortran code for predicting the positive class:')
            for i in range(len(RF.estimators_)):
                # print("Print tree code for estimator {}".format(i))
                transformTreeToCode(RF.estimators_[i], inputs, magnitudes)
            # tree_rules_text = export_text(RF.estimators_[0], feature_names=inputs)
            # print(tree_rules_text)
    elif config.train_method == 'NN':
        # Neural network
        if not config.disableGridSearch:
            parameters = {'activation': ['identity', 'logistic', 'tanh', 'relu'],# 'hidden_layer_sizes': ((3, 2), (5, 2), (10, 2)),
                          # 'learning_rate': ['constant', 'invscaling', 'adaptive'],
                          'tol': [1e-3, 1e-4, 1e-5, 1e-6]}
            clf = GridSearchCV(MLPClassifier(alpha=1e-5, hidden_layer_sizes=(5, 2), random_state=1, max_iter=10000), parameters)
            NN = clf.fit(x_train, y_train.values.ravel())
        else:
            NN = MLPClassifier(solver='lbfgs', alpha=1e-5, hidden_layer_sizes=(5, 2), random_state=1, max_iter=10000)
            NN.fit(x_train, y_train.values.ravel())
        NN.predict(x_test)
        if config.log_level <= logging.INFO:
            print(NN.predict_proba(x_test))
        print("Neural network score: {0}".format(str(round(NN.score(x_test, y_test), 4))))
        if config.save_model:
            folder_path = config.classical_model_path
            file_path = "{}/{}.pkl.gz".format(config.classical_model_path, config.output_model_file)
            if not os.path.exists(folder_path):
                # Create the folder
                os.makedirs(folder_path)
            # Store object in compressed format
            with open(file_path, 'wb') as f:
                dill.dump(NN, f, protocol=4)
    elif config.train_method == 'ALAMO':
        x_train_arr = np.array(x_train)
        # ALAMO does not accept column with equal numbers
        epsilon = 1e-8
        for col in range(x_train_arr.shape[1]):
            if np.min(x_train_arr[:, col]) == np.max(x_train_arr[:, col]):
                x_train_arr[0, col] += epsilon
        if not config.disableGridSearch:
            alamo_models = []
            alamo_models.append(alamo.doalamo(x_train_arr, y_train.values.ravel(), maxtime=3600, print_to_screen=config.alamo_print,
                                              logfcns=1, expfcns=1, monomialpower=[0.5, 1, 2, 3, -0.5, -1, -2, -3],
                                              multi2power=[0.5, 1, 2, 3, -0.5, -1, -2, -3],
                                              multi3power=[0.5, 1, 2, 3, -0.5, -1, -2, -3],
                                              ratiopower=[0.5, 1, 2, 3, -0.5, -1, -2, -3], sinfcns=1, cosfcns=1,
                                            almFileName=datetime.now().strftime("%H%M%S")))
            alamo_models.append(alamo.doalamo(x_train_arr, y_train.values.ravel(), maxtime=100, print_to_screen=config.alamo_print, linfcns=1, logfcns=1,
                                   constant=1, expfcns=1, monomialpower=[2, 3], almFileName=datetime.now().strftime("%H%M%S")))
            alamo_models.append(
                alamo.doalamo(x_train_arr, y_train.values.ravel(), maxtime=100, print_to_screen=config.alamo_print, linfcns=1,
                              constant=1, monomialpower=[2, 3], almFileName=datetime.now().strftime("%H%M%S")))
            alamo_models.append(
                alamo.doalamo(x_train_arr, y_train.values.ravel(), maxtime=100, print_to_screen=config.alamo_print, linfcns=1,
                              constant=1, monomialpower=[2], almFileName=datetime.now().strftime("%H%M%S")))
            alamo_models.append(
                alamo.doalamo(x_train_arr, y_train.values.ravel(), maxtime=100, print_to_screen=config.alamo_print, linfcns=1,
                              constant=1, monomialpower=[2], multi2power=[1], almFileName=datetime.now().strftime("%H%M%S")))
            alamo_models.append(
                alamo.doalamo(x_train_arr, y_train.values.ravel(), maxtime=100, print_to_screen=config.alamo_print, linfcns=1,
                              constant=1, monomialpower=[2], ratiopower=(1), multi2power=[1], almFileName=datetime.now().strftime("%H%M%S")))
            best_score = -INFTY
            best_model = None
            for result in alamo_models:
                if result['other']['return_code'] != 0:
                    # logging.error("ALAMO failed and reported error code {}".format(result['other']['return_code']))
                    continue
                res = result['out']['Z1']['model_fun']
                alamo_model = AlamoModel(res)
                y_pred = alamo_model.predict(np.array(x_test))
                threshold = config.threshold
                binary_predictions = (np.array(y_pred) >= threshold).astype(int)
                score = accuracy_score(y_test.values.ravel(), binary_predictions)
                if score > best_score:
                    best_score = score
                    best_model = alamo_model
                    # formula = result['out']['Z1']['model_str']
                    # pattern = re.compile(r'X\d+')
                    # variables = pattern.findall(formula)
                    # alias = [inputs[int(var.split('X')[1])].split('fea_')[1] for var in variables]
                    # scaling_factors = [1.0/magnitudes['fea_'+a] for a in alias]
                    # variable_to_scaled_alias = {var: f"{scaling_factor} * {alias}" for var, alias, scaling_factor in
                    #                             zip(variables, alias, scaling_factors)}
                    # pattern = re.compile('|'.join(re.escape(key) for key in variable_to_scaled_alias.keys()))
                    # replaced_formula = pattern.sub(lambda match: variable_to_scaled_alias[match.group()], formula)
                    # cleaned_formula = re.sub(r'\s*[*]\s*', '*', replaced_formula).strip()
                    # print("Update the best ALAMO model: {}".format(cleaned_formula))
            score = best_score
            alamo_model = best_model
        else:
            result = alamo.doalamo(x_train_arr, y_train.values.ravel(), print_to_screen=config.alamo_print, linfcns=1, logfcns=1,
                                   constant=1, expfcns=1, monomialpower=[2, 3], keep_alm_file=True, keep_lst_file=True)
            if result['other']['return_code'] != 0:
                logging.error("ALAMO failed and reported error code {}".format(result['other']['return_code']))
                return score
            res = result['out']['Z1']['model_fun']
            alamo_model = AlamoModel(res)
            y_pred = alamo_model.predict(np.array(x_test))
            threshold = config.threshold
            binary_predictions = (np.array(y_pred) >= threshold).astype(int)
            score = accuracy_score(y_test.values.ravel(), binary_predictions)

        print("ALAMO score: {}".format(score))
        if config.save_model:
            folder_path = config.classical_model_path
            file_path = "{}/{}.pkl.gz".format(config.classical_model_path, config.output_model_file)
            if not os.path.exists(folder_path):
                # Create the folder
                os.makedirs(folder_path)
            # Store object in compressed format
            with open(file_path, 'wb') as f:
                dill.dump(alamo_model, f, protocol=4)        # almplot.almplot(result)

    return score

'''
    Utility functions for data preparation
'''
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
                feature[feature_map[k]].append(res[kk])
            row.append(res[1])
    # store features in a separate structure
    all_features = pd.DataFrame(data=feature, index=row)
    return feature_map, all_features

# %%
def readTraceFile(config, files, feature_map, all_features):
    traces = {}
    stats_key = ['time', 'iter', 'LB', 'UB', 'nvar', 'ncons', 'n', 'extra']
    all_problems = []
    all_trace_files = files
    all_trace_files.append(config.default_trace_file)
    for file in all_trace_files:
        print("Reading trace file: {0}".format(file))
        h = 21
        with open("{}/{}".format(config.trace_path, file), 'r') as fr:
            input = {}
            row = []
            outcol = stats_key
            outid = [15, 11, 6, 7, 3, 2, 5, config.extra_id]
            for i in range(0, len(outcol)):
                input[outcol[i]] = []
            for i in range(config.min_id, config.max_id):
                # if i in maskOffFeatures:
                #     continue
                input[feature_map.get(str(i))] = []

            for line in fr.readlines():
                res = line.split(',')
                if len(res) < h:
                    continue
                probname = res[h + 1]
                if not all_features.index.__contains__(probname):
                    continue
                all_problems.append(probname)
                row.append(probname)
                #   check if the extra column is chosen correctly
                if config.docheck:
                    checkExtra(res, config.extra_id, config.extra_column)
                for i in range(len(outcol)):
                    input[outcol[i]].append(res[h + outid[i]])
                for i in range(config.min_id, config.max_id):
                    # if i in maskOffFeatures:
                    #     continue
                    input[feature_map.get(str(i))].append(all_features.loc[probname, feature_map.get(str(i))])
                    # input['_'.join(["attr", featureMap.get(str(i))])].append(res[h+i])

        df = pd.DataFrame(data=input, index=row)
        traces[file] = df
    config.trace_files = all_trace_files[:2]
    return (traces, set(all_problems))

# %%
def checkExtra(res, extra_id, extra_column):
    h = 21
    probname = res[h + 1]
    value = res[h + extra_id]
    print("{0}-{1}:{2}".format(probname, extra_column, value))

def load_model(config):
    file_name = "{}.pkl.gz".format(config.output_model_file)
    path = "{}/{}".format(config.classical_model_path, file_name)
    model = None
    logging.critical(f">>> Loading random forest model from {path}")
    # Load object from compressed format
    with open(path, 'rb') as f:
        model = dill.load(f)
    logging.info(f"Checkpoint loaded from {path}")
    return model

def loadBatchData(batch_problems, config):
    file_path = "{}/{}".format(config.classical_feature_path, config.output_feature_file)
    df = pd.read_csv(file_path)
    matching_indices = df[df['Unnamed: 0'].isin(batch_problems)].index.tolist()
    features = df.iloc[matching_indices]
    not_found_probs = [prob for prob in batch_problems if prob not in df['Unnamed: 0'].values]
    return features, not_found_probs
