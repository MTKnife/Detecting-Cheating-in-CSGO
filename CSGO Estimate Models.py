from configparser import ConfigParser
import json
from os import path
import pickle

import numpy as np
from pandas import DataFrame, read_csv, Series
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from statsmodels.discrete.discrete_model import Logit


# Read in constants.

# If there's no "config.ini", read in the default configuration instead.
CONFIG = ConfigParser()
CONFIG.read("config.ini")
if len(CONFIG) == 1:
    CONFIG.read("default_config.ini")

DATA_DIR = CONFIG["Data paths"]["data dir"]
CLEANED_DATA_FILENAME = CONFIG["Data paths"]["cleaned data"]
CLEANED_DATA_PATH = path.join(DATA_DIR, CLEANED_DATA_FILENAME)
TRAIN_INDEX_FILENAME = CONFIG["Data paths"]["training index"]
TRAIN_INDEX_PATH = path.join(DATA_DIR, TRAIN_INDEX_FILENAME)
TRAIN_VAL_INDEX_FILENAME = CONFIG["Data paths"]["training with validation index"]
TRAIN_VAL_INDEX_PATH = path.join(DATA_DIR, TRAIN_VAL_INDEX_FILENAME)
VAL_INDEX_FILENAME = CONFIG["Data paths"]["validation index"]
VAL_INDEX_PATH = path.join(DATA_DIR, VAL_INDEX_FILENAME)
TEST_INDEX_FILENAME = CONFIG["Data paths"]["test index"]
TEST_INDEX_PATH = path.join(DATA_DIR, TEST_INDEX_FILENAME)

ACC_PREFIX = CONFIG["Data definitions"]["accuracy prefix"]
USE_PREFIX = CONFIG["Data definitions"]["use prefix"]
IMP_ACC_PREFIX = CONFIG["Data definitions"]["imputed accuracy prefix"]
Y_LABEL = CONFIG["Data definitions"]["Y"]

MIN_TREES = int(CONFIG["Hyperparameters"]["minimum trees"])
MAX_TREES = int(CONFIG["Hyperparameters"]["maximum trees"])
MIN_BOOST_PARAM = int(CONFIG["Hyperparameters"]["minimum nodes or depth"])
MAX_BOOST_PARAM = int(CONFIG["Hyperparameters"]["maximum nodes or depth"])

OUTPUT_DIR = CONFIG["Output paths"]["output dir"]
MODELS_FILENAME = CONFIG["Output paths"]["models"]
MODELS_PATH = path.join(OUTPUT_DIR, MODELS_FILENAME)
RESULTS_FILENAME = CONFIG["Output paths"]["results"]
RESULTS_PATH = path.join(OUTPUT_DIR, RESULTS_FILENAME)
LOG_SUMMARY_FILENAME = CONFIG["Output paths"]["logit summary"]
LOG_SUMMARY_PATH = path.join(OUTPUT_DIR, LOG_SUMMARY_FILENAME)
PREDICTS_FILENAME = CONFIG["Output paths"]["predictions"]
PREDICTS_PATH = path.join(OUTPUT_DIR, PREDICTS_FILENAME)


# This function computes accuracy and recall. It takes two Series (Y-hat
# as "prediction" and Y as "actual") as inputs, and outputs two floats.

def compute_precision_recall(predicted, actual):

    positives = predicted[predicted == 1]
    compare = positives == actual[positives.index]
    values = compare.value_counts()
    precision = values[True] / (values[True] + values[False])

    positives = predicted[actual == 1]
    compare = positives == actual[positives.index]
    values = compare.value_counts()
    recall = values[True] / (values[True] + values[False])

    return precision, recall


#Read in the cleaned and recoded data.
CSGO = read_csv(CLEANED_DATA_PATH, index_col = 0)

# Split the data into test, training, and validation sets.
train, test = train_test_split(CSGO, test_size = 0.2)
train_val, validate = train_test_split(train, test_size = 0.25)

# Split the data into X and Y values.
X_train = train.drop(Y_LABEL, axis = 1)
X_test = test.drop(Y_LABEL, axis = 1)
X_train_val = train_val.drop(Y_LABEL, axis = 1)
X_validate = validate.drop(Y_LABEL, axis = 1)
Y_train = train[Y_LABEL]
Y_test = test[Y_LABEL]
Y_train_val = train_val[Y_LABEL]
Y_validate = validate[Y_LABEL]

# Initialize a results variable (to save to file later).
results = {}


# Estimate a simple logit model. Since the number of features is low
# compared to the sample size (that is, we have a high number of degrees
# of freedom), there's no need for regularization (or, to be truthful,
# separate training and test sets). This characteristic of the model also
# alows us to use the traditional implementation of logit, with a direct
# (and exact) solution via using matrix algebra.

# Use only the original columns (with 0's substituted for missing weapon
# accuracy data).
X_train_simple = \
    X_train.filter(regex=r"^(?!" + USE_PREFIX + "|" + IMP_ACC_PREFIX + ").*")
X_test_simple = \
    X_test.filter(regex=r"^(?!" + USE_PREFIX + "|" + IMP_ACC_PREFIX + ").*")

# Estimate the model.
logit_model = Logit(Y_train, X_train_simple)
logit_result = logit_model.fit()

# Calculate and output the results:

print("Logit Model\n")

# Output a model summary.
logit_summary = logit_result.summary()
print("Model Summary:")
print(logit_summary)
print("\n")

# Compute accuracy.
logit_predict_prob = Series(logit_result.predict(X_test_simple),
                            index = Y_test.index)
logit_predict = logit_predict_prob.apply(lambda x: 1 if x >= .5 else 0)
compare = logit_predict == Y_test
values = compare.value_counts()
logit_accuracy = values[True] / (values[True] + values[False])
print("Accuracy:  " + str(logit_accuracy))

# Compute precision and recall.
logit_precision, logit_recall = compute_precision_recall(logit_predict, Y_test)
print("Precision:  " + str(logit_precision))
print("Recall:  " + str(logit_recall))
print("\n\n")

# Add the results to "results".
results["simple logit"] = {"parameters": logit_result.params.to_dict(),
                    "accuracy": logit_accuracy,
                    "precision": logit_precision,
                    "recall": logit_recall}

# Estimate a logit model with weapon accuracy broken into imputed accuracy
# and dummies (weapon used or not used by the player in question).

# Drop the original weapon accuracy columns.
X_train_dummies = X_train.filter(regex=r"^(?!" + ACC_PREFIX + ").*")
X_test_dummies = X_test.filter(regex=r"^(?!" + ACC_PREFIX + ").*")

# Estimate the model. Here we have to shift to a gradient descent
# algorithm (an approximation), because direct solution fails due to a
# near-singular covariance matrix. We set C (inverse regularization
# strength) to infinity to eliminate regularization.
logit_dummies_model = LogisticRegression(C = np.inf, max_iter = 1000)
logit_dummies_result = logit_dummies_model.fit(X_train_dummies, Y_train)

# Calculate and output the results:

print("Logit Model with Dummies\n")

# Output parameters.
logit_dummies_parameters = Series(logit_dummies_result.coef_[0],
                                  index = X_train_dummies.columns)
print("Parameter Estimates:")
print(logit_dummies_parameters.to_string())
print("\n")

# Compute accuracy.
logit_dummies_accuracy = logit_dummies_result.score(X_test_dummies, Y_test)
print("Accuracy:  " + str(logit_dummies_accuracy))

# Compute precision and recall.
logit_dummies_predict = Series(logit_dummies_result.predict(X_test_dummies),
                              index = Y_test.index)
logit_dummies_precision, logit_dummies_recall = \
    compute_precision_recall(logit_dummies_predict, Y_test)
print("Precision:  " + str(logit_dummies_precision))
print("Recall:  " + str(logit_dummies_recall))
print("\n\n")

# Add the results to "results".
results["logit_dummies"] = {"parameters": logit_dummies_parameters.to_dict(),
                            "accuracy": logit_dummies_accuracy,
                            "precision": logit_dummies_precision,
                            "recall": logit_dummies_recall}


# Estimate a random forest model using only the original columns (with 0's
# substituted for missing weapon accuracy data).

# Estimate the model, using validation to determine the optimal number of
# trees. Note that there's no neeed for a validation set here, since the
# random forest algorithm already uses cross-validation, hence using a
# validation set doesn't improve the result (but it's still a little prone
# to overfitting at very high numbers of trees, which is why we use
# validation, albeit with the original training set rather than a
# validation set).

# Initialize the comparison value for validation.
best_accuracy = 0

# Vary the tuning parameter (number of trees) to find the best value for it.
for n in range(MIN_TREES, MAX_TREES):

    # Estimate a model, using out-of-bag samples to estimate
    # generalization error, and using all of the computer's cores.
    model = RandomForestClassifier(n_estimators = n, oob_score = True,
                                   n_jobs = -1)
    result = model.fit(X_train_simple, Y_train)

    # Calculate accuracy.
    accuracy = result.score(X_train_simple, Y_train)

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_result = result
        best_result_n = n

# Save the best result.
random_forest_result = best_result
random_forest_trees = best_result_n

# Calculate and output the results:

print("Random Forest Model\n")

# Output feature importances.
random_forest_importances = Series(random_forest_result.feature_importances_,
                                   index = X_train_simple.columns)
print("Number of Trees:  " + str(random_forest_trees))
print("\n")
print("Feature Importances:")
print(random_forest_importances.to_string())
print("\n")

# Compute accuracy.
random_forest_accuracy = random_forest_result.score(X_test_simple, Y_test)
print("Accuracy:  " + str(random_forest_accuracy))

# Compute precision and recall.
random_forest_predict = Series(random_forest_result.predict(X_test_simple),
                               index = Y_test.index)
random_forest_precision, random_forest_recall = \
    compute_precision_recall(random_forest_predict, Y_test)
print("Precision:  " + str(random_forest_precision))
print("Recall:  " + str(random_forest_recall))
print("\n\n")

# Add the results to "results".
results["random_forest"] = {"number of trees": random_forest_trees,
                            "importances": random_forest_importances.to_dict(),
                            "accuracy": random_forest_accuracy,
                            "precision": random_forest_precision,
                            "recall": random_forest_recall}


# Estimate a boosted decision tree model.

# We'll be using only the original columns (with 0's substituted for
# missing weapon accuracy data).  For this algorithm, we need a validation
# set.
X_train_val_simple = \
    X_train_val.filter(regex=r"^(?!" + USE_PREFIX + "|" + IMP_ACC_PREFIX + ").*")
X_validate_simple = \
    X_validate.filter(regex=r"^(?!" + USE_PREFIX + "|" + IMP_ACC_PREFIX + ").*")

# Estimate the model, using validation to determine the optimal max number
# of leaf nodes, or the max tree depth.  These are alternate approaches,
# meaning we can apply each separately, rather than trying each value of
# one with each value of the other.

# Initialize the comparison values for validation.
best_accuracy = 0
best_accuracy2 = 0

# Vary the tuning parameters (max number of leaf nodes and max tree depth)
# to find the best value for them.
for n in range(MIN_BOOST_PARAM, MAX_BOOST_PARAM):

    # Estimate a model for each tuning parameter.
    model = GradientBoostingClassifier(max_leaf_nodes = n, n_estimators = 200)
    model2 = GradientBoostingClassifier(max_depth = n - 1, n_estimators = 200)
    result = model.fit(X_train_val_simple, Y_train_val)
    result2 = model2.fit(X_train_val_simple, Y_train_val)

    accuracy = result.score(X_validate_simple, Y_validate)
    accuracy2 = result2.score(X_validate_simple, Y_validate)

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_result = result
        best_result_n = n

    if accuracy2 > best_accuracy2:
        best_accuracy2 = accuracy2
        best_result2 = result2
        best_result_n2 = n-1

# Save the best result for the first model.
boosted_tree_result = best_result
boosted_tree_max_nodes = best_result_n

# Calculate and output the results:

print("Boosted Decision True Tuned by Max Leaf Nodes\n")

# Output feature importances.
boosted_tree_importances = Series(boosted_tree_result.feature_importances_,
                                  index = X_train_val_simple.columns)
print("Max Leaf Nodes:  " + str(boosted_tree_max_nodes))
print("\n")
print("Feature Importances:")
print(boosted_tree_importances.to_string())
print("\n")

# Compute accuracy.
boosted_tree_accuracy = boosted_tree_result.score(X_test_simple, Y_test)
print("Accuracy:  " + str(boosted_tree_accuracy))

# Compute precision and recall.
boosted_tree_predict = Series(boosted_tree_result.predict(X_test_simple),
                              index = Y_test.index)
boosted_tree_precision, boosted_tree_recall = \
    compute_precision_recall(boosted_tree_predict, Y_test)
print("Precision:  " + str(boosted_tree_precision))
print("Recall:  " + str(boosted_tree_recall))
print("\n\n")

# Add the results to "results".
results["boosted_tree_1"] = {"max_leaf_nodes": boosted_tree_max_nodes,
                           "importances": boosted_tree_importances.to_dict(),
                           "accuracy": boosted_tree_accuracy,
                           "precision": boosted_tree_precision,
                           "recall": boosted_tree_recall}

# Save the best result for the second model.
boosted_tree_result2 = best_result2
boosted_tree_max_depth = best_result_n2

# Calculate and output the results:
print("Boosted Decision True Tuned by Max Tree Depth\n")

# Output feature importances.
boosted_tree_importances2 = Series(boosted_tree_result2.feature_importances_,
                                   index = X_train_val_simple.columns)
print("Max Leaf Nodes:  " + str(boosted_tree_max_depth))
print("\n")
print("Feature Importances:")
print(boosted_tree_importances2.to_string())
print("\n")

# Compute accuracy.
boosted_tree_accuracy2 = boosted_tree_result2.score(X_test_simple, Y_test)
print("Accuracy:  " + str(boosted_tree_accuracy2))

# Compute precision and recall.
boosted_tree_predict2 = Series(boosted_tree_result2.predict(X_test_simple),
                              index = Y_test.index)
boosted_tree_precision2, boosted_tree_recall2 = \
    compute_precision_recall(boosted_tree_predict2, Y_test)
print("Precision:  " + str(boosted_tree_precision2))
print("Recall:  " + str(boosted_tree_recall2))
print("\n\n")

# Add the results to "results".
results["boosted_tree_2"] = {"max_tree_depth": boosted_tree_max_depth,
                           "importances": boosted_tree_importances2.to_dict(),
                           "accuracy": boosted_tree_accuracy2,
                           "precision": boosted_tree_precision2,
                           "recall": boosted_tree_recall2}

# Save the results to disk as a JSON file.
json.dump(results, open(RESULTS_PATH, "w"))

# Save the simple logit model summary to disk as a pickle file (it can't
# be JSON serialized, hence can't be saved with the other results).
pickle.dump(logit_summary, open(LOG_SUMMARY_PATH, "wb"), 2)

# Save training, validation, and test indices to disk. Note that we save
# each index by writing its DataFrame with no columns and no column header
# row.
Y_train.to_csv(TRAIN_INDEX_PATH, columns = [], header = False)
Y_train_val.to_csv(TRAIN_VAL_INDEX_PATH, columns = [], header = False)
Y_validate.to_csv(VAL_INDEX_PATH, columns = [], header = False)
Y_test.to_csv(TEST_INDEX_PATH, columns = [], header = False)

# Save the models as a pickle file.
models = [logit_result, logit_dummies_result, random_forest_result,
          boosted_tree_result, boosted_tree_result2]
pickle.dump(models, open(MODELS_PATH, "wb"), 2)

# Create a matrix of probability predictions using X_test.  Note that the
# probabilities for the simple logit model were already computed, above,
# as part the computation of accuracy, precision, and recall.

logit_dummies_predict_prob = logit_dummies_result.predict_proba(X_test_dummies)
logit_dummies_predict_prob = [x for x in logit_dummies_predict_prob[:,1]]

random_forest_predict_prob = random_forest_result.predict_proba(X_test_simple)
random_forest_predict_prob = [x for x in random_forest_predict_prob[:,1]]

boosted_tree_predict_prob = boosted_tree_result.predict_proba(X_test_simple)
boosted_tree_predict_prob = [x for x in boosted_tree_predict_prob[:,1]]

boosted_tree_predict_prob2 = boosted_tree_result2.predict_proba(X_test_simple)
boosted_tree_predict_prob2 = [x for x in boosted_tree_predict_prob2[:,1]]

predict_matrix = DataFrame({"logit": logit_predict_prob,
                           "logit_dummies": logit_dummies_predict_prob,
                           "random_forest": random_forest_predict_prob,
                           "boosted_tree": boosted_tree_predict_prob,
                           "boosted_tree2": boosted_tree_predict_prob2},
                           index = Y_test.index)

# Save the predictions matrix to disk as a CSV.
predict_matrix.to_csv(PREDICTS_PATH)