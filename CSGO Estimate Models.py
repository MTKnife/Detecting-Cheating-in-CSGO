from __future__ import division
from os import chdir
from pandas import read_csv, Series, DataFrame
from sklearn.cross_validation import train_test_split
from statsmodels.discrete.discrete_model import Logit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import cPickle as pickle
import simplejson as json


# This function computes accuracy and recall.  It takes two Series (Y-hat as
# "prediction" and Y as "actual") as inputs, and outputs two floats.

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
CSGO = read_csv("data/CSGO.csv", index_col = 0)

# Split the data into test, training, and validation sets.
train, test = train_test_split(CSGO, test_size = 0.2)
train_val, validate = train_test_split(train, test_size = 0.25)

# Split the data into X and Y values.
X_train = train.drop("VACBanned", axis = 1)
X_test = test.drop("VACBanned", axis = 1)
X_train_val = train_val.drop("VACBanned", axis = 1)
X_validate = validate.drop("VACBanned", axis = 1)
Y_train = train["VACBanned"]
Y_test = test["VACBanned"]
Y_train_val = train_val["VACBanned"]
Y_validate = validate["VACBanned"]

# Initialize a results variable (to save to file later).
results = {}


# Estimate a simple logit model.  Since the number of features is low, there's
# no need for regularization (or, to be truthful, separate training and test
# sets).

# Use only the original columns (with 0's substituted for missing weapon 
# accuracy data).
X_train_simple = X_train.loc[:,"win_ratio":"total_games_owned"]
X_test_simple = X_test.loc[:,"win_ratio":"total_games_owned"]

# Estimate the model.
logit_model = Logit(Y_train, X_train_simple)
logit_result = logit_model.fit()

# Calculate and output the results:

print "Logit Model\n"

# Output a model summary.
logit_summary = logit_result.summary()
print "Model Summary:"
print logit_summary
print "\n"

# Compute accuracy.
logit_predict_prob = Series(logit_result.predict(X_test_simple),
                            index = Y_test.index)
logit_predict = logit_predict_prob.apply(lambda x: 1 if x >= .5 else 0)
compare = logit_predict == Y_test
values = compare.value_counts()
logit_accuracy = values[True] / (values[True] + values[False])
print "Accuracy:  " + str(logit_accuracy)

# Compute precision and recall.
logit_precision, logit_recall = compute_precision_recall(logit_predict, Y_test)
print "Precision:  " + str(logit_precision)
print "Recall:  " + str(logit_recall)
print "\n\n"

# Add the results to "results".
results["logit"] = {"accuracy": logit_accuracy, "precision": logit_precision,
                    "recall": logit_recall}
                    

# Estimate a logit model with weapon accuracy broken into imputed accuracy and
# dummies (weapon used or not used by the player in question).

# Drop the original weapon accuracy columns.
acc_columns = CSGO.columns[6:35]
X_train_dummies = X_train.drop(acc_columns, axis = 1)
X_test_dummies = X_test.drop(acc_columns, axis = 1)

# Estimate the model.  We have to shift to a different (and more approximate)
# algorithm here, because the previous one fails due to a near-singular
# covariance matrix.  However, this one doesn't have an option not to use
# regularization--hence the high "C" (making the regularization parameter
# essentially 0), and the choice of L1 over L2 for the notional penalty, to
# speed computation.
logit_dummies_model = LogisticRegression(penalty = "l1", C = 100000)
logit_dummies_result = logit_dummies_model.fit(X_train_dummies, Y_train)

# Calculate and output the results:

print "Logit Model with Dummies\n"

# Output parameters.
logit_dummies_parameters = zip(X_train_dummies.columns,
                               logit_dummies_result.coef_[0])
print "Parameter Estimates:"
print logit_dummies_parameters
print "\n"

# Compute accuracy.
logit_dummies_accuracy = logit_dummies_result.score(X_test_dummies, Y_test)
print "Accuracy:  " + str(logit_dummies_accuracy)

# Compute precision and recall.
logit_dummies_predict = Series(logit_dummies_result.predict(X_test_dummies),
                              index = Y_test.index)
logit_dummies_precision, logit_dummies_recall = \
    compute_precision_recall(logit_dummies_predict, Y_test)
print "Precision:  " + str(logit_dummies_precision)
print "Recall:  " + str(logit_dummies_recall)
print "\n\n"

# Add the results to "results".
results["logit_dummies"] = {"parameters": logit_dummies_parameters,
                            "accuracy": logit_dummies_accuracy,
                            "precision": logit_dummies_precision,
                            "recall": logit_dummies_recall}


# Estimate a random forest model using only the original columns (with 0's
# substituted for missing weapon accuracy data).

# Estimate the model, using validation to determine the optimal number of trees.
# Note that there's no neeed for a validation set here, since the random forest
# algorithm already uses cross-validation, hence using a validation set doesn't
# improve the result (but it's still a little prone to overfitting at very high
# numbers of trees, which is why we use validation, albeit with the original
# training set rather than a validation set).

# Initialize the comparison value for validation.
best_accuracy = 0

# Vary the tuning parameter (number of trees) to find the best value for it.
for n in xrange(16, 65):

    # Estimate a model, using out-of-bag samples to estimate generalization
    # error, and using all of the computer's cores.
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

print "Random Forest Model\n"

# Output feature importances.
random_forest_importances = zip(X_train_simple.columns,
                                random_forest_result.feature_importances_)
print "Number of Trees:  " + str(random_forest_trees)
print "\n"
print "Feature Importances:"
print random_forest_importances
print "\n"

# Compute accuracy.
random_forest_accuracy = random_forest_result.score(X_test_simple, Y_test)
print "Accuracy:  " + str(random_forest_accuracy)

# Compute precision and recall.
random_forest_predict = Series(random_forest_result.predict(X_test_simple),
                               index = Y_test.index)
random_forest_precision, random_forest_recall = \
    compute_precision_recall(random_forest_predict, Y_test)
print "Precision:  " + str(random_forest_precision)
print "Recall:  " + str(random_forest_recall)
print "\n\n"

# Add the results to "results".
results["random_forest"] = {"number of trees": random_forest_trees,
                            "importances": random_forest_importances,
                            "accuracy": random_forest_accuracy,
                            "precision": random_forest_precision,
                            "recall": random_forest_recall}


# Estimate a boosted decision tree model.

# We'll be using only the original columns (with 0's substituted for missing
# weapon accuracy data).  For this algorithm, we need a validation set.
X_train_val_simple = X_train_val.loc[:,"win_ratio":"total_games_owned"]
X_validate_simple = X_validate.loc[:,"win_ratio":"total_games_owned"]

# Estimate the model, using validation to determine the optimal max number of
# of leaf nodes, or the max tree depth.  These are alternate approaches,
# meaning we can apply each separately, rather than trying each value of one
# with each value of the other.

# Initialize the comparison values for validation.
best_accuracy = 0
best_accuracy2 = 0

# Vary the tuning parameters (max number of leaf nodes and max tree depth) to
# find the best value for them.
for n in xrange(2,22):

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

print "Boosted Decision True Tuned by Max Leaf Nodes\n"

# Output feature importances.
boosted_tree_importances = zip(X_train_val_simple.columns,
                                boosted_tree_result.feature_importances_)
print "Max Leaf Nodes:  " + str(boosted_tree_max_nodes)
print "\n"
print "Feature Importances:"
print boosted_tree_importances
print "\n"

# Compute accuracy.
boosted_tree_accuracy = boosted_tree_result.score(X_test_simple, Y_test)
print "Accuracy:  " + str(boosted_tree_accuracy)

# Compute precision and recall.
boosted_tree_predict = Series(boosted_tree_result.predict(X_test_simple),
                              index = Y_test.index)
boosted_tree_precision, boosted_tree_recall = \
    compute_precision_recall(boosted_tree_predict, Y_test)
print "Precision:  " + str(boosted_tree_precision)
print "Recall:  " + str(boosted_tree_recall)
print "\n\n"

# Add the results to "results".
results["boosted_tree_1"] = {"max_leaf_nodes": boosted_tree_max_nodes,
                           "importances": boosted_tree_importances,
                           "accuracy": boosted_tree_accuracy,
                           "precision": boosted_tree_precision,
                           "recall": boosted_tree_recall}
                           
# Save the best result for the second model.
boosted_tree_result2 = best_result2
boosted_tree_max_depth = best_result_n2

# Calculate and output the results:

print "Boosted Decision True Tuned by Max Tree Depth\n"

# Output feature importances.
boosted_tree_importances2 = zip(X_train_val_simple.columns,
                                boosted_tree_result2.feature_importances_)
print "Max Leaf Nodes:  " + str(boosted_tree_max_depth)
print "\n"
print "Feature Importances:"
print boosted_tree_importances2
print "\n"

# Compute accuracy.
boosted_tree_accuracy2 = boosted_tree_result2.score(X_test_simple, Y_test)
print "Accuracy:  " + str(boosted_tree_accuracy2)

# Compute precision and recall.
boosted_tree_predict2 = Series(boosted_tree_result2.predict(X_test_simple),
                              index = Y_test.index)
boosted_tree_precision2, boosted_tree_recall2 = \
    compute_precision_recall(boosted_tree_predict2, Y_test)
print "Precision:  " + str(boosted_tree_precision2)
print "Recall:  " + str(boosted_tree_recall2)
print "\n\n"

# Add the results to "results".
results["boosted_tree_2"] = {"max_tree_depth": boosted_tree_max_depth,
                           "importances": boosted_tree_importances2,
                           "accuracy": boosted_tree_accuracy2,
                           "precision": boosted_tree_precision2,
                           "recall": boosted_tree_recall2}

# Save the logit model summary to disk as a pickle file (it can't be JSON
# serialized, hence can't be saved with the other results).
pickle.dump(logit_summary, open("models/logit_summary.pkl", "wb"), 2)

# Save the results to disk as a JSON file.
json.dump(results, open("models/results.json", "wb"))

# Save the test data to disk as CSV's.
X_test_simple.to_csv("data/X_test_simple.csv")
X_test_dummies.to_csv("data/X_test_dummies.csv")
Y_test.to_csv("data/Y_test.csv")

# Save the models as a pickle file.
models = [logit_result, logit_dummies_result, random_forest_result,
          boosted_tree_result, boosted_tree_result2]
pickle.dump(results, open("models/models.pkl", "wb"), 2)

# Create a matrix of probability predictions using X_test.  Note that the
# probabilities for the simple logit model were already computed, above, as part
# the computation of accuracy, precision, and recall.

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
predict_matrix.to_csv("models/CSGO Model Predictions.csv")
