from __future__ import division
from os import chdir
from pandas import read_csv
from sklearn.cross_validation import train_test_split
from sklearn.ensemble import RandomForestClassifier


#Read in the data.  It's already been cleaned and recoded by an earlier script.
chdir("D:/Temp/Sample Data/Datasets")
CSGO = read_csv("CSGO.csv", index_col = 0)

# Drop the interaction terms.
columns_list = [column for column in CSGO.columns if not column.startswith("X")]
CSGO = CSGO[columns_list]

# Split the data into test and training sets.
train, test = train_test_split(CSGO, test_size = 0.2)
train, validate = train_test_split(train, test_size = 0.25)

# Split the data into X and Y values.
X_train = train.drop("VACBanned", axis = 1)
X_validate = validate.drop("VACBanned", axis = 1)
X_test = test.drop("VACBanned", axis = 1)
Y_train = train["VACBanned"]
Y_validate = validate["VACBanned"]
Y_test = test["VACBanned"]

# Initialize the comparison value for validation.
best_result_score = 0

# Find the best parameters for the model.
for n in xrange(16,51):

    # Estimate two logit models.
    model = RandomForestClassifier(n_estimators = n, oob_score = True,
                                   n_jobs = -1)
    result = model.fit(X_train, Y_train)

    result_score = result.score(X_validate, Y_validate)

    if result_score > best_result_score:
        best_result_score = result_score
        best_result = result
        best_result_n = n

# Print the results.
print best_result_n
print best_result.score(X_test, Y_test)
