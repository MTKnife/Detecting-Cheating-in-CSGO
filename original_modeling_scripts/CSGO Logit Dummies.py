from __future__ import division
from os import chdir
from pandas import read_csv
from sklearn.cross_validation import train_test_split
from sklearn.linear_model import LogisticRegression


#Read in the cleaned and recoded data.
chdir("E:/Docs/Data Science/Nexosis")
CSGO = read_csv("CSGO.csv", index_col = 0)

# Drop the interaction terms.
columns_list = [column for column in CSGO.columns if not column.startswith("X")]
CSGO = CSGO[columns_list]

# Split the data into test and training sets.
train, test = train_test_split(CSGO, test_size = 0.2)

# Split the data into X and Y values, and into test, validation, and training.
X_train = train.drop("VACBanned", axis = 1)
X_test = test.drop("VACBanned", axis = 1)
Y_train = train["VACBanned"]
Y_test = test["VACBanned"]

# Estimate a logit model.  Since the number of features is low, there's no need
# for regularization--hence the high "C", and the choice of L1 for the notional
# penalty, to speed computation.
model = LogisticRegression(penalty = "l1", C = 100000)
result = model.fit(X_train, Y_train)
print zip(X_train.columns, result.coef_[0])
print result.score(X_test, Y_test)