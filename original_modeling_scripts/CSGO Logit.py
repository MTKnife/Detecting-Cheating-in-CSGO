from __future__ import division
from os import chdir
from pandas import read_csv
from sklearn.cross_validation import train_test_split
from statsmodels.discrete.discrete_model import Logit


#Read in the cleaned and recoded data.
chdir("E:/Docs/Data Science/Nexosis")
CSGO = read_csv("CSGO.csv", index_col = 0)

# Split the data into test and training sets.
train, test = train_test_split(CSGO, test_size = 0.2)

# Split the data into X and Y values.
X_train = train.drop("VACBanned", axis = 1)
X_test = test.drop("VACBanned", axis = 1)
Y_train = train["VACBanned"]
Y_test = test["VACBanned"]

# Use only the original columns (with 0's substituted for missing weapon 
# accuracy data).
X_train = X_train.loc[:,"win_ratio":"total_games_owned"]
X_test = X_test.loc[:,"win_ratio":"total_games_owned"]

# Estimate a logit model.
model = Logit(Y_train, X_train)
result = model.fit()
print result.summary()

# Find the percentage of correct predictions of the test set.
predict_prob = result.predict(X_test)
predict = map(lambda x: 1 if x >= .5 else 0, predict_prob)
compare = predict == Y_test
values = compare.value_counts()
compare_acc = values[True] / (values[True] + values[False])
print compare_acc