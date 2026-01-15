from __future__ import division
from os import chdir
from pandas import read_csv
from pandas import isnull
from math import log
from sklearn.cross_validation import train_test_split
from statsmodels.discrete.discrete_model import Logit


#Read in the data.
chdir("D:/Temp/Sample Data/Datasets")
CSGO = read_csv("09152014-COMBINED.csv", index_col = 0)

# Do some cleanign and recoding:

# Drop the 7 cases with "total_games_owned" of -1 (I have no idea what that
# means, and it's not enough cases to worry about).
CSGO = CSGO[CSGO["total_games_owned"] >= 0]

# Change all NaN's to 0--these missing values are found only in the weapon
# accuracy columns, and changing them to 0 converts these columns from accuracy
# to an interaction between each accuracy stat and a dummy variable representing
# whether or not a player has ever used the weapon in question.  This aLso,
# conveniently, handles the problem of missing data.
CSGO = CSGO.applymap(lambda x: 0 if isnull(x) else x)

# Drop all cases with one more more weapon accuracy stats greater than 1--there
# are 355 such cases, or 1.6% of the total, meaning not much data has been lost
# (and the data that has been lost is probably useless, since it's likely the
# result of the players in question using cheat software to alter their stats
# directly; moreover, we may not want to use those cases anyway, as they may
# have been banned for altering stats, and not for cheating in-game).
acc_list = CSGO.columns[6:35]
for acc in acc_list:
    CSGO = CSGO[CSGO[acc] <= 1]
    
# Convert "total_games_owned" to the log of itself, assigning a value of 0 to
# cases with 0 games owned.
CSGO["total_games_owned"] = CSGO["total_games_owned"].apply(lambda x: log(x) 
                                                            if x >= 1 else 0)

# Create interaction terms for "total_accuracy" by weapon accuracy stats.  In
# cases where the weapon accuracy is missing (i.e., the player has never used
# the weapon in question), substitute the mean accuracy across all players in
# the dataset.
mean_acc_list = CSGO[acc_list].mean()
for acc in acc_list:
    new_column = "X" + acc
    CSGO[new_column] = CSGO["total_accuracy"] * CSGO[acc]
    CSGO[new_column] = CSGO[new_column].apply(lambda x: x if not isnull(x)
                                              else mean_acc_list[acc])

# Split the data into test and training sets.
train, test = train_test_split(CSGO, test_size = 0.2)

# Split the data into X and Y values.
X_train = train.drop("VACBanned", axis = 1)
X_test = test.drop("VACBanned", axis = 1)
Y_train = train["VACBanned"]
Y_test = test["VACBanned"]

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