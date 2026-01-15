from __future__ import division
from os import chdir
from pandas import read_csv
from pandas import isnull
from sklearn.cross_validation import train_test_split
from sklearn.ensemble import RandomForestClassifier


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
