
from __future__ import division
from os import chdir
from pandas import read_csv
from pandas import isnull
from sklearn.cross_validation import train_test_split
from sklearn.ensemble import GradientBoostingClassifier


#Read in the data.
chdir("D:/Temp/Sample Data/Datasets")
CSGO = read_csv("09152014-COMBINED.csv", index_col = 0)

# Do some cleanign and recoding:

# Drop the 7 cases with "total_games_owned" of -1 (I have no idea what that
# means, and it's not enough cases to worry about).
CSGO = CSGO[CSGO["total_games_owned"] >= 0]

# Change all NaN's (found only in the weapon accuracy columns) to values equal
# to the median accuracy of the weapon in question, times the ratio of the
# player's "total_accuracy" to the median "total_accuracy".  In addition, create
# a dummy variable for each weapon representing whether or not the player has
# ever used that weapon.  This is an ugly, ugly nested loop, but the run time is
# a lot shorter than that for the model estimation.
median_total_acc = CSGO["total_accuracy"].median()
acc_list = CSGO.columns[6:35]
median_weapon_acc = CSGO.median()[acc_list]
for ID, stats in CSGO.iterrows():
    total_acc_ratio = stats["total_accuracy"] / median_total_acc
    for acc in acc_list:
        dummy_name = acc.replace("accuracy", "use")
        if isnull(stats[acc]):
            CSGO.loc[ID, acc] = total_acc_ratio * median_weapon_acc[acc]
            CSGO.loc[ID, dummy_name] = 0
        else:
            CSGO.loc[ID, dummy_name] = 1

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

# Initialize the comparison values for validation.
best_result_score = 0
best_result_score2 = 0

# Find the best parameters for the model.
for n in xrange(2,22):

    # Estimate two logit models.
    model = GradientBoostingClassifier(max_leaf_nodes = n)
    model2 = GradientBoostingClassifier(max_depth = n - 1)
    result = model.fit(X_train, Y_train)
    result2 = model2.fit(X_train, Y_train)

    result_score = result.score(X_validate, Y_validate)
    result_score2 = result2.score(X_validate, Y_validate)

    if result_score > best_result_score:
        best_result_score = result_score
        best_result = result
        best_result_n = n
        
    if result_score2 > best_result_score2:
        best_result_score2 = result_score2
        best_result2 = result2
        best_result_n2 = n-1

# Print the results.
print best_result_n
print best_result.score(X_test, Y_test)
print best_result_n2
print best_result2.score(X_test, Y_test)
