from __future__ import division
from os import chdir
from pandas import read_csv
from pandas import isnull
from math import log


#Read in the data.
CSGO = read_csv("data/09152014-COMBINED.csv", index_col = 0)

# Do some cleaning and recoding:

# Remove duplicate Steam ID's from the database--there are 66 of these, with
# very slightly different values in some columns.
CSGO["Steam ID"] = CSGO.index
CSGO.drop_duplicates(subset = "Steam ID", inplace = True)
CSGO.drop("Steam ID", axis = 1, inplace = True)

# Drop the 7 cases with "total_games_owned" of -1 (I have no idea what that
# means, and it's not enough cases to worry about).
CSGO = CSGO[CSGO["total_games_owned"] >= 0]

# Handle missing data  (found only in the weapon accuracy columns).

# First, compute an imputed accuracy for all missing values, equal to the
# median accuracy of the weapon in question, times the ratio of the player's
# "total_accuracy" to the median "total_accuracy".  Store these values and the
# non-missing values in a new set of columns, in order to preserve the original
# values (used again below).  In addition, create a dummy variable for each
# weapon, representing whether or not a player has ever used that weapon.
#  This is an ugly, ugly nested loop.
median_total_acc = CSGO["total_accuracy"].median()
acc_list = CSGO.columns[6:35]
median_weapon_acc = CSGO.median()[acc_list]
for ID, stats in CSGO.iterrows():
    total_acc_ratio = stats["total_accuracy"] / median_total_acc
    for acc in acc_list:
        dummy_name = acc.replace("accuracy", "use")
        imp_acc_name = acc.replace("accuracy", "imp_accuracy")
        if isnull(stats[acc]):
            CSGO.loc[ID, imp_acc_name] = total_acc_ratio * median_weapon_acc[acc]
            CSGO.loc[ID, dummy_name] = 0
        else:
            CSGO.loc[ID, imp_acc_name] = stats[acc]
            CSGO.loc[ID, dummy_name] = 1

# In the original weapon accuracy columns, change all NaN's to 0--this in effect
# converts these columns from accuracy to an interaction between the dummy use
# variable and the imputed accuracy stat.  It aLso, conveniently, handles the
# problem of missing data.  (I'd run this just on the columns of the DataFrame
# that have missing values, but pandas refuses to allow applymap on a slice.)
CSGO = CSGO.applymap(lambda x: 0 if isnull(x) else x)

# Drop all cases with one more more weapon accuracy stats greater than 100%--
# there are 355 such cases, or 1.6% of the total, meaning not much data has been
# lost (and the data that has been lost is probably useless, since the player's
# other stats might also be wrong.  Interestingly, invalid stats are about as
# common in the non-cheater set as in the cheater set, suggesting that they
# might be the result of data corruption, rather than intentional tampering.
acc_list = CSGO.columns[6:35]
for acc in acc_list:
    CSGO = CSGO[CSGO[acc] <= 1]

# Convert "total_games_owned" to the log of itself, assigning a value of 0 to
# cases with 0 games owned.
CSGO["total_games_owned"] = CSGO["total_games_owned"].apply(lambda x: log(x) 
                                                            if x >= 1 else 0)

# Save the modified data, to avoid having to run that loop again.
CSGO.to_csv("data/CSGO.csv")