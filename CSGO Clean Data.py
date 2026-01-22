from configparser import ConfigParser
from math import log
from os import path

from pandas import isnull, read_csv


# Read in constants. If there's no "config.ini", read in the default
# configuration instead.
CONFIG = ConfigParser()
CONFIG.read("config.ini")
if len(CONFIG) == 1:
    CONFIG.read("default_config.ini")
DATA_DIR = CONFIG["Data paths"]["data dir"]
RAW_DATA_FILENAME = CONFIG["Data paths"]["raw data"]
RAW_DATA_PATH = path.join(DATA_DIR, RAW_DATA_FILENAME)
CLEANED_DATA_FILENAME = CONFIG["Data paths"]["cleaned data"]
CLEANED_DATA_PATH = path.join(DATA_DIR, CLEANED_DATA_FILENAME)
TOTAL_ACC = CONFIG["Data definitions"]["total accuracy"]
log_cols_str = CONFIG["Data definitions"]["log transform columns"]
if "," in log_cols_str:
    LOG_COLS = log_cols_str.split()
else:
    LOG_COLS = [log_cols_str]
ACC_PREFIX = CONFIG["Data definitions"]["accuracy prefix"]
USE_PREFIX = CONFIG["Data definitions"]["use prefix"]
IMP_ACC_PREFIX = CONFIG["Data definitions"]["imputed accuracy prefix"]


# Read in the raw data.
CSGO = read_csv(RAW_DATA_PATH, index_col = 0)

# Do some cleaning and recoding:

# Remove duplicate Steam ID's from the database. There are 66 of these, 
# with very slightly different values in some columns--"drop_duplicates"
# picks the first instance of each ID, but since the values are similiar
# and the number of such duplicates is very small, it doesn't matter which
# we picking.
CSGO = CSGO.loc[~CSGO.index.duplicated(keep = "first")]

# Handle missing data (found only in the weapon accuracy columns).

# First, compute an imputed accuracy for all missing values, equal to the
# median accuracy of the weapon in question, times the ratio of the
# player's "total_accuracy" to the median "total_accuracy".  Store these
# values and the non-missing values in a new set of columns, in order to
# preserve the original values (used again below). In addition, create a
# dummy variable for each weapon, representing whether or not a player has
# ever used that weapon.
#
# Note that using the "regex" keyword argument in the "filter" method
# rather than "like" lets us avoid column names that include the accuracy
# prefix as a mid-string substring, which makes the code a little more 
# robust, and will become absolutely necessary in the estimation script,
# where we have to deal with both the accuracy prefix ("accuracy_" in the
# raw data) and the imputed accuracy prefix ("imp_accuracy" by default)
# that we're adding to the cleaned data in this step.
#
# This is an ugly, ugly nested loop and makes up the bulk of our
# processing time, but because of the complexity of what we're doing with
# each accuracy cell, there's no good way to avoid it.
median_total_acc = CSGO[TOTAL_ACC].median()
acc_stats = CSGO.filter(regex = "^" + ACC_PREFIX + ".*")
median_weapon_acc = acc_stats.median()
acc_cols = acc_stats.columns
for ID, stats in acc_stats.iterrows():
    total_acc_ratio = CSGO.loc[ID, TOTAL_ACC] / median_total_acc
    for acc_type, stat in stats.items():
        dummy_name = acc_type.replace(ACC_PREFIX, USE_PREFIX)
        imp_acc_name = acc_type.replace(ACC_PREFIX, IMP_ACC_PREFIX)
        if isnull(stat):
            CSGO.loc[ID, imp_acc_name] = \
                total_acc_ratio * median_weapon_acc[acc_type]
            CSGO.loc[ID, dummy_name] = 0
        else:
            CSGO.loc[ID, imp_acc_name] = stat
            CSGO.loc[ID, dummy_name] = 1

# In the original weapon accuracy columns, change all NaN's to 0--this in
# effect converts these columns from accuracy to an interaction between
# the dummy use variable and the imputed accuracy stat. It also,
# conveniently, handles the problem of missing data.
CSGO[acc_cols] = acc_stats.map(lambda x: 0 if isnull(x) else x)

# Drop any rows with negative values (which are invalid) in any cell. In
# point of fact, the rows we're dropping are 7 cases with a -1 for
# "total_games_owned". I have no idea what that means, and it's not enough
# cases to worry about, so we just get rid of them.
#
# We have to do this here to avoid dropping rows with missing data for
# accuracy stats--they're missing for a reason, as they indicate that a
# player has never used the weapon in question, but by this point we've
# replaced those missing values with 0's.
CSGO = CSGO[CSGO >= 0].dropna()

# Drop all cases with one more more weapon accuracy stats greater than
# 100%--there are 355 such cases, or 1.6% of the total, meaning not much
# data has been lost (and the data that has been lost is probably useless,
# since the player's other stats might also be wrong. Interestingly,
# invalid stats are about as common in the non-cheater set as in the
# cheater set, suggesting that they might be the result of data
# corruption, rather than intentional tampering.
for acc_type in acc_cols:
    CSGO = CSGO[CSGO[acc_type] <= 1]

# Convert number of games owned to the log of itself, assigning a value of
# 0 to cases with 0 games owned. Note that this is written in a way that
# we could generalize it to other columns.
for col in LOG_COLS:
    CSGO[col] = CSGO[col].apply(lambda x: log(x) if x >= 1 else 0)

# Save the modified data, to avoid having to run that loop again.
CSGO.to_csv(CLEANED_DATA_PATH)