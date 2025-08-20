# Groups both sports and cooking csv's, then mixes and splits them into training, test and validation sets (60%, 25%, 15% respectively)

import pandas as pd
import sys

from sklearn.model_selection import train_test_split

seed = 4

# Try to get name from command line
# try:
name_modifier = sys.argv[1]
# except:
#     name_modifier = ''


# Read in CSV's, label type, combine and shuffle to randomise order
sports_df = pd.read_csv("./data/sports_custom5_embeddings.csv")
cooking_df = pd.read_csv("./data/cooking_custom5_embeddings.csv")

sports_df['is_cooking']=0
cooking_df['is_cooking']=1
print(sports_df)

complete_df = pd.concat([sports_df, cooking_df], keys=['sports', 'cooking'])

# Split into sets
X = complete_df[['sentence', 'updated_urls', 'img_vec']]
y = complete_df['is_cooking']

X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.4, random_state=seed)
X_test, X_validate, y_test, y_validate = train_test_split(X_tmp, y_tmp, test_size=0.375, random_state=seed)

# Save sets into CSV's
if seed != 0:
    name_modifier+=f's{seed}'

train_df = X_train.copy()
train_df['is_cooking'] = y_train
train_df.to_csv(f'./data/training_set{name_modifier}.csv', encoding='utf-8')

test_df = X_test.copy()
test_df['is_cooking'] = y_test
test_df.to_csv(f'./data/test_set{name_modifier}.csv', encoding='utf-8')

validate_df = X_validate.copy()
validate_df['is_cooking'] = y_validate
validate_df.to_csv(f'./data/validate_set{name_modifier}.csv', encoding='utf-8')
