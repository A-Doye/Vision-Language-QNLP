# Groups both sports and cooking csv's, then mixes and splits them into training, test and validation sets (60%, 25%, 15% respectively)
import pandas as pd

from sklearn.model_selection import train_test_split

def split_dataset(sports_path, cooking_path, seed, name_modifier=None):
    # Read in CSV's, label type, combine and shuffle to randomise order
    sports_df = pd.read_csv(sports_path)
    cooking_df = pd.read_csv(cooking_path)

    # Label & combine datasets
    sports_df['is_cooking']=0
    cooking_df['is_cooking']=1

    complete_df = pd.concat([sports_df, cooking_df], keys=['sports', 'cooking'])

    # Split into sets
    X = complete_df[['sentence', 'updated_urls', 'img_vec']]
    y = complete_df['is_cooking']

    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.4, random_state=seed)
    X_test, X_validate, y_test, y_validate = train_test_split(X_tmp, y_tmp, test_size=0.375, random_state=seed)

    train_df = X_train.copy()
    train_df['is_cooking'] = y_train
    test_df = X_test.copy()
    test_df['is_cooking'] = y_test
    validate_df = X_validate.copy()
    validate_df['is_cooking'] = y_validate

    # Save sets into CSV's, if a name is specified
    if name_modifier:
        if seed != 0:
            name_modifier+=f's{seed}'

        train_df.to_csv(f'./data/training_set{name_modifier}.csv', encoding='utf-8')
        test_df.to_csv(f'./data/test_set{name_modifier}.csv', encoding='utf-8')
        validate_df.to_csv(f'./data/validate_set{name_modifier}.csv', encoding='utf-8')

    return train_df, test_df, validate_df

def split_dataset_related_unrelated_image(sports_path, cooking_path, seed, name_modifier=None):
    # Read in CSV's, label type, combine and shuffle to randomise order
    sports_df = pd.read_csv(sports_path)
    cooking_df = pd.read_csv(cooking_path)

    # Label & combine datasets
    sports_df['is_cooking']=0
    cooking_df['is_cooking']=1

    complete_df = pd.concat([sports_df, cooking_df], keys=['sports', 'cooking'])

    # Assign a random image from the other category to half of these states
    complete_df = complete_df.sample(frac=1, random_state=seed).reset_index(drop=True)
    complete_df['test_embedding']=''
    complete_df['is_related']=-1

    i = 0
    half_rows = int(len(complete_df)/2)
    for index, row in complete_df.iterrows():
        # Change the first half of the shuffled array to have incorrect labels
        if index<half_rows:
            # If cooking, assign a sports embedding
            if['is_cooking']==0:
                complete_df.loc[index, 'test_embedding'] = cooking_df.iloc[i]['img_vec']
            else:
                complete_df.loc[index, 'test_embedding'] = sports_df.iloc[i]['img_vec']
            complete_df.loc[index, 'is_related']=0
            i+=1
        else:
            complete_df.loc[index, 'test_embedding'] = row['img_vec']
            complete_df.loc[index, 'is_related']=1

    # Split into sets
    X = complete_df[['sentence', 'test_embedding']]
    y = complete_df['is_related']

    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.4, random_state=seed)
    X_test, X_validate, y_test, y_validate = train_test_split(X_tmp, y_tmp, test_size=0.375, random_state=seed)

    train_df = X_train.copy()
    train_df['is_related'] = y_train
    test_df = X_test.copy()
    test_df['is_related'] = y_test
    validate_df = X_validate.copy()
    validate_df['is_related'] = y_validate

    # # Save sets into CSV's, if a name is specified
    # if name_modifier:
    #     if seed != 0:
    #         name_modifier+=f's{seed}'

    #     train_df.to_csv(f'./data/training_set{name_modifier}.csv', encoding='utf-8')
    #     test_df.to_csv(f'./data/test_set{name_modifier}.csv', encoding='utf-8')
    #     validate_df.to_csv(f'./data/validate_set{name_modifier}.csv', encoding='utf-8')

    return train_df, test_df, validate_df