# Groups both sports and cooking csv's, then mixes and splits them into training, test and validation sets (60%, 25%, 15% respectively)

import pandas as pd
import ast
import statistics
import sys

from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

import matplotlib.pyplot as plt

# Try to get name from command line
try:
    name_modifier = sys.argv[1]
except:
    name_modifier = False
    print('Warning: No file name provided; data will not be saved')


# Read in CSV's, label type, combine and shuffle to randomise order
sports_df = pd.read_csv("./data/sports_resnet50_embeddings.csv")
cooking_df = pd.read_csv("./data/cooking_resnet50_embeddings.csv")

sports_df['is_cooking']=0
cooking_df['is_cooking']=1

# Convert feature vectors into lists (as they have been stored in the CSV as arrays)
sports_df['text_vec'] = sports_df.apply(lambda row: ast.literal_eval(row.text_vec), axis=1)
sports_df['img_vec'] = sports_df.apply(lambda row: ast.literal_eval(row.img_vec), axis=1)
sports_df['text_and_img_vec'] = sports_df.apply(lambda row: row.text_vec+row.img_vec, axis=1)
cooking_df['text_vec'] = cooking_df.apply(lambda row: ast.literal_eval(row.text_vec), axis=1)
cooking_df['img_vec'] = cooking_df.apply(lambda row: ast.literal_eval(row.img_vec), axis=1)
cooking_df['text_and_img_vec'] = cooking_df.apply(lambda row: row.text_vec+row.img_vec, axis=1)

# Use these for single entry image vec
# sports_df['img_vec'] = sports_df.apply(lambda row: [float(row.img_vec)], axis=1)
# cooking_df['img_vec'] = cooking_df.apply(lambda row: [float(row.img_vec)], axis=1)
# sports_df['text_and_img_vec'] = sports_df.apply(lambda row: row.text_vec+row.img_vec, axis=1)
# cooking_df['text_and_img_vec'] = cooking_df.apply(lambda row: row.text_vec+row.img_vec, axis=1)

complete_df = pd.concat([sports_df, cooking_df], keys=['sports', 'cooking'])

# Split into sets
X_text = complete_df['text_vec']
X_img = complete_df['img_vec']
X_multimodal = complete_df['text_and_img_vec']
vector_sets = {'text': X_text, 'img': X_img, 'multimodal': X_multimodal}
y = complete_df['is_cooking']

seeds = [0,1,2,3,4]
classifiers={}
classifiers['svm'] = svm.SVC(random_state=seeds[0])
classifiers['knn1'] = KNeighborsClassifier(n_neighbors=1)
classifiers['knn3'] = KNeighborsClassifier(n_neighbors=3)
classifiers['knn5'] = KNeighborsClassifier(n_neighbors=5)
classifiers['dec_tree'] = DecisionTreeClassifier(random_state=seeds[0])
classifiers['rdm_frst'] = RandomForestClassifier(random_state=seeds[0])

# # Plot for single val distributions
# plt.scatter(y, list(X_img))
# plt.title('Image embeddings')
# plt.xticks([0,1], labels=['Sports', 'Cooking'])
# plt.xlabel('Label')
# plt.ylabel('Image vector')
# plt.show()

res_df = pd.DataFrame()

for classifier_name, classifier in classifiers.items():
    print(f'\n################ {classifier_name} ################\n')
    for datatype_name, X in vector_sets.items():
        print(f'>>> {datatype_name}')
        accuracies = []
        for seed in seeds:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)

            classifier.fit(list(X_train), y_train)

            # Make predictions on the test data
            y_pred = classifier.predict(X_test.tolist())

            # Display results
            accuracy = accuracy_score(y_test, y_pred)
            print(f'Seed: {seed}, Accuracy: {accuracy * 100:.2f}%')
            accuracies.append(accuracy)
        print(f'Avg accuracy: {statistics.mean(accuracies)* 100:.2f}\n')
        accuracies.append(statistics.mean(accuracies))
        res_df[classifier_name+'_'+datatype_name] = accuracies

if name_modifier:
    res_df.to_csv(f'./classical_data/results_{name_modifier}.csv')
