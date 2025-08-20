# Attempt to produce simplistic classical pooling method for reduction in complexity before embedding
# Not used in final report as the produced representations were of poor quality when acting as embeddings for machine learning

import torch
import torch.nn.functional as F
from sklearn import metrics, svm

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import os

from PIL import Image

import tqdm

# Simple threshold func to for visual data
def thresholder(val, thresh, fail_val=0):
    return val if val>thresh else fail_val

# Average pool function of fixed 2x2 size
def avg_pool(img_array):
    window_width = 2
    window_height = 1

    avg_vals = []
    img_width = 8
    img_height = 6

    for i in range(img_height//window_height):
        for j in range(img_width//window_width):
            num_non_zero = 0
            val_sum = 0
            submatrix = img_array[i*window_height:(i+1)*window_height, j*window_width:(j+1)*window_width]
            # submatrix = img_array[np.ix_([i*stride,(i+1)*stride], [j*stride,(j+1)*stride])]
            submatrix = submatrix.flatten()

            for val in submatrix:
                if val > 0:
                    num_non_zero += 1
                    val_sum += val
            
            if num_non_zero == 0:
                avg_vals.append(0)
            else:
                val_avg = val_sum/num_non_zero
                avg_vals.append(val_avg)

    return np.array(avg_vals).reshape(6, 4)

# Simple feature reduction using 2 pooling layers & conversion to HSV colour profile
def feature_reducer(filename):
    img = Image.open('./data/single_object/images/'+filename)
    hsv_img = img.convert("HSV")

    h,s,v = hsv_img.split()

    # Threshold saturation. This effectively removes the background
    s = s.point(lambda i: thresholder(i, 255/3))

    # Apply max pooling with torch tensor, then flatten for use with numpy
    h_arr = np.array([[h]])
    s_arr = np.array([[s]])

    h_pool = np.array(F.max_pool2d(torch.from_numpy(h_arr), kernel_size=40, stride=40).flatten())
    s_pool = np.array(F.max_pool2d(torch.from_numpy(s_arr), kernel_size=40, stride=40).flatten())

    # Restrict hue array to only the spaces with high saturation (thus removing background hues)
    restricted_vals = []
    for hue, sat in zip(h_pool, s_pool):
        restricted_vals.append(int(hue) if sat > 0 else 0)

    restricted_vals = np.array(restricted_vals)
    restricted_vals = restricted_vals.reshape(6, 8)

    # Pool again (!) to further reduce size
    # This time an averagepool ignoring 0 vals is used, reducing the image to only 24 values
    final_pool = avg_pool(restricted_vals)

    return final_pool

#### Demo begins ####

# Get all files of a certain type and reduce their feature size
img_dir = os.fsencode('./data/single_object/images/')

# Gather only red and blue objects for binary classification (a very simple task!)
data = []

progress_bar = tqdm.tqdm(total=len(os.listdir(img_dir)), desc=f"Reducing features")

for file in os.listdir(img_dir):
    filename = os.fsdecode(file)
    if '_red_' in filename:
        data.append(feature_reducer(filename).flatten().tolist()+[0])
    elif '_blue_' in filename:
        data.append(feature_reducer(filename).flatten().tolist()+[1])
    progress_bar.update()

progress_bar.close()

image_count = len(data)

columns = []
for i in range(24):
    columns.append(f'feature_{i}')
columns.append('label')

# Shuffle data and split into train and test sets
df = pd.DataFrame(data, columns=columns)
shuffled_df = df.sample(frac=1).reset_index(drop=True)

shuffled_labels = list(shuffled_df['label'])

shuffled_df = shuffled_df.drop('label', axis=1)
shuffled_embeddings = shuffled_df.values.tolist()

X_train = shuffled_embeddings[0:int(image_count*(2/3))]
X_test = shuffled_embeddings[int(image_count*(2/3)):image_count-1]
y_train = shuffled_labels[0:int(image_count*(2/3))]
y_test = shuffled_labels[int(image_count*(2/3)):image_count-1]

# # Use scikitlearn SVC model to learn
# clf = svm.SVC(gamma=0.001)
# clf.fit(X_train, y_train)

# # Predict the value of the digit on the test subset
# predicted = clf.predict(X_test)
# print(
#     f"Classification report for classifier {clf}:\n"
#     f"{metrics.classification_report(y_test, predicted)}\n"
# )

# # Plot results
# disp = metrics.ConfusionMatrixDisplay.from_predictions(y_test, predicted)
# disp.figure_.suptitle("Confusion Matrix")
# print(f"Confusion matrix:\n{disp.confusion_matrix}")

# plt.show()

# Use scikitlearn SVC model to learn
clf = svm.SVC(gamma=0.001, probability=True)
clf.fit(X_train, y_train)

# Predict the value of the digit on the test subset
predicted = clf.predict_proba(X_test)

# print("Predicted probabilities for the first test sample:", predicted[0])
print(predicted)

plt.show()
