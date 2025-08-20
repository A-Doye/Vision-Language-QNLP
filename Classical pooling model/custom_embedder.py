# Custom embedding for the set, based on the pool reducer (this is overly aggressive as a SVM is now used as the final layer)
# First, features are reduced
# Then, a SVM is used to classify the pooled data
# The probability amplitudes of each classification is used as embedding

import torch
import torch.nn.functional as F
from sklearn import metrics, svm

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import os
import sys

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
    img = Image.open(filename)
    hsv_img = img.convert("HSV")

    h,s,v = hsv_img.split()

    # Threshold saturation. This effectively removes the background
    s = s.point(lambda i: thresholder(i, 255/3))

    # Apply max pooling with torch tensor, then flatten for use with numpy
    h_arr = np.array([[h]])
    s_arr = np.array([[s]])

    h_pool = np.array(F.max_pool2d(torch.from_numpy(h_arr), kernel_size=20, stride=20).flatten())
    s_pool = np.array(F.max_pool2d(torch.from_numpy(s_arr), kernel_size=20, stride=20).flatten())

    # Restrict hue array to only the spaces with high saturation (thus removing background hues)
    restricted_vals = []
    for hue, sat in zip(h_pool, s_pool):
        restricted_vals.append(int(hue) if sat > 0 else 0)

    restricted_vals = np.array(restricted_vals)
    restricted_vals = restricted_vals.reshape(12, 16)

    # # Pool again (!) to further reduce size
    # # This time an averagepool ignoring 0 vals is used, reducing the image to only 24 values
    # final_pool = avg_pool(restricted_vals)

    return restricted_vals

# Get command line args
try:
    set_name = sys.argv[1]
    set_type = sys.argv[2]
except:
    print("Supply:\n1. Set name (e.g. single_object)\n2. Set type (e.g. 'val')")
    quit()

df = pd.read_csv(f"./data/{set_name}/{set_type}.csv")

# Create dictionary of possible labels
colour_count = 0
shape_count = 0
colour_dict = {}
shape_dict = {}
for noun_pair in df['pos']:
    nouns = noun_pair.split(' ')
    if nouns[0] not in colour_dict:
        colour_dict[nouns[0]] = colour_count
        colour_count += 1
    if nouns[1] not in shape_dict:
        shape_dict[nouns[1]] = shape_count
        shape_count += 1

print(colour_dict)
print(shape_dict)

df['colour_label'] = df['pos'].apply(lambda noun_pair: colour_dict[noun_pair.split(' ')[0]])
df['shape_label'] = df['pos'].apply(lambda noun_pair: shape_dict[noun_pair.split(' ')[1]])

image_folder = f"./data/{set_name}/images/{set_type}"
images=[os.getcwd()+f"\\data\\{set_name}\\images\\{x}" for x in df['file_name']]

progress_bar = tqdm.tqdm(total=len(images), desc=f"Reducing features")

data = []
i=0
for filename in images:
    data.append(feature_reducer(filename).flatten().tolist())
    progress_bar.update()
    i+=1
    # if i > 10: 
    #     break

progress_bar.close()

image_count = len(data)

columns = []
for i in range(192):
    columns.append(f'feature_{i}')
# columns.append('label')

# Shuffle data and split into train and test sets
classification_df = pd.DataFrame(data, columns=columns)
classification_df['colour_label'] = df['colour_label']
classification_df['shape_label'] = df['shape_label']

shuffled_df = classification_df.sample(frac=1).reset_index(drop=True)

shuffled_colour_labels = list(shuffled_df['colour_label'])
shuffled_shape_labels = list(shuffled_df['shape_label'])

shuffled_df = shuffled_df.drop('colour_label', axis=1)
shuffled_df = shuffled_df.drop('shape_label', axis=1)
shuffled_embeddings = shuffled_df.values.tolist()

X_train = shuffled_embeddings[0:int(image_count*(2/3))]
X_test = shuffled_embeddings[int(image_count*(2/3)):image_count-1]
y_train_colour = shuffled_colour_labels[0:int(image_count*(2/3))]
y_test_colour = shuffled_colour_labels[int(image_count*(2/3)):image_count-1]
y_train_shape = shuffled_shape_labels[0:int(image_count*(2/3))]
y_test_shape = shuffled_shape_labels[int(image_count*(2/3)):image_count-1]

# Train two separate SVMs, one for colour and a second for shape

# First colour
clf = svm.SVC(gamma=0.001)
clf.fit(X_train, y_train_colour)

# Predict the value of the digit on the test subset
predicted = clf.predict(X_test)
print(
    f"Classification report for classifier {clf}:\n"
    f"{metrics.classification_report(y_test_colour, predicted)}\n"
)

# Plot results
disp = metrics.ConfusionMatrixDisplay.from_predictions(y_test_colour, predicted)
disp.figure_.suptitle("Confusion Matrix, Colour")
print(f"Confusion matrix:\n{disp.confusion_matrix}")

plt.show()

# Then shape
clf = svm.SVC(gamma=0.001)
clf.fit(X_train, y_train_shape)

# Predict the value of the digit on the test subset
predicted = clf.predict(X_test)
print(
    f"Classification report for classifier {clf}:\n"
    f"{metrics.classification_report(y_test_shape, predicted)}\n"
)

# Plot results
disp = metrics.ConfusionMatrixDisplay.from_predictions(y_test_shape, predicted)
disp.figure_.suptitle("Confusion Matrix, Shape")
print(f"Confusion matrix:\n{disp.confusion_matrix}")

plt.show()

df[f'imagevec_custom24'] = data

# Save the DataFrame to the specified file path
df.to_csv(f'./data/{set_name}/{set_type}_custom_embedded.csv')
