# Massive feature reduction for images. This is designed around the dataset
# The pooling method seeks bright colours and finds average values for those colours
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

# Get command line args
try:
    set_name = sys.argv[1]
    set_type = sys.argv[2]
except:
    print("Supply:\n1. Set name (e.g. single_object)\n2. Set type (e.g. 'val')")
    quit()

df = pd.read_csv(f"./data/{set_name}/{set_type}.csv")

image_folder = f"./data/{set_name}/images/{set_type}"
images=[os.getcwd()+f"\\data\\{set_name}\\images\\{x}" for x in df['file_name']]
# images=[os.getcwd()+f"\\data\\{set_name}\\images\\{set_type}\\{x}" for x in df['file_name']]

progress_bar = tqdm.tqdm(total=len(images), desc=f"Reducing features")

data = []
for filename in images:
    data.append(feature_reducer(filename).flatten().tolist())
    progress_bar.update()

progress_bar.close()

df[f'imagevec_custom24'] = data

# Save the DataFrame to the specified file path
df.to_csv(f'./data/{set_name}/{set_type}_custom_embedded.csv')
