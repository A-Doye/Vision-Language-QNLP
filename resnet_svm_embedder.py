import torch
import torchvision.models as models
from torch import nn
from torchvision.models import ResNet50_Weights
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision.models as models

import numpy as np
import sys

import pandas as pd
from PIL import Image

import os
import tqdm

class ImageDataset(Dataset):
    def __init__(self, image_filenames, transform=None, image_folder=None):
        self.image_filenames = image_filenames
        self.transform = transform
        self.image_folder = image_folder

    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        img_name = os.path.join(self.image_folder, self.image_filenames[idx])
        image = Image.open(img_name).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image
    
def feature_vec(dataset, model):
    feature_list = []
    with torch.no_grad():  # No need to track gradients during inference
        for index in range(len(dataset)):
            image = dataset[index]  # Get image from dataset
            if image is not None:
                image = image.unsqueeze(0)  # Add batch dimension (1, C, H, W)
                image = image.to(device)  # Move image to the same device as the model
                features = model(image)  # Extract features

                feature_list.append(features.cpu().numpy())  # Move features to CPU and convert to numpy array
            progress_bar.update()
    return feature_list

# Get command line args
try:
    data_set = sys.argv[1]
except:
    print("Supply:\n1. Set name (e.g. single_object)\n")
    quit()

# Gather data for all sets
set_types = ['train', 'val', 'test']
dfs = [pd.read_csv(f"./data/{data_set}/{set_type}.csv") for set_type in set_types]

# Get all image data and place it into one list
image_folder = f"./data/{data_set}/images/{data_set}"
images = []
for df in dfs:
    images.append([os.getcwd()+f"\\data\\{data_set}\\images\\{x}" for x in df['file_name']])
# images=[os.getcwd()+f"\\data\\{set_name}\\images\\{set_type}\\{x}" for x in df['file_name']]

# Get resnetembeddings for all these images
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Preprocess images using defined transform
features={}
for image_set, set_type in zip(images, set_types):
    dataset = ImageDataset(image_filenames=image_set, transform=transform, image_folder=image_folder)

    # Instantiate the custom model (with pretrained weights)
    model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    model.eval() 

    # Use GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    # Get features
    progress_bar = tqdm.tqdm(total=len(image_set), desc=f"Processing {set_type} image embeddings")
    features_ = feature_vec(dataset, model)
    features[set_type]=np.vstack(features_).tolist()
    progress_bar.close()

# Create unified colour labels for all sets
colour_count = 0
shape_count = 0
colour_dict = {}
shape_dict = {}
for df in dfs:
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

# Add these labels to each dataframe (not necessary for processing)
for df in dfs:
    df['colour_label'] = df['pos'].apply(lambda noun_pair: colour_dict[noun_pair.split(' ')[0]])
    df['shape_label'] = df['pos'].apply(lambda noun_pair: shape_dict[noun_pair.split(' ')[1]])

columns = []
for i in range(len(features['train'][0])):
    columns.append(f'feature_{i}')
# columns.append('label')

# Shuffle data and split into train and test sets
classification_df = pd.DataFrame(features['train']+features['val']+features['test'], columns=columns)
colour_labels = list(dfs[0]['colour_label'])+list(dfs[1]['colour_label'])+list(dfs[2]['colour_label'])
shape_labels = list(dfs[0]['shape_label'])+list(dfs[1]['shape_label'])+list(dfs[2]['shape_label'])

classification_df['colour_label'] = colour_labels
classification_df['shape_label'] = shape_labels

shuffled_df = classification_df.sample(frac=1).reset_index(drop=True)

shuffled_colour_labels = list(shuffled_df['colour_label'])
shuffled_shape_labels = list(shuffled_df['shape_label'])

shuffled_df = shuffled_df.drop('colour_label', axis=1)
shuffled_df = shuffled_df.drop('shape_label', axis=1)
shuffled_embeddings = shuffled_df.values.tolist()

# No test set is used; this model is concerned with getting probability embeddings for attributes, not classifying them at this stage
X_train = shuffled_embeddings
y_train_colour = shuffled_colour_labels
y_train_shape = shuffled_shape_labels

# Train two separate SVMs, one for colour and a second for shape
from sklearn import metrics, svm
import matplotlib.pyplot as plt

# Use scikitlearn SVC model to learn colour and shape
colour_embedder = svm.SVC(gamma=0.001, probability=True)
colour_embedder.fit(X_train, y_train_colour)
shape_embedder = svm.SVC(gamma=0.001, probability=True)
shape_embedder.fit(X_train, y_train_shape)

# The model has now been trained on the complete dataset
# This model is now used to generate embeddings (from predicited probabilities)
for df, set_type in zip(dfs, set_types):
    colour_embeddings = colour_embedder.predict_proba(features[set_type])
    shape_embeddings = shape_embedder.predict_proba(features[set_type])

    df[f'colour_vec_svm'] = colour_embeddings.tolist()
    df[f'shape_vec_svm'] = shape_embeddings.tolist()

    # Save the DataFrame to the specified file path
    df.to_csv(f'./data/{data_set}/{set_type}_svm_embedded.csv')
