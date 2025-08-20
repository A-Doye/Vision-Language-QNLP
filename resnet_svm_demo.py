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
    set_name = sys.argv[1]
    set_type = sys.argv[2]
except:
    print("Supply:\n1. Set name (e.g. single_object)\n2. Set type (e.g. 'val')\n3. Embeddings count (int)")
    quit()

df = pd.read_csv(f"./data/{set_name}/{set_type}.csv")

image_folder = f"./data/{set_name}/images/{set_type}"
images=[os.getcwd()+f"\\data\\{set_name}\\images\\{x}" for x in df['file_name']]
# images=[os.getcwd()+f"\\data\\{set_name}\\images\\{set_type}\\{x}" for x in df['file_name']]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Preprocess images using defined transform
dataset = ImageDataset(image_filenames=images, transform=transform, image_folder=image_folder)

# Instantiate the custom model (with pretrained weights)
model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
model.eval() 

# Use GPU if available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

# Get features
progress_bar = tqdm.tqdm(total=len(images), desc=f"Processing {set_type} image embeddings")
features_ = feature_vec(dataset, model)
features = np.vstack(features_)
progress_bar.close()

# df[f'imagevec_full'] = features.tolist() 

# Add individual colour and shape labels to the dataframe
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

data = features.tolist() 
image_count = len(data)

columns = []
for i in range(len(data[0])):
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
from sklearn import metrics, svm
import matplotlib.pyplot as plt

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

# Save the DataFrame to the specified file path
df.to_csv(f'./data/{set_name}/{set_type}_fullembedded.csv')
