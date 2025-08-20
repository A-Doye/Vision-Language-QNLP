# Adapted (and updated for current practices) from https://pytorch.org/hub/pytorch_vision_mobilenet_v2/
import os
import sys
import torch

import numpy as np
import pandas as pd
from PIL import Image

from torchvision import transforms, models
from torch.utils.data import Dataset
import torch.nn as nn

from efficientnet_pytorch import EfficientNet

import tqdm

from sklearn.decomposition import PCA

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
    feature_count = int(sys.argv[2])
except:
    print("Supply:\n1. Set name (e.g. single_object)\n2. Set type (e.g. 'val')\n3. Embeddings count (int)")
    quit()

set_types = ['test', 'train', 'val']

for set_type in set_types:
    df = pd.read_csv(f"./data/{set_name}/{set_type}.csv")

    image_folder = f"./data/{set_name}/images/{set_type}"
    images=[os.getcwd()+f"\\data\\{set_name}\\images\\{x}" for x in df['file_name']]

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Preprocess images using defined transform
    dataset = ImageDataset(image_filenames=images, transform=transform, image_folder=image_folder)

    # Instantiate the custom model (with pretrained weights)
    model = EfficientNet.from_pretrained('efficientnet-b0')

    # Use GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    # Get features
    progress_bar = tqdm.tqdm(total=len(images), desc=f"Processing {set_type} image embeddings")
    features_ = feature_vec(dataset, model)
    features = np.vstack(features_)
    progress_bar.close()

    pca = PCA(n_components=feature_count)
    compressed_features = pca.fit_transform(features.tolist())

    df[f'imagevec_{feature_count}'] = compressed_features.tolist()

    # Save the DataFrame to the specified file path
    df.to_csv(f'./data/{set_name}/{set_type}_en{feature_count}_embedded.csv')