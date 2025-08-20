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

# # Hala's method for Custom resnet model (a reduction in the final layers to a specified quantity)
# class CustomResNet(nn.Module):
#     def __init__(self):
#         super(CustomResNet, self).__init__()
#         resnet = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
#         self.resnet = nn.Sequential(*list(resnet.children())[:-2])  # Keep layers except the last ones
#         self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
#         # self.fc = nn.Linear(resnet.fc.in_features, 16)
#         self.fc = nn.Linear(resnet.fc.in_features, feature_count)

#     def forward(self, x):
#         x = self.resnet(x)
#         x = self.avgpool(x)
#         x = x.view(x.size(0), -1)
#         x = self.fc(x)
#         return x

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
    feature_count = int(sys.argv[3])
except:
    print("Supply:\n1. Set name (e.g. single_object)\n2. Set type (e.g. 'val')\n3. Embeddings count (int)")
    quit()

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
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
model.classifier = nn.Sequential(
    nn.Linear(model.last_channel, 100),
    nn.ReLU(),  # Optional: Add activation
    nn.Dropout(0.1)  # Optional: Add dropout
)

# Use GPU if available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

# Get features
progress_bar = tqdm.tqdm(total=len(images), desc=f"Processing {set_type} image embeddings")
features_ = feature_vec(dataset, model)
features = np.vstack(features_)
progress_bar.close()

pca = PCA(n_components=24)
compressed_features = pca.fit_transform(features.tolist())


df[f'imagevec_{feature_count}'] = compressed_features.tolist() 

# Save the DataFrame to the specified file path
df.to_csv(f'./data/{set_name}/{set_type}_mncp_embedded.csv')