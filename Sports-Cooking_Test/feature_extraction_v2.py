# Extracts both img and text vectors for the dataset

import torch
from torch import nn
import torchvision.models as models
from torchvision.models import ResNet50_Weights

from sentence_transformers import SentenceTransformer

import os
import sys
import pandas as pd
from PIL import Image

class CustomResnet(nn.Module):
    """
    Hala's custom vector reduction function
    """
    def __init__(self):
        super(CustomResnet, self).__init__()
        resnet = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        self.resnet = nn.Sequential(*list(resnet.children())[:-2])  # Keep layers except the last ones
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(resnet.fc.in_features, vector_count)

    def forward(self, x):
        x = self.resnet(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

def get_feature_vector(model, preprocess, image_path):
    """
    Gets vectors for an image using a given model
    Size of feature_vector returned is dependant on model used
    """
    image = Image.open(image_path).convert('RGB')
    # Add dimension to meet expected model dimensions
    image = preprocess(image).unsqueeze(0)

    # Get feature vector with model (Using no_grad as it gradient calculation is unecessary for pure feature extraction)
    with torch.no_grad():
        feature_vector = model(image).squeeze().numpy().tolist()
    return feature_vector

set_name = sys.argv[1]
df = pd.read_csv(f"./data/{set_name}.csv")

# Initialise model with pretrained weights
weights = ResNet50_Weights.IMAGENET1K_V2
vector_count = int(sys.argv[2])
try:
    vector_count = int(sys.argv[2])
    img_model = CustomResnet()
    file_name = f'custom{vector_count}'
except:
    img_model = models.resnet50(weights=weights)
    file_name = 'resnet50'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
img_model.to(device)
img_model.eval()

# Create preprocessor using weights
preprocess=weights.transforms()

image_folder = f"./data/images/{set_name}"

# Extract feature vectors for all images in the folder
feature_vectors = []
for image_name in os.listdir(image_folder):
    image_path = os.path.join(image_folder, image_name)
    if os.path.isfile(image_path):
        feature_vectors.append(get_feature_vector(img_model, preprocess, image_path))
        
# Get feature vectors for the text (Using pretrained SBERT https://pypi.org/project/sentence-transformers/)
text_model = SentenceTransformer('paraphrase-MiniLM-L6-v2')
text_vectors = df.apply(lambda row: text_model.encode(row.sentence).tolist(), axis=1)

# Export to CSV
df = df.assign(text_vec=text_vectors)
df = df.assign(img_vec=feature_vectors)
df.to_csv(f'./data/{set_name}_{file_name}_embeddings.csv')
