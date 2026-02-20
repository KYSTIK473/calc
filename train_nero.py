import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
import os
from PIL import Image
import numpy as np
from tqdm import tqdm

class Config:
    DATA_DIR = "data_small/dataset"
    OUTPUT_DIR = "output"
    MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, "best_model.pth")
    IMG_SIZE = 128
    BATCH_SIZE = 32
    EPOCHS = 5
    LEARNING_RATE = 0.001
    DEVICE = torch.device('cpu')
    CLASSES = ['0','1','2','3','4','5','6','7','8','9','add','dec','div','eq','mul','sub','x','y','z']
    NUM_CLASSES = len(CLASSES)

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

class MathSymbolsDataset(Dataset):
    def __init__(self, data_dir, transform=None, class_names=None):
        self.transform = transform
        self.image_paths = []
        self.labels = []
        self.class_to_idx = {cls_name:idx for idx,cls_name in enumerate(class_names)}
        for class_name in class_names:
            class_dir = os.path.join(data_dir, class_name)
            if not os.path.isdir(class_dir): continue
            images = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png','.jpg','.jpeg','.bmp','.tiff'))]
            for img_name in images:
                self.image_paths.append(os.path.join(class_dir, img_name))
                self.labels.append(self.class_to_idx[class_name])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        try:
            image = Image.open(self.image_paths[idx]).convert('RGB')
        except:
            image = Image.new('RGB', (Config.IMG_SIZE, Config.IMG_SIZE), color=0)
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]

def create_model(num_classes):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.BatchNorm1d(512),
        nn.Dropout(p=0.2),
        nn.Linear(512, num_classes)
    )
    return model

def train():
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
    dataset = MathSymbolsDataset(Config.DATA_DIR, transform=transform, class_names=Config.CLASSES)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)

    model = create_model(Config.NUM_CLASSES).to(Config.DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE)
    best_val_acc = 0.0

    for epoch in range(Config.EPOCHS):
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        for images, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{Config.EPOCHS}'):
            images, labels = images.to(Config.DEVICE), labels.to(Config.DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
        train_acc = 100. * train_correct / train_total

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(Config.DEVICE),labels.to(Config.DEVICE)
                outputs = model(images)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        val_acc = 100. * val_correct / val_total

        print(f'Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), Config.MODEL_SAVE_PATH)
            print(f'Best model saved with accuracy: {val_acc:.2f}%')

if __name__ == "__main__":
    train()