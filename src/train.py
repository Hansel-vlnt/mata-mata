import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
from torchvision import transforms, models
from torchvision.models import EfficientNet_B0_Weights
from PIL import Image
import numpy as np
from sklearn.model_selection import StratifiedKFold


# Configuration
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
BATCH_SIZE = 4
EPOCHS = 30
LEARNING_RATE = 1e-3
NUM_FOLDS = 5

class IrisDataset(Dataset):
    def __init__(self, img_paths, labels, transform=None):
        self.img_paths = img_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

def get_data():
    img_paths = []
    labels = []
    class_names = []
    
    # Get classes, sort them to have consistent index
    classes = sorted([d for d in os.listdir(PROCESSED_DIR) if os.path.isdir(os.path.join(PROCESSED_DIR, d))])
    
    label_idx = 0
    for cls_name in classes:    
        class_names.append(cls_name)
        cls_dir = os.path.join(PROCESSED_DIR, cls_name)
        images = glob.glob(os.path.join(cls_dir, "*.[jJ][pP][gG]")) + glob.glob(os.path.join(cls_dir, "*.[pP][nN][gG]"))
        
        for img in images:
            img_paths.append(img)
            labels.append(label_idx)
            
        label_idx += 1
        
    return np.array(img_paths), np.array(labels), class_names

def build_model(num_classes):
    # Load EfficientNet-B0
    model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
    
    # Membekukan tulang punggung (backbone) agar tidak overfit 100% pada dataset kecil
    for param in model.features.parameters():
        param.requires_grad = False
    
    # Modify classifier head with BatchNorm
    num_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.BatchNorm1d(num_features),
        nn.Dropout(p=0.4, inplace=True),  # Increased dropout to prevent 100% accuracy anomaly
        nn.Linear(num_features, num_classes)
    )
    return model

def train_model():
    # Load data paths
    img_paths, labels, class_names = get_data()
    num_classes = len(class_names)
    print(f"Total images: {len(img_paths)}, Classes: {class_names}")
    
    # Augmentations
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    dataset = IrisDataset(img_paths, labels, transform=train_transform)
    val_dataset = IrisDataset(img_paths, labels, transform=val_transform)
    
    skf = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(img_paths, labels)):
        print(f"\n--- Fold {fold + 1}/{NUM_FOLDS} ---")
        
        # Samplers
        train_sampler = SubsetRandomSampler(train_idx)
        val_sampler = SubsetRandomSampler(val_idx)
        
        # num_workers dan pin_memory ditambahkan untuk mempercepat loading data
        train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, sampler=train_sampler, num_workers=2, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, sampler=val_sampler, num_workers=2, pin_memory=True)
        
        # Model setup
        model = build_model(num_classes).to(device)
        
        # Tambahkan Label Smoothing (0.1) untuk mencegah model terlalu "overconfident" / hafal 100%
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # Add weight_decay to penalize large weights and reduce overfitting
        # Kita HANYA melatih classifier head, karena backbone sudah dibekukan
        optimizer = optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
        # Add CosineAnnealingLR to smoothly decrease the learning rate
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
        
        # Inisialisasi model rata-rata (Stochastic Weight Averaging)
        swa_model = AveragedModel(model)
        
        for epoch in range(EPOCHS):
            # Train
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
                
            train_loss = running_loss / len(train_idx)
            train_acc = 100. * correct / total
            
            # Validation
            model.eval()
            val_loss = 0.0
            correct = 0
            total = 0
            
            with torch.no_grad():
                for inputs, targets in val_loader:
                    inputs, targets = inputs.to(device), targets.to(device)
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    
                    val_loss += loss.item() * inputs.size(0)
                    _, predicted = outputs.max(1)
                    total += targets.size(0)
                    correct += predicted.eq(targets).sum().item()
                    
            val_loss = val_loss / len(val_idx)
            val_acc = 100. * correct / total
            
            print(f"Epoch {epoch+1:02d} | Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%")
            
            scheduler.step()
            
            # Selalu update model rata-rata di setiap epoch
            swa_model.update_parameters(model)
            
        # Update BatchNorm stats untuk SWA model setelah semua epoch selesai
        torch.optim.swa_utils.update_bn(train_loader, swa_model, device=device)
        
        # Validasi akhir menggunakan SWA Model
        swa_model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = swa_model(inputs)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        swa_acc = 100. * correct / total
        print(f"Fold {fold+1} SWA (Rata-rata Epoch) Validation Accuracy: {swa_acc:.2f}%")
        
        # Simpan SWA model (menggunakan .module agar formatnya persis sama dengan model biasa untuk di infer.py)
        models_dir = os.path.join(BASE_DIR, "models")
        os.makedirs(models_dir, exist_ok=True)
        torch.save(swa_model.module.state_dict(), os.path.join(models_dir, f"efficientnet_fold{fold+1}_best.pth"))

if __name__ == "__main__":
    train_model()
