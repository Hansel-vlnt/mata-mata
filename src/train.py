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
import math
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import torch.nn.functional as F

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

class ArcFace(nn.Module):
    def __init__(self, in_features, out_features, s=30.0, m=0.50):
        super(ArcFace, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, input, label=None):
        # normalize features
        cosine = F.linear(F.normalize(input), F.normalize(self.weight))
        if label is None:
            return cosine * self.s
            
        sine = torch.sqrt(1.0 - torch.pow(cosine, 2))
        phi = cosine * math.cos(self.m) - sine * math.sin(self.m)
        
        # Condition to avoid numerical issues
        phi = torch.where(cosine > math.cos(math.pi - self.m), phi, cosine - self.m * math.pi)
        
        one_hot = torch.zeros(cosine.size(), device=input.device)
        one_hot.scatter_(1, label.view(-1, 1).long(), 1)
        
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output *= self.s
        return output

class IrisMetricModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # Load EfficientNet-B0
        self.backbone = models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        
        # Freeze backbone agar tidak overfit
        for param in self.backbone.features.parameters():
            param.requires_grad = False
            
        num_features = self.backbone.classifier[1].in_features
        
        # Classifier diubah menjadi proyektor 512-dimensi
        self.backbone.classifier = nn.Sequential(
            nn.BatchNorm1d(num_features),
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512)
        )
        self.arcface = ArcFace(512, num_classes)

    def forward(self, x, labels=None):
        embeddings = self.backbone(x)
        return self.arcface(embeddings, labels)
        
    def get_embedding(self, x):
        return F.normalize(self.backbone(x))

def build_model(num_classes):
    return IrisMetricModel(num_classes)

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
    
    results_dir = os.path.join(BASE_DIR, "result_2")
    os.makedirs(results_dir, exist_ok=True)
    
    all_folds_train_losses = []
    all_folds_train_accs = []
    all_folds_val_losses = []
    all_folds_val_accs = []
    all_folds_swa_accs = []
    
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
        
        # Tambahkan Label Smoothing (0.1) untuk mencegah model terlalu "overconfident"
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # Add weight_decay to penalize large weights and reduce overfitting
        # Kita melatih proyektor embedding dan weight ArcFace
        optimizer = optim.Adam([
            {'params': model.backbone.classifier.parameters()},
            {'params': model.arcface.parameters()}
        ], lr=LEARNING_RATE, weight_decay=1e-4)
        # Add CosineAnnealingLR to smoothly decrease the learning rate
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
        
        # Inisialisasi model rata-rata (Stochastic Weight Averaging)
        swa_model = AveragedModel(model)
        
        # Tracking metrics
        fold_train_losses, fold_train_accs = [], []
        fold_val_losses, fold_val_accs = [], []
        
        for epoch in range(EPOCHS):
            # Train
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                
                optimizer.zero_grad()
                outputs = model(inputs, targets) # Teruskan target ke ArcFace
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
            
            fold_train_losses.append(train_loss)
            fold_train_accs.append(train_acc)
            fold_val_losses.append(val_loss)
            fold_val_accs.append(val_acc)
            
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
        all_targets = []
        all_preds = []
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = swa_model(inputs)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
                
                all_targets.extend(targets.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())
        
        swa_acc = 100. * correct / total
        print(f"Fold {fold+1} SWA (Rata-rata Epoch) Validation Accuracy: {swa_acc:.2f}%")
        
        # --- PLOT LEARNING CURVE ---
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(range(1, EPOCHS+1), fold_train_losses, label='Train Loss', marker='o')
        plt.plot(range(1, EPOCHS+1), fold_val_losses, label='Val Loss', marker='s')
        plt.title(f'Loss Curve - Fold {fold+1} (SWA Acc: {swa_acc:.2f}%)')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.grid(True)
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(range(1, EPOCHS+1), fold_train_accs, label='Train Acc', marker='o')
        plt.plot(range(1, EPOCHS+1), fold_val_accs, label='Val Acc', marker='s')
        plt.title(f'Accuracy Curve - Fold {fold+1} (SWA Acc: {swa_acc:.2f}%)')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy (%)')
        plt.grid(True)
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, f'fold_{fold+1}_learning_curve.png'))
        plt.close()
        
        # --- PLOT CONFUSION MATRIX ---
        cm = confusion_matrix(all_targets, all_preds)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.title(f'Confusion Matrix - Fold {fold+1} (SWA Acc: {swa_acc:.2f}%)')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, f'fold_{fold+1}_confusion_matrix.png'))
        plt.close()
        
        # Simpan SWA model (menggunakan .module agar formatnya persis sama dengan model biasa untuk di infer.py)
        models_dir = os.path.join(BASE_DIR, "models")
        os.makedirs(models_dir, exist_ok=True)
        torch.save(swa_model.module.state_dict(), os.path.join(models_dir, f"efficientnet_fold{fold+1}_best.pth"))
        
        # Simpan metric fold ini untuk dirata-ratakan nanti
        all_folds_train_losses.append(fold_train_losses)
        all_folds_train_accs.append(fold_train_accs)
        all_folds_val_losses.append(fold_val_losses)
        all_folds_val_accs.append(fold_val_accs)
        all_folds_swa_accs.append(swa_acc)

    # === PLOT AVERAGE K-FOLD LEARNING CURVE ===
    avg_train_losses = np.mean(all_folds_train_losses, axis=0)
    avg_train_accs = np.mean(all_folds_train_accs, axis=0)
    avg_val_losses = np.mean(all_folds_val_losses, axis=0)
    avg_val_accs = np.mean(all_folds_val_accs, axis=0)
    
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, EPOCHS+1), avg_train_losses, label='Avg Train Loss', marker='o', color='blue')
    plt.plot(range(1, EPOCHS+1), avg_val_losses, label='Avg Val Loss', marker='s', color='orange')
    plt.title('Average Loss Across All Folds')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(range(1, EPOCHS+1), avg_train_accs, label='Avg Train Acc', marker='o', color='blue')
    plt.plot(range(1, EPOCHS+1), avg_val_accs, label='Avg Val Acc', marker='s', color='orange')
    plt.title('Average Accuracy Across All Folds')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'average_learning_curve.png'))
    plt.close()
    
    overall_swa_acc = np.mean(all_folds_swa_accs)
    print(f"\n{'='*50}")
    print(f"OVERALL SWA VALIDATION ACCURACY (Avg 5 Folds): {overall_swa_acc:.2f}%")
    print(f"{'='*50}")

if __name__ == "__main__":
    train_model()
