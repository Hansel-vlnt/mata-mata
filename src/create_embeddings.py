import os
import glob
import torch
from torchvision import transforms
from PIL import Image
from train import build_model, get_data
import numpy as np

# Configuration
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
INTEGRASI_MODELS_DIR = os.path.join(BASE_DIR, "integrasi", "models")

# Define transform
VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def create_anchors():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Load class names
    _, _, class_names = get_data()
    if not class_names:
        print("No classes found in data/processed")
        return
        
    # 2. Find the trained model
    model_paths = glob.glob(os.path.join(MODELS_DIR, "*.pth"))
    if not model_paths:
        print("No trained models found in models/ directory! Please run train.py first.")
        return
    
    # Pakai model fold 4 agar cocok dengan app.py
    model_path = os.path.join(MODELS_DIR, "efficientnet_fold4_best.pth")
    if not os.path.exists(model_path):
        print(f"Model {model_path} not found!")
        return
        
    print(f"Using model: {model_path} for embedding extraction")
    
    model = build_model(len(class_names))
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    
    anchors = {}
    
    with torch.no_grad():
        for cls_name in class_names:
            cls_dir = os.path.join(PROCESSED_DIR, cls_name)
            images = glob.glob(os.path.join(cls_dir, "*.[jJ][pP][gG]")) + glob.glob(os.path.join(cls_dir, "*.[pP][nN][gG]"))
            
            if not images:
                continue
                
            # Kita rata-ratakan embedding dari semua foto orang tersebut agar lebih akurat (Average Embedding)
            class_embeddings = []
            for img_path in images:
                img = Image.open(img_path).convert('RGB')
                tensor = VAL_TRANSFORM(img).unsqueeze(0).to(device)
                emb = model.get_embedding(tensor).squeeze(0) # Ukuran (512)
                class_embeddings.append(emb)
                
            # Hitung rata-rata dan normalisasi ulang
            avg_emb = torch.mean(torch.stack(class_embeddings), dim=0)
            avg_emb = torch.nn.functional.normalize(avg_emb, dim=0)
            
            anchors[cls_name] = avg_emb
            print(f"Created Anchor for {cls_name} (Averaged {len(images)} images)")
            
    # Save anchors
    os.makedirs(INTEGRASI_MODELS_DIR, exist_ok=True)
    out_path = os.path.join(INTEGRASI_MODELS_DIR, "anchors.pt")
    torch.save(anchors, out_path)
    print(f"\nReference Anchors successfully saved to: {out_path}")
    print("Sekarang Anda bisa menjalankan integrasi/app.py!")

if __name__ == "__main__":
    create_anchors()
