import os
import sys
import torch
import cv2
import argparse
from torchvision import transforms
from PIL import Image

# Import fungsi dari file lain
from train import build_model
from pre_process import crop_and_resize_iris

PROCESSED_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "processed")

def get_class_names():
    if not os.path.exists(PROCESSED_DIR):
        print("Folder data/processed belum ada. Jalankan pre_process.py terlebih dahulu.")
        sys.exit(1)
    classes = sorted([d for d in os.listdir(PROCESSED_DIR) if os.path.isdir(os.path.join(PROCESSED_DIR, d))])
    class_names = [c for c in classes if c.lower() != 'atta']
    return class_names

def predict(image_path, model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Menggunakan device: {device}")
    
    class_names = get_class_names()
    num_classes = len(class_names)
    
    # 1. Load Model
    print("Memuat model...")
    model = build_model(num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # 2. Preprocessing Gambar Baru
    print(f"Memproses gambar: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        print(f"Gagal membaca gambar: {image_path}")
        return
        
    # Gunakan fungsi crop_and_resize_iris yang sama dengan pre_process.py
    processed_image = crop_and_resize_iris(image)
    
    # Convert OpenCV BGR ke PIL RGB
    processed_image_rgb = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(processed_image_rgb)
    
    # Transformasi yang sama dengan validasi di train.py
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    input_tensor = val_transform(pil_img).unsqueeze(0).to(device) # Tambah batch dimension
    
    # 3. Prediksi
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)
        
    predicted_class = class_names[predicted_idx.item()]
    print("\n" + "="*40)
    print(f"🎯 HASIL PREDIKSI: {predicted_class}")
    print(f"📊 CONFIDENCE:     {confidence.item()*100:.2f}%")
    print("="*40)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inferensi Model Biometrik Iris")
    parser.add_argument("--image", type=str, required=True, help="Path ke gambar mata (raw)")
    parser.add_argument("--model", type=str, required=True, help="Path ke file model (.pth)")
    args = parser.parse_args()
    
    predict(args.image, args.model)
