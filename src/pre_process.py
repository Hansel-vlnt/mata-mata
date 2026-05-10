import cv2
import os

def preprocess_iris(input_path, output_path):
    # Membaca gambar dari path input
    image = cv2.imread(input_path)
    
    if image is None:
        print(f"Error: Gambar tidak ditemukan di {input_path}")
        return False
        
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    cv2.imwrite(output_path, gray_image)
    
    return gray_image

if __name__ == "__main__":
    # Menentukan path file input dan output
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_image_path = os.path.join(BASE_DIR, "data", "raw", "Eye_iris.jpg")
    output_image_path = os.path.join(BASE_DIR, "data", "processed", "Eye_iris_grayscale.jpg")
    
    preprocess_iris(input_image_path, output_image_path)
