import cv2
import os
import glob
import numpy as np
import matplotlib.pyplot as plt

def crop_and_resize_iris(image, target_size=(224, 224)):
    height, width = image.shape[:2]
    
    # Scale down to width 500 
    scale = 500.0 / width
    small_image = cv2.resize(image, (int(width * scale), int(height * scale)))
    small_gray = cv2.cvtColor(small_image, cv2.COLOR_BGR2GRAY)
    small_gray_blurred = cv2.medianBlur(small_gray, 5)
    
    # Try HoughCircles on small image for pupil
    circles = cv2.HoughCircles(small_gray_blurred, cv2.HOUGH_GRADIENT, 1, 20,
                               param1=50, param2=30, minRadius=5, maxRadius=int(100 * scale))
                               
    best_c = None
    min_dist = float('inf')
    
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for i in circles[0, :]:
            cx, cy = i[0], i[1]
            dist = (cx - (width * scale)/2)**2 + (cy - (height * scale)/2)**2
            
            if dist < (150)**2:  # Harus berada relatif di tengah
                if 0 <= cx < int(width*scale) and 0 <= cy < int(height*scale):
                    # Filter tambahan: titik tengah harus cukup gelap (pupil), bukan pantulan cahaya
                    y1, y2 = max(0, cy-2), min(int(height*scale), cy+3)
                    x1, x2 = max(0, cx-2), min(int(width*scale), cx+3)
                    brightness = np.mean(small_gray[y1:y2, x1:x2])
                    
                    if brightness < 120:  # Abaikan lingkaran yang terlalu terang (glint)
                        if dist < min_dist:
                            min_dist = dist
                            best_c = i
                    
    if best_c is not None:
        x, y, r = best_c
        center_x = int(x / scale)
        center_y = int(y / scale)
        radius = int(r / scale)
        # Iris umumnya 3.5x lebih besar dari pupil
        iris_radius = int(radius * 3.5)
    else:
        # Default fallback jika tidak ditemukan
        center_x, center_y = width // 2, height // 2
        iris_radius = min(height, width) // 6
            
    # Pastikan radius tidak melebihi gambar
    max_possible_radius = min(min(center_x, width - center_x), min(center_y, height - center_y))
    if iris_radius > max_possible_radius or iris_radius < 50:
        iris_radius = max_possible_radius
        
    # Hitung Bounding Box (Persegi)
    side = iris_radius * 2
    x1 = max(0, center_x - iris_radius)
    y1 = max(0, center_y - iris_radius)
    x2 = x1 + side
    y2 = y1 + side
    
    # Penyesuaian batas jika keluar dari dimensi gambar
    if x2 > width:
        x2 = width
        x1 = x2 - side
    if y2 > height:
        y2 = height
        y1 = y2 - side
        
    # Jika karena alasan tertentu side <= 0, fallback ke crop tengah maksimal
    if x1 < 0 or y1 < 0 or side <= 0:
        side = min(width, height)
        x1 = (width - side) // 2
        y1 = (height - side) // 2
        x2 = x1 + side
        y2 = y1 + side
        
    cropped_image = image[y1:y2, x1:x2]
    
    # Resize ke 224x224
    resized_image = cv2.resize(cropped_image, target_size, interpolation=cv2.INTER_AREA)
    return resized_image

def visualize_preprocessing(original_bgr, cropped_bgr, output_path=None):
    """
    Menampilkan perbandingan gambar asli dan hasil crop dalam format RGB.
    """
    # OpenCV menggunakan BGR, Matplotlib menggunakan RGB
    original_rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)
    cropped_rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
    
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.title(f"Original Image\n{original_rgb.shape}")
    plt.imshow(original_rgb)
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.title(f"Cropped & Resized for EfficientNet\n{cropped_rgb.shape}")
    plt.imshow(cropped_rgb)
    plt.axis('off')
    
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path)
        print(f"Visualisasi disimpan di: {output_path}")
    else:
        plt.show()
    plt.close()

def main():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
    PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
    
    if not os.path.exists(RAW_DIR):
        print(f"Directory {RAW_DIR} tidak ditemukan!")
        return
        
    # Mencari semua file gambar di dalam subfolder data/raw/
    image_paths = glob.glob(os.path.join(RAW_DIR, "**", "*.[jJ][pP][gG]"), recursive=True)
    image_paths.extend(glob.glob(os.path.join(RAW_DIR, "**", "*.[pP][nN][gG]"), recursive=True))
    
    if not image_paths:
        print(f"Tidak ada gambar yang ditemukan di dalam {RAW_DIR}")
        return
        
    print(f"Ditemukan {len(image_paths)} gambar untuk diproses.")
    
    for i, img_path in enumerate(image_paths):
        # Membaca gambar
        image = cv2.imread(img_path)
        if image is None:
            print(f"Gagal membaca gambar: {img_path}")
            continue
            
        # Proses Crop dan Resize
        processed_image = crop_and_resize_iris(image)
        
        # Ekstrak nama folder (nama orang) dan nama file
        rel_path = os.path.relpath(img_path, RAW_DIR)
        person_name = os.path.dirname(rel_path)
        file_name = os.path.basename(img_path)
        
        # Buat direktori output jika belum ada
        output_dir = os.path.join(PROCESSED_DIR, person_name)
        os.makedirs(output_dir, exist_ok=True)
        
        # Simpan hasil crop dalam format aslinya (RGB/BGR)
        output_path = os.path.join(output_dir, file_name)
        cv2.imwrite(output_path, processed_image)
        print(f"Saved processed image to: {output_path}")
        
        # Tampilkan visualisasi untuk gambar pertama saja sebagai contoh
        if i == 0:
            print("Menampilkan visualisasi untuk gambar pertama...")
            viz_path = os.path.join(BASE_DIR, "sample_visualization.png")
            visualize_preprocessing(image, processed_image, output_path=viz_path)

if __name__ == "__main__":
    main()
