import cv2
import os
from ultralytics import YOLO  # Pastikan YOLOv8 sudah diinstal: pip install ultralytics

def crop_and_resize_faces_yolo(input_folder, output_folder, img_size=(200, 200)):
    # Load YOLOv8 face detection model
    face_detector = YOLO('yolov8n-face.pt')  # Gunakan model YOLOv8 untuk deteksi wajah
    
    # Create output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    # Loop through each subfolder (class) in the dataset folder
    for subfolder in os.listdir(input_folder):
        subfolder_path = os.path.join(input_folder, subfolder)
        if not os.path.isdir(subfolder_path):
            continue
        
        # Create a corresponding output subfolder for cropped images
        output_subfolder = os.path.join(output_folder, subfolder)
        if not os.path.exists(output_subfolder):
            os.makedirs(output_subfolder)
        
        # Loop through each image in the subfolder
        for img_name in os.listdir(subfolder_path):
            img_path = os.path.join(subfolder_path, img_name)
            img = cv2.imread(img_path)
            
            if img is None:
                print(f"Error loading image {img_path}")
                continue
            
            # Use YOLO to detect faces
            results = face_detector(img)  # Deteksi wajah menggunakan YOLO
            faces = results[0].boxes.xyxy  # Ambil koordinat bounding box (x_min, y_min, x_max, y_max)
            
            # Process each detected face
            for box in faces:
                x_min, y_min, x_max, y_max = map(int, box)  # Konversi koordinat menjadi integer
                face_img = img[y_min:y_max, x_min:x_max]  # Crop area wajah
                resized_face = cv2.resize(face_img, img_size)  # Resize ke ukuran yang diinginkan
                
                # Save the cropped and resized face to the output folder
                output_img_path = os.path.join(output_subfolder, img_name)
                cv2.imwrite(output_img_path, resized_face)
                
                print(f"Cropped and saved face to {output_img_path}")
                break  # Jika hanya membutuhkan wajah pertama, keluar dari loop

# Set input and output directories
input_folder = 'Dataset_Asli/dataset_train'  # Folder dengan gambar asli
output_folder = 'Dataset/dataset_train_cropped'  # Folder untuk menyimpan gambar yang telah di-crop

# Run the cropping function
crop_and_resize_faces_yolo(input_folder, output_folder)
