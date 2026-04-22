import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import os
import csv

# --- 1. Deep Learning Model (CNN Architecture) ---
class DigitNet(nn.Module):
    def __init__(self):
        super(DigitNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout = nn.Dropout(0.25)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = self.dropout(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return F.log_softmax(self.fc2(x), dim=1)

# --- 2. Image Processing & Segmentation ---
def extract_digits(image_path):
    """Processes image and segments it into individual digit blobs."""
    img = cv2.imread(image_path)
    if img is None: return []
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Adaptive thresholding helps with uneven lighting on receipts or paper
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)
    
    # Find contours and sort them from left-to-right
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bounding_boxes = [cv2.boundingRect(c) for c in contours]
    # Sort by X-coordinate
    sorted_boxes = sorted(bounding_boxes, key=lambda b: b[0])
    
    digit_images = []
    for x, y, w, h in sorted_boxes:
        if w > 5 and h > 10:  # Filter out small noise/dust
            roi = thresh[y:y+h, x:x+w]
            # Resize to 28x28 (standard MNIST size used for training)
            roi = cv2.copyMakeBorder(roi, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)
            roi = cv2.resize(roi, (28, 28), interpolation=cv2.INTER_AREA)
            digit_images.append(roi)
    return digit_images

# --- 3. Batch Processing Engine ---
def run_dataset_ocr(input_folder, output_csv):
    device = torch.device("cpu") # Use "cuda" if you have a GPU
    model = DigitNet().to(device)
    model.eval() # Set to inference mode
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    report_data = []
    print(f"Scanning folder: {input_folder}...")

    for filename in os.listdir(input_folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            path = os.path.join(input_folder, filename)
            digit_blobs = extract_digits(path)
            
            sequence = []
            for blob in digit_blobs:
                tensor_img = transform(Image.fromarray(blob)).unsqueeze(0).to(device)
                with torch.no_grad():
                    output = model(tensor_img)
                    pred = output.argmax(dim=1).item()
                    sequence.append(str(pred))
            
            result_str = "".join(sequence) if sequence else "No digits detected"
            report_data.append([filename, result_str])
            print(f"File: {filename} | Sequence: {result_str}")

    # Save findings to report
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Image File', 'Detected Numbers'])
        writer.writerows(report_data)
    
    print(f"\nTask Complete. Report saved to: {output_csv}")

if __name__ == "__main__":
    DATASET_DIR = r'D:\VSCODE\OCR\archive\images'
    OUTPUT_FILE = 'findings_report.csv'
    
    if not os.path.exists(DATASET_DIR):
        os.makedirs(DATASET_DIR)
        print(f"Directory '{DATASET_DIR}' created. Please add images and restart.")
    else:
        run_dataset_ocr(DATASET_DIR, OUTPUT_FILE)
