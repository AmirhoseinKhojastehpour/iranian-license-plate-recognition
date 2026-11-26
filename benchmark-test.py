import time
import os
import cv2
import torch
from pathlib import Path
from ultralytics import YOLO

# Paths
image_folder = Path("assets/benchmark-images")
image_paths = list(image_folder.glob("*.jpg"))

# Load model
model_path = Path("models/best.pt")
model = YOLO(str(model_path))

# Start time measurement
start_time = time.time()

# Image count
total_images = len(image_paths)
processing_times = []

# Process each image
for image_path in image_paths:
    img = cv2.imread(str(image_path))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Start processing time
    img_start_time = time.time()
    
    # Plate and character detection
    results = model.predict(img_rgb)
    
    # Log the processing time
    img_processing_time = time.time() - img_start_time
    processing_times.append(img_processing_time)

# Calculate results
avg_time = sum(processing_times) / total_images
min_time = min(processing_times)
max_time = max(processing_times)
fps = total_images / (time.time() - start_time)

# Print results
print(f"Total images processed: {total_images}")
print(f"Average processing time per image: {avg_time:.4f} seconds")
print(f"Min processing time: {min_time:.4f} seconds")
print(f"Max processing time: {max_time:.4f} seconds")
print(f"FPS (Frames per Second): {fps:.2f}")
