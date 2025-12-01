import os
import cv2
import csv
from ultralytics import YOLO

# ==============================================
# PATHS (EDIT ONLY IF YOUR PATHS DIFFER)
# ==============================================

model_path = r"D:\Research UL Lafayette\From September 3, 2025\Prototype Learning\Code\runs\detect\train2\weights\best.pt"

input_nonprog = r"D:\Research UL Lafayette\From September 3, 2025\Prototype Learning\Code\Dataset_Classified\non_progressor_knee_only"
input_prog = r"D:\Research UL Lafayette\From September 3, 2025\Prototype Learning\Code\Dataset_Classified\progressor_knee_only"

output_nonprog = r"D:\Research UL Lafayette\From September 3, 2025\Prototype Learning\Code\Dataset_Classified\non_progressor_cropped"
output_prog = r"D:\Research UL Lafayette\From September 3, 2025\Prototype Learning\Code\Dataset_Classified\progressor_cropped"

csv_path = r"D:\Research UL Lafayette\From September 3, 2025\Prototype Learning\Code\final_knee_dataset.csv"

# Create output dirs
os.makedirs(output_nonprog, exist_ok=True)
os.makedirs(output_prog, exist_ok=True)

# Load YOLO model
model = YOLO(model_path)

# ==============================================
# Crop helper
# ==============================================

def crop_and_resize(image, box, output_size=512, pad=20):
    x1, y1, x2, y2 = box

    # Add padding
    x1 = max(int(x1) - pad, 0)
    y1 = max(int(y1) - pad, 0)
    x2 = min(int(x2) + pad, image.shape[1])
    y2 = min(int(y2) + pad, image.shape[0])

    crop = image[y1:y2, x1:x2]

    # Resize to 512x512
    crop = cv2.resize(crop, (output_size, output_size), interpolation=cv2.INTER_AREA)
    return crop

# ==============================================
# Process folder
# ==============================================

def process_folder(input_folder, output_folder, label, writer):
    files = [f for f in os.listdir(input_folder)
             if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))]

    for fname in files:
        image_path = os.path.join(input_folder, fname)
        img = cv2.imread(image_path)

        if img is None:
            print(f"⚠ Could not read image: {image_path}")
            continue

        # Run YOLO detection
        results = model(img, verbose=False)[0]

        # If no box detected, skip
        if len(results.boxes) == 0:
            print(f"⚠ No knee detected in: {fname}")
            continue

        # Take the highest confidence box
        box = results.boxes[0].xyxy[0].cpu().numpy()
        x1, y1, x2, y2 = box

        cropped = crop_and_resize(img, (x1, y1, x2, y2))

        out_path = os.path.join(output_folder, fname)
        cv2.imwrite(out_path, cropped)

        # Write metadata
        writer.writerow([fname, image_path, out_path, label])

        print(f"✔ Cropped: {fname}")

# ==============================================
# MAIN
# ==============================================

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "original_path", "cropped_path", "label"])

    print("\nProcessing NON-PROGRESSORS...\n")
    process_folder(input_nonprog, output_nonprog, "non-progressor", writer)

    print("\nProcessing PROGRESSORS...\n")
    process_folder(input_prog, output_prog, "progressor", writer)

print("\n\n🎉 DONE — All images cropped successfully!")
print(f"Metadata saved to: {csv_path}")
