import torch
import torch.nn as nn
import torchvision.transforms.v2 as transforms_v2
from PIL import Image
import cv2
import numpy as np
import os
import sys

# Ensure the script can find model.py in the Iteration3 folder
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)

try:
    from model import PretrainedViT_B_16
except ImportError:
    print(f"Error: Could not import PretrainedViT_B_16 from model.py in {script_dir}")
    sys.exit(1)

class CoffeeBeanRealtimeDetector:
    def __init__(self, model_path):
        # Auto-detect hardware (MPS for Mac, CUDA for Nvidia, or CPU)
        self.device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"--- Running Inference on: {self.device} ---")
        
        # Load the selected model
        self.model = PretrainedViT_B_16(num_classes=5, fine_tune=True).to(self.device)
        try:
            state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state_dict)
            print(f"Successfully loaded model from: {model_path}")
        except Exception as e:
            print(f"Error loading model weights: {e}")
            sys.exit(1)
            
        self.model.eval()
        
        # Preprocessing matching your training pipeline
        self.transform = transforms_v2.Compose([
            transforms_v2.Resize((224, 224)),
            transforms_v2.ToImage(),
            transforms_v2.ToDtype(torch.float32, scale=True),
            transforms_v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        self.class_names = ['Black', 'Broken', 'Immature', 'Insect Damaged', 'Normal']
        # BGR Colors for labels
        self.colors = [(0, 0, 0), (0, 165, 255), (100, 255, 100), (0, 0, 255), (255, 0, 255)]

    def adjust_image(self, frame, brightness, contrast):
        alpha = contrast / 50.0  
        beta = (brightness - 50) * 2 
        return cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)

    def process_frame(self, frame, conf_thresh=0.5, invert=0, padding=10, min_area=500):
        img_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Threshold logic for bean segmentation
        thresh_type = cv2.THRESH_BINARY_INV if invert == 0 else cv2.THRESH_BINARY
        thresh = cv2.adaptiveThreshold(img_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                      thresh_type, 11, 2)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for cnt in contours:
            if cv2.contourArea(cnt) < min_area: continue
            
            x, y, w, h = cv2.boundingRect(cnt)
            x1, y1 = max(0, x - padding), max(0, y - padding)
            x2, y2 = min(frame.shape[1], x + w + padding), min(frame.shape[0], y + h + padding)
            
            crop_bgr = frame[y1:y2, x1:x2]
            if crop_bgr.size == 0: continue
            
            # Classification inference
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            crop_pil = Image.fromarray(crop_rgb)
            
            with torch.no_grad():
                input_tensor = self.transform(crop_pil).unsqueeze(0).to(self.device)
                outputs = self.model(input_tensor)
                probs = torch.softmax(outputs, dim=1)
                conf, pred = torch.max(probs, 1)
            
            if conf.item() < conf_thresh: continue
            
            class_id = pred.item()
            label = f"{self.class_names[class_id]} {conf.item():.2f}"
            color = self.colors[class_id]
            
            # Use white text for 'Black' category for better readability
            text_color = (0, 0, 0) if class_id == 0 else color
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 2)
            
        return frame

def main():
    # RELATIVE PATHS
    model_path = os.path.join(script_dir, "PretrainedViT_B_16/model_best_vloss.pth")
    # This path can be a video file, an image file, or a camera index (integer)
    source_path = os.path.join(script_dir, "test video/20260420_015019.mp4")
    
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        sys.exit(1)

    detector = CoffeeBeanRealtimeDetector(model_path)
    
    # Check if source is an image
    is_image = False
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
    
    if os.path.exists(source_path) and source_path.lower().endswith(image_extensions):
        frame_static = cv2.imread(source_path)
        if frame_static is None:
            print(f"Error: Could not read image at {source_path}")
            sys.exit(1)
        is_image = True
        print(f"Loaded static image: {source_path}")
    else:
        # Try as video or webcam
        source = source_path if os.path.exists(source_path) else 0
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"Error: Could not open source {source}")
            sys.exit(1)
        print(f"Opened video/camera source: {source}")

    win = "Coffee Bean Tuner"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.startWindowThread() # MacOS responsiveness fix
    
    print("\n--- CONTROLS ---")
    print("Q: Quit | R: Reset Sliders | S: Save Screenshot")
    
    while True:
        if is_image:
            frame = frame_static.copy()
        else:
            ret, frame = cap.read()
            if not ret: 
                # For videos, loop back or break. Here we break.
                break
        
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1: 
            break
            
        # Read current tuning parameters from sliders
        b = 50
        c = 50
        conf = 0.3
        inv = 0

        if b == -1: break # Window closed

        # Apply visual adjustments and run detection
        adjusted = detector.adjust_image(frame, b, c)
        result = detector.process_frame(adjusted.copy(), conf_thresh=conf, invert=inv)
        
        cv2.imshow(win, result)
        
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q') or key == 27: break
        elif key == ord('r'):
            for t, v in [("Brightness", 50), ("Contrast", 50), ("Conf (%)", 50), ("Invert", 0)]:
                cv2.setTrackbarPos(t, win, v)
        elif key == ord('s'):
            cv2.imwrite("snapshot.jpg", result)
            print("Snapshot saved to snapshot.jpg")

    if not is_image:
        cap.release()
    cv2.destroyAllWindows()
    for i in range(5): cv2.waitKey(1)

if __name__ == "__main__":
    main()
