###########################
# Import Python Packages
###########################
import os
import ssl
from datetime import datetime
from PIL import Image

# Workaround for SSL certificate verification failure on macOS
ssl._create_default_https_context = ssl._create_unverified_context

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.v2 as transforms_v2
from torch.utils.tensorboard import SummaryWriter
from torcheval.metrics.functional import (
    multiclass_accuracy,
    multiclass_f1_score
)
from dl_utils import (
    train_one_epoch, 
    test, 
    plot_confusion_matrix, 
    get_classification_report, 
    plot_misclassified_images
)
from model import PretrainedViT_B_16


####################
# Hyperparameters
####################
learning_rate = 1e-4 # Lower learning rate for fine-tuning
batch_size = 32
epochs = 30
patience = 7
label_smoothing = 0.1


####################
# Custom YOLO Dataset
####################
class YOLODataset(Dataset):
    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform
        self.images_dir = os.path.join(root, "images")
        self.labels_dir = os.path.join(root, "labels")
        
        # List all image files
        self.image_files = [f for f in os.listdir(self.images_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))]
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.images_dir, img_name)
        
        # Load image
        image = Image.open(img_path).convert("RGB")
        
        # Load label
        label_name = os.path.splitext(img_name)[0] + ".txt"
        label_path = os.path.join(self.labels_dir, label_name)
        
        with open(label_path, 'r') as f:
            line = f.readline()
            if not line:
                raise ValueError(f"Empty label file: {label_path}")
            class_id = int(line.split()[0])
            
        if self.transform:
            image = self.transform(image)
            
        return image, class_id


####################
# Dataset Preparation
####################
# Advanced Data Augmentation for Training
train_trans = transforms_v2.Compose([
    transforms_v2.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms_v2.RandomHorizontalFlip(),
    transforms_v2.RandomVerticalFlip(),
    transforms_v2.RandomRotation(15),
    transforms_v2.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
    transforms_v2.ToImage(),
    transforms_v2.ToDtype(torch.float32, scale=True),
    transforms_v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Standard Transforms for Validation/Test
eval_trans = transforms_v2.Compose([
    transforms_v2.Resize((224, 224)),
    transforms_v2.ToImage(),
    transforms_v2.ToDtype(torch.float32, scale=True),
    transforms_v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Define path to the dataset
# On Kaggle, datasets are usually in /kaggle/input/dataset-name
dataset_path = "/Users/peerawatsomsurat/deep learning/DL_FinalProject/Coffee bean v1.v2i.yolov11"

# Check if running on Kaggle
if os.path.exists("/kaggle/input"):
    for folder in os.listdir("/kaggle/input"):
        potential_path = os.path.join("/kaggle/input", folder)
        if os.path.isdir(potential_path) and ("coffee" in folder.lower() or "bean" in folder.lower()):
            dataset_path = potential_path
            print(f"Kaggle detected. Using dataset at: {dataset_path}")
            break

# Check if running in Docker with mounted volume
elif os.path.exists("/app/dataset"):
    dataset_path = "/app/dataset"
    print(f"Docker detected. Using dataset at: {dataset_path}")

# Define DataSet for train, valid, and test
train_ds = YOLODataset(root=os.path.join(dataset_path, "train"), transform=train_trans)
valid_ds = YOLODataset(root=os.path.join(dataset_path, "valid"), transform=eval_trans)
test_ds = YOLODataset(root=os.path.join(dataset_path, "test"), transform=eval_trans)

# Class names from data.yaml
class_names = ['Black', 'Broken', 'Immature', 'Insect Damaged', 'Normal']
num_classes = len(class_names)

# Dataset sizes
print(f"Train set: {len(train_ds)} samples")
print(f"Valid set: {len(valid_ds)} samples")
print(f"Test set: {len(test_ds)} samples")

# Define DataLoader for train, valid, and test
# num_workers=0 is safer for most environments
train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
valid_dl = DataLoader(valid_ds, batch_size=batch_size, shuffle=False, num_workers=0)
test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)


####################
# Model Training & Evaluation
####################
if __name__ == "__main__":
    # Detect computing device
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using {device} device")
    
    # Model
    model = PretrainedViT_B_16(num_classes=num_classes, fine_tune=True).to(device) 
    print(model)

    # Setup tensorboard
    writer = SummaryWriter(f'./runs/trainer_{model._get_name()}_{datetime.now().strftime("%Y%m%d-%H%M%S")}')

    # Specify loss function with Label Smoothing
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    # Specify optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.05)

    # Specify OneCycleLR scheduler
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=learning_rate*10, 
        steps_per_epoch=len(train_dl), 
        epochs=epochs
    )

    # Training loop
    best_vloss = 100000.
    epochs_no_improve = 0

    for epoch in range(epochs):
        print(f"Epoch {epoch+1} / {epochs}")
        
        # Custom training one epoch to include scheduler.step() per batch
        model.train()
        running_loss = 0.
        for i, (X, y) in enumerate(train_dl):
            X, y = X.to(device), y.to(device).long()
            optimizer.zero_grad()
            pred = model(X)
            loss = loss_fn(pred, y)
            loss.backward()
            optimizer.step()
            scheduler.step() # Step per batch for OneCycleLR
            running_loss += loss.item()
            
        avg_train_loss = running_loss / len(train_dl)
        
        # Evaluation
        _, train_y_preds, train_y_trues = test(train_dl, model, loss_fn, device)
        val_loss, val_y_preds, val_y_trues = test(valid_dl, model, loss_fn, device)
        
        # Performance metrics
        train_perf = {
            'accuracy': multiclass_accuracy(train_y_preds.cpu(), train_y_trues.cpu(), num_classes=num_classes).item(),
            'f1': multiclass_f1_score(train_y_preds.cpu(), train_y_trues.cpu(), num_classes=num_classes).item(),
        }
        
        val_perf = {
            'accuracy': multiclass_accuracy(val_y_preds.cpu(), val_y_trues.cpu(), num_classes=num_classes).item(),
            'f1': multiclass_f1_score(val_y_preds.cpu(), val_y_trues.cpu(), num_classes=num_classes).item(),
        }
        
        print(f"Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_perf['accuracy']:.4f}")

        # Log model training performance
        writer.add_scalars('Loss', {'train': avg_train_loss, 'valid': val_loss}, epoch)
        writer.add_scalars('Accuracy', {'train': train_perf['accuracy'], 'valid': val_perf['accuracy']}, epoch)
        writer.add_scalars('F1', {'train': train_perf['f1'], 'valid': val_perf['f1']}, epoch)

        # Track best performance, and save the model's state
        if val_loss < best_vloss:
            best_vloss = val_loss
            torch.save(model.state_dict(), 'model_best_vloss.pth')
            print(f'Saved best model to model_best_vloss.pth (val_loss: {val_loss:.4f})')
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    print("Done!")


    ###########################
    # Evaluate on the Test Set
    ###########################
    # Load the best model
    model_best = PretrainedViT_B_16(num_classes=num_classes, fine_tune=True).to(device)
    model_best.load_state_dict(torch.load('model_best_vloss.pth', weights_only=True))

    # Performance on test set
    test_loss, test_y_preds, test_y_trues, test_images = test(test_dl, model_best, loss_fn, device, return_images=True)

    test_perf = {
        'accuracy': multiclass_accuracy(test_y_preds.cpu(), test_y_trues.cpu(), num_classes=num_classes).item(),
        'f1': multiclass_f1_score(test_y_preds.cpu(), test_y_trues.cpu(), num_classes=num_classes).item(),
    }

    print(f"\nFinal Test Results:")
    print(f"Loss: {test_loss:.4f}, Accuracy: {test_perf['accuracy']*100:.2f}%, F1-Score: {test_perf['f1']*100:.2f}%")

    # Extra evaluation
    print("\nClassification Report (Test Set):")
    print(get_classification_report(test_y_trues.cpu().numpy(), test_y_preds.cpu().numpy(), class_names))

    plot_confusion_matrix(test_y_trues.cpu().numpy(), test_y_preds.cpu().numpy(), class_names, save_path='confusion_matrix_test.png')
    plot_misclassified_images(test_images, test_y_trues.cpu().numpy(), test_y_preds.cpu().numpy(), class_names, save_path='misclassified_test.png')

