###########################
# Import Python Packages
###########################
import os
from datetime import datetime
from PIL import Image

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
from model import PretrainedEfficientNetB0


####################
# Hyperparameters
####################
learning_rate = 1e-3    
batch_size = 32         
epochs = 20              
patience = 5             


####################
# Custom YOLO Dataset
####################
class YOLODataset(Dataset):
    """
    Custom Dataset for YOLO-formatted classification datasets.
    YOLOv11 classification export typically puts images in `images/` and labels in `labels/`.
    However, for simple classification, each image should have exactly one label.
    """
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
        
        # Load label (YOLO format: class_id x_center y_center width height)
        # For classification, we assume the first value in the first line is the class index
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
# Define a transform
trans = transforms_v2.Compose([
    transforms_v2.Resize((224, 224)),
    transforms_v2.ToImage(),  # Convert to tensor (C, H, W)
    transforms_v2.ToDtype(torch.float32, scale=True),    # Converts the input to a type float32, and rescale from [0, 255] to [0, 1]
    transforms_v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # Normalize a tensor with mean and standard deviation.
])

# Define path to the dataset
dataset_path = "/Users/peerawatsomsurat/deep learning/DL_FinalProject/Coffee bean v1.v2i.yolov11"

# Define DataSet for train, valid, and test
train_ds = YOLODataset(root=os.path.join(dataset_path, "train"), transform=trans)
valid_ds = YOLODataset(root=os.path.join(dataset_path, "valid"), transform=trans)
test_ds = YOLODataset(root=os.path.join(dataset_path, "test"), transform=trans)

# Class names from data.yaml
class_names = ['Black', 'Broken', 'Immature', 'Insect Damaged', 'Normal']
num_classes = len(class_names)

# Dataset sizes
print(f"Train set: {len(train_ds)} samples")
print(f"Valid set: {len(valid_ds)} samples")
print(f"Test set: {len(test_ds)} samples")

# Define DataLoader for train, valid, and test
train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
valid_dl = DataLoader(valid_ds, batch_size=batch_size, shuffle=False)
test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False)


####################
# Model
####################
# Detect computing device on your computer
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")
    
# Use the PretrainedEfficientNetB0 model
model = PretrainedEfficientNetB0(num_classes=num_classes, fine_tune=True).to(device) 
print(model)

# Try to feed `batch_x` into the model to test the forward pass
batch_x, batch_y = next(iter(train_dl))
y_hat = model(batch_x.to(device))
print(f"Forward pass output shape: {y_hat.shape}")


####################
# Model Training
####################
# Setup tensorboard
writer = SummaryWriter(f'./runs/trainer_{model._get_name()}_{datetime.now().strftime("%Y%m%d-%H%M%S")}')

# Specify loss function
loss_fn = nn.CrossEntropyLoss()

# Specify optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# Specify scheduler
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2)

# Training loop
best_vloss = 100000.
epochs_no_improve = 0

for epoch in range(epochs):
    print(f"Epoch {epoch+1} / {epochs}")
    train_one_epoch(train_dl, model, loss_fn, optimizer, epoch, device, writer)
    train_loss, train_y_preds, train_y_trues = test(train_dl, model, loss_fn, device)
    val_loss, val_y_preds, val_y_trues = test(valid_dl, model, loss_fn, device)
    
    # Update scheduler
    scheduler.step(val_loss)
    
    # Performance metrics
    train_perf = {
        'accuracy': multiclass_accuracy(train_y_preds, train_y_trues, num_classes=num_classes).item(),
        'f1': multiclass_f1_score(train_y_preds, train_y_trues, num_classes=num_classes).item(),
    }
    
    # Performance metrics
    val_perf = {
        'accuracy': multiclass_accuracy(val_y_preds, val_y_trues, num_classes=num_classes).item(),
        'f1': multiclass_f1_score(val_y_preds, val_y_trues, num_classes=num_classes).item(),
    }
    
    # Log model training performance
    writer.add_scalars('Train vs. Valid/loss', 
        {'train':train_loss, 'valid': val_loss}, 
        epoch)
    writer.add_scalars(
        'Performance/acc', 
        {'train':train_perf['accuracy'], 'valid': val_perf['accuracy']},
        epoch)
    writer.add_scalars(
        'Performance/f1', 
        {'train':train_perf['f1'], 'valid': val_perf['f1']},
        epoch)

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
model_best = PretrainedEfficientNetB0(num_classes=num_classes, fine_tune=True).to(device)
model_best.load_state_dict(torch.load('model_best_vloss.pth', weights_only=True))

# Use the best model on the training set
train_loss, train_y_preds, train_y_trues = test(train_dl, model_best, loss_fn, device)

# Performance metrics on the training set
train_perf = {
    'accuracy': multiclass_accuracy(train_y_preds, train_y_trues, num_classes=num_classes).item(),
    'f1': multiclass_f1_score(train_y_preds, train_y_trues, num_classes=num_classes).item(),
}

# Use the best model on the test set
test_loss, test_y_preds, test_y_trues, test_images = test(test_dl, model_best, loss_fn, device, return_images=True)

# Performance metrics
test_perf = {
    'accuracy': multiclass_accuracy(test_y_preds, test_y_trues, num_classes=num_classes).item(),
    'f1': multiclass_f1_score(test_y_preds, test_y_trues, num_classes=num_classes).item(),
}

print(f"Train: loss={train_loss:>8f}, acc={(100*train_perf['accuracy']):>0.1f}%, f1={(100*train_perf['f1']):>0.1f}%")
print(f"Test: loss={test_loss:>8f}, acc={(100*test_perf['accuracy']):>0.1f}%, f1={(100*test_perf['f1']):>0.1f}%")

# Extra evaluation
print("\nClassification Report (Test Set):")
print(get_classification_report(test_y_trues.cpu().numpy(), test_y_preds.cpu().numpy(), class_names))

plot_confusion_matrix(test_y_trues.cpu().numpy(), test_y_preds.cpu().numpy(), class_names, save_path='confusion_matrix_test.png')
print("Confusion matrix saved to confusion_matrix_test.png")

plot_misclassified_images(test_images, test_y_trues.cpu().numpy(), test_y_preds.cpu().numpy(), class_names, save_path='misclassified_test.png')
print("Misclassified images saved to misclassified_test.png")
