import torch
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix


def train_one_epoch(
        dataloader, model, loss_fn, 
        optimizer, epoch, 
        device, writer,
        log_step_interval=5):
    # Size of the dataset
    size = len(dataloader.dataset)

    # Training mode
    model.train()

    # Keep track of the loss
    running_loss = 0.
    last_loss = 0.

    # We use enumerate to track the batch index
    for i, batch in enumerate(dataloader):
        X, y = batch
        X, y = X.to(device), y.to(device)

        # zero the parameter gradients
        optimizer.zero_grad()

        # Prediction (i.e., forward)
        pred = model(X)

        # Compute loss
        loss = loss_fn(pred, y)

        # Backpropagation
        loss.backward()  # calculate the backward gradients
        optimizer.step()  # adjust model's weights based on the observed gradients

        # Keep track of the loss
        running_loss += loss.item()
        if (i+1) % log_step_interval == 0:
            last_loss = running_loss / log_step_interval
            current = (i + 1) * len(X)
            print(f"loss: {last_loss:>7f}  [{current:>5d}/{size:>5d}]")
            # Log the running loss
            writer.add_scalar(
                'Loss/train_running',
                last_loss,
                epoch * len(dataloader) + i
            )
            running_loss = 0.


def test(dataloader, model, loss_fn, device, return_images=False):
    num_batches = len(dataloader)

    # Test mode
    model.eval()

    # Predict on test set
    loss = 0
    y_preds, y_trues = [], []
    images = []
    with torch.no_grad():
        for X, y in dataloader:
            X_dev, y_dev = X.to(device), y.to(device)
            # Prediction
            pred = model(X_dev)
            y_pred = pred.argmax(1)

            # Compute loss
            loss += loss_fn(pred, y_dev).item()
            
            # Performance metrics
            y_preds.append(y_pred)
            y_trues.append(y_dev)
            if return_images:
                images.append(X.cpu())

    y_preds = torch.cat(y_preds)
    y_trues = torch.cat(y_trues)

    # Average loss
    loss /= num_batches

    if return_images:
        images = torch.cat(images)
        return loss, y_preds, y_trues, images

    return loss, y_preds, y_trues


def plot_predictions(images, labels, preds, class_names):
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    for i, ax in enumerate(axes.flat):
        img = images[i].permute(1, 2, 0).cpu().numpy()
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = std * img + mean
        img = np.clip(img, 0, 1)
        ax.imshow(img)
        ax.set_title(f"True: {class_names[labels[i]]}\nPred: {class_names[preds[i]]}")
        ax.axis('off')
    plt.tight_layout()
    plt.savefig('temp.jpg')


def plot_confusion_matrix(y_trues, y_preds, class_names, save_path='confusion_matrix.png'):
    cm = confusion_matrix(y_trues, y_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def get_classification_report(y_trues, y_preds, class_names):
    return classification_report(y_trues, y_preds, target_names=class_names)


def plot_misclassified_images(images, labels, preds, class_names, max_images=100, save_path='misclassified.png'):
    misclassified_idx = np.where(labels != preds)[0]
    if len(misclassified_idx) == 0:
        print("No misclassified images found.")
        return

    n_images = min(len(misclassified_idx), max_images)
    fig, axes = plt.subplots(int(np.ceil(n_images/3)), 3, figsize=(12, 4 * int(np.ceil(n_images/3))))
    axes = axes.flatten()
    
    for i in range(n_images):
        idx = misclassified_idx[i]
        img = images[idx].permute(1, 2, 0).cpu().numpy()
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = std * img + mean
        img = np.clip(img, 0, 1)
        
        axes[i].imshow(img)
        axes[i].set_title(f"True: {class_names[labels[idx]]}\nPred: {class_names[preds[idx]]}")
        axes[i].axis('off')
    
    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
        
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
