import os
import copy
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from torch.utils.data import DataLoader

from dataset import (
    train_df,
    test_df,
    SkinDataset,
    train_transform,
    test_transform
)

from model import SkinCancerModel


# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nUsing Device : {device}\n")


# -----------------------------
# Datasets
# -----------------------------
train_dataset = SkinDataset(train_df, train_transform)
test_dataset = SkinDataset(test_df, test_transform)


train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0
)


# -----------------------------
# Model
# -----------------------------
model = SkinCancerModel().to(device)


# -----------------------------
# Loss Function
# -----------------------------
criterion = nn.CrossEntropyLoss()


# -----------------------------
# Optimizer
# -----------------------------
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0001
)


# -----------------------------
# Training
# -----------------------------
epochs = 3

train_losses = []

best_accuracy = 0
best_model = copy.deepcopy(model.state_dict())


for epoch in range(epochs):

    model.train()

    running_loss = 0

    predictions = []
    labels_list = []

    progress = tqdm(train_loader)

    for images, labels in progress:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, preds = torch.max(outputs, 1)

        predictions.extend(preds.cpu().numpy())
        labels_list.extend(labels.cpu().numpy())

    train_loss = running_loss / len(train_loader)

    train_losses.append(train_loss)

    train_accuracy = accuracy_score(labels_list, predictions)

    print("\n---------------------------")
    print(f"Epoch {epoch+1}/{epochs}")
    print(f"Loss : {train_loss:.4f}")
    print(f"Accuracy : {train_accuracy*100:.2f}%")



    # -----------------------------
    # Validation
    # -----------------------------
    model.eval()

    val_predictions = []
    val_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _, preds = torch.max(outputs, 1)

            val_predictions.extend(preds.cpu().numpy())
            val_labels.extend(labels.cpu().numpy())


    val_accuracy = accuracy_score(val_labels, val_predictions)

    print(f"Validation Accuracy : {val_accuracy*100:.2f}%")

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        best_model = copy.deepcopy(model.state_dict())



print("\nTraining Finished!\n")



# -----------------------------
# Save Model
# -----------------------------
os.makedirs("saved_models", exist_ok=True)

torch.save(
    best_model,
    "saved_models/skin_model.pth"
)

print("Best Model Saved!\n")



# -----------------------------
# Final Metrics
# -----------------------------
precision = precision_score(
    val_labels,
    val_predictions
)

recall = recall_score(
    val_labels,
    val_predictions
)

f1 = f1_score(
    val_labels,
    val_predictions
)

cm = confusion_matrix(
    val_labels,
    val_predictions
)


print("Accuracy :", best_accuracy)

print("Precision :", precision)

print("Recall :", recall)

print("F1 Score :", f1)

print("\nConfusion Matrix\n")

print(cm)



# -----------------------------
# Plot Loss
# -----------------------------
plt.figure(figsize=(8,5))

plt.plot(train_losses)

plt.title("Training Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.grid(True)

plt.savefig("saved_models/loss_curve.png")

plt.show()
