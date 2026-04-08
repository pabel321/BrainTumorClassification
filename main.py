import os
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

# dataset paths
base_path = "."
train_path = os.path.join(base_path, "Training")
test_path = os.path.join(base_path, "Testing")

# class names and labels
classes = ["glioma", "meningioma", "notumor", "pituitary"]
label_map = {
    "glioma": 0,
    "meningioma": 1,
    "notumor": 2,
    "pituitary": 3
}

# image size (reduce if slow)
img_size = (128, 128)

# empty lists
X_train = []
y_train = []
X_test = []
y_test = []

# -------- load training images --------
for class_name in classes:
    folder = os.path.join(train_path, class_name)
    label = label_map[class_name]

    for image_name in os.listdir(folder):
        image_path = os.path.join(folder, image_name)

        try:
            img = Image.open(image_path).convert("RGB")
            img = img.resize(img_size)
            img_array = np.array(img)

            X_train.append(img_array)
            y_train.append(label)

        except:
            print("Error reading training image:", image_path)

# -------- load testing images --------
for class_name in classes:
    folder = os.path.join(test_path, class_name)
    label = label_map[class_name]

    for image_name in os.listdir(folder):
        image_path = os.path.join(folder, image_name)

        try:
            img = Image.open(image_path).convert("RGB")
            img = img.resize(img_size)
            img_array = np.array(img)

            X_test.append(img_array)
            y_test.append(label)

        except:
            print("Error reading testing image:", image_path)

# convert to numpy arrays
X_train = np.array(X_train)
y_train = np.array(y_train)
X_test = np.array(X_test)
y_test = np.array(y_test)

print("Before flatten:")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

# flatten images
X_train = X_train.reshape(X_train.shape[0], -1)
X_test = X_test.reshape(X_test.shape[0], -1)

print("\nAfter flatten:")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

# train model
model = LogisticRegression(max_iter=1000)

print("\nTraining model...")
model.fit(X_train, y_train)

# prediction
y_pred = model.predict(X_test)

# accuracy
acc = accuracy_score(y_test, y_pred)
print("\nAccuracy:", acc)
print("Accuracy percentage:", acc * 100)

# -------- CONFUSION MATRIX --------
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# plot confusion matrix
plt.imshow(cm, cmap='Blues')
plt.title("Confusion Matrix")
plt.colorbar()

plt.xlabel("Predicted")
plt.ylabel("Actual")

# add class labels
plt.xticks(range(len(classes)), classes, rotation=45)
plt.yticks(range(len(classes)), classes)

plt.show()