import cv2
import numpy as np
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from skimage.feature import greycomatrix, greycoprops

# -----------------------------
# FEATURE EXTRACTION FUNCTIONS
# -----------------------------

def extract_color_features(image):
    """Extract mean and std of HSV channels"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h_mean, s_mean, v_mean = np.mean(hsv[:,:,0]), np.mean(hsv[:,:,1]), np.mean(hsv[:,:,2])
    h_std, s_std, v_std = np.std(hsv[:,:,0]), np.std(hsv[:,:,1]), np.std(hsv[:,:,2])
    return [h_mean, s_mean, v_mean, h_std, s_std, v_std]

def extract_texture_features(image):
    """Extract texture features using GLCM (Gray Level Co-occurrence Matrix)"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    glcm = greycomatrix(gray, [1], [0], symmetric=True, normed=True)
    contrast = greycoprops(glcm, 'contrast')[0, 0]
    homogeneity = greycoprops(glcm, 'homogeneity')[0, 0]
    energy = greycoprops(glcm, 'energy')[0, 0]
    correlation = greycoprops(glcm, 'correlation')[0, 0]
    return [contrast, homogeneity, energy, correlation]

def extract_features(image_path):
    image = cv2.imread(image_path)
    image = cv2.resize(image, (128, 128))
    color_features = extract_color_features(image)
    texture_features = extract_texture_features(image)
    return color_features + texture_features

# -----------------------------
# LOAD DATASET
# -----------------------------

dataset_dir = "dataset/"  # Folder with subfolders: healthy/, blight/, rust/

data = []
labels = []

for label in os.listdir(dataset_dir):
    class_dir = os.path.join(dataset_dir, label)
    if not os.path.isdir(class_dir):
        continue
    for file in os.listdir(class_dir):
        file_path = os.path.join(class_dir, file)
        try:
            features = extract_features(file_path)
            data.append(features)
            labels.append(label)
        except:
            continue

# Convert to DataFrame
df = pd.DataFrame(data)
df['label'] = labels

print("Dataset shape:", df.shape)

# -----------------------------
# TRAIN ML MODEL
# -----------------------------

X = df.drop("label", axis=1)
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
