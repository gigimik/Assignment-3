Overview

This assignment implements a neural network model to predict network activity type (Label2) using the Darknet traffic dataset. The task is a multi-class classification problem where different activity categories (such as browsing, chat, email, streaming, etc.) are inferred from network flow features.

Objective

Predict Label2 (activity type) from network traffic data

Apply correct preprocessing and feature engineering

Train a multi-class neural network classifier

Evaluate performance using accuracy and classification metrics

Dataset

Source file: Darknet.csv

Target label: Label2

Features: Network traffic and flow-level attributes

Preprocessing

The preprocessing pipeline includes:

Removal of non-informative identifier columns (e.g., Flow ID, Timestamp)

Conversion of IP addresses to numeric values

Encoding of Label2 into integer class labels

Conversion of all features to numeric format

Replacement of infinite values with NaN

Median-based imputation of missing values

Feature standardization using StandardScaler

Files

data_processor_label2.py
Preprocesses the original dataset and generates processed_label2.csv

ml_model_label2.py
Trains and evaluates the neural network for Label2 prediction

processed_label2.csv
Cleaned dataset used for training and testing

label2_mapping.csv
Mapping between original activity names and encoded class labels

Model Description

Fully connected (dense) neural network

ReLU activation functions in hidden layers

Softmax activation in output layer

Loss function: sparse_categorical_crossentropy

Optimizer: Adam

Evaluation metrics: accuracy, confusion matrix, classification report

How to Run
Step 1 – Preprocess the data
python data_processor_label2.py

Step 2 – Train and evaluate the model
python ml_model_label2.py

Output

Test accuracy

Confusion matrix

Classification report (precision, recall, F1-score)