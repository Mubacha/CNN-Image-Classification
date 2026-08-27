# CNN Image Classification with Keras

## Overview

This project introduces Convolutional Neural Networks (CNNs) for computer vision using TensorFlow/Keras. The model uses the CIFAR-10 dataset to classify 32×32 RGB images into 10 classes.

## Learning objectives

- Understand how an image is represented numerically.
- Understand image dimensions and RGB channels.
- Learn convolution and feature maps.
- Understand ReLU and pooling.
- Build a CNN with Keras.
- Train and evaluate an image-classification model.
- Interpret accuracy, loss, confusion matrices, and classification reports.
- Connect CNN feature learning to later computer-vision work such as object detection.

## Dataset

CIFAR-10 contains 60,000 colour images in 10 classes:

- airplane
- automobile
- bird
- cat
- deer
- dog
- frog
- horse
- ship
- truck

The dataset contains 50,000 training images and 10,000 test images. Each image has shape `(32, 32, 3)`, where 32×32 are the spatial dimensions and 3 represents the RGB colour channels.

## Model architecture

```text
Input image (32×32×3)
        ↓
Conv2D (32 filters)
        ↓
MaxPooling2D
        ↓
Conv2D (64 filters)
        ↓
MaxPooling2D
        ↓
Flatten
        ↓
Dense (64 neurons)
        ↓
Dense (10 neurons, softmax)
        ↓
Class prediction
```

## Main technologies

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- scikit-learn

## How to run

The project is designed to run in Google Colab or another Python environment with the required packages installed.

```bash
python cnn_image_classification.py
```

The CIFAR-10 dataset will be downloaded automatically by Keras the first time it is loaded.

## Learning note

This project is intentionally structured as a learning project. The emphasis is not only on achieving high accuracy, but on understanding what each part of the CNN does and why it is used.
