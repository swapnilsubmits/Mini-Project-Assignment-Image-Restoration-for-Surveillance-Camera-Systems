"""
Name: YOUR NAME
Roll No: YOUR ROLL NO
Course: Image Processing & Computer Vision
Unit: 1
Assignment Title: Noise Modeling and Image Restoration using Python
Date:
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

print("=== Image Restoration for Surveillance Systems ===")

# Create output folder
if not os.path.exists("outputs"):
    os.makedirs("outputs")

# -------------------------------
# Task 1: Load Image
# -------------------------------
image_path = "image.jpg"   # change this
img = cv2.imread(image_path)

if img is None:
    print("Error: Image not found!")
    exit()

img = cv2.resize(img, (512, 512))
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

cv2.imwrite("outputs/original.jpg", gray)

# -------------------------------
# Task 2: Noise Modeling
# -------------------------------

# Gaussian Noise
gaussian = gray + np.random.normal(0, 25, gray.shape)
gaussian = np.clip(gaussian, 0, 255).astype(np.uint8)

# Salt & Pepper Noise
sp = gray.copy()
prob = 0.02
rnd = np.random.rand(*gray.shape)
sp[rnd < prob] = 0
sp[rnd > 1 - prob] = 255

cv2.imwrite("outputs/gaussian_noise.jpg", gaussian)
cv2.imwrite("outputs/sp_noise.jpg", sp)

# -------------------------------
# Task 3: Restoration
# -------------------------------

def apply_filters(image):
    mean = cv2.blur(image, (5,5))
    median = cv2.medianBlur(image, 5)
    gaussian_f = cv2.GaussianBlur(image, (5,5), 0)
    return mean, median, gaussian_f

g_mean, g_median, g_gauss = apply_filters(gaussian)
sp_mean, sp_median, sp_gauss = apply_filters(sp)

cv2.imwrite("outputs/g_mean.jpg", g_mean)
cv2.imwrite("outputs/g_median.jpg", g_median)
cv2.imwrite("outputs/g_gauss.jpg", g_gauss)

cv2.imwrite("outputs/sp_mean.jpg", sp_mean)
cv2.imwrite("outputs/sp_median.jpg", sp_median)
cv2.imwrite("outputs/sp_gauss.jpg", sp_gauss)

# -------------------------------
# Task 4: Metrics
# -------------------------------

def mse(original, restored):
    return np.mean((original - restored) ** 2)

def psnr(original, restored):
    m = mse(original, restored)
    if m == 0:
        return 100
    return 20 * np.log10(255.0 / np.sqrt(m))

print("\n=== Performance (Gaussian Noise) ===")
print("Mean Filter  -> MSE:", mse(gray, g_mean), " PSNR:", psnr(gray, g_mean))
print("Median Filter-> MSE:", mse(gray, g_median), " PSNR:", psnr(gray, g_median))
print("Gaussian Filter-> MSE:", mse(gray, g_gauss), " PSNR:", psnr(gray, g_gauss))

print("\n=== Performance (Salt & Pepper Noise) ===")
print("Mean Filter  -> MSE:", mse(gray, sp_mean), " PSNR:", psnr(gray, sp_mean))
print("Median Filter-> MSE:", mse(gray, sp_median), " PSNR:", psnr(gray, sp_median))
print("Gaussian Filter-> MSE:", mse(gray, sp_gauss), " PSNR:", psnr(gray, sp_gauss))

# -------------------------------
# Task 5: Display
# -------------------------------

titles = [
    "Original", "Gaussian Noise", "SP Noise",
    "G-Mean", "G-Median", "G-Gaussian",
    "SP-Mean", "SP-Median", "SP-Gaussian"
]

images = [
    gray, gaussian, sp,
    g_mean, g_median, g_gauss,
    sp_mean, sp_median, sp_gauss
]

plt.figure(figsize=(12,8))

for i in range(len(images)):
    plt.subplot(3,3,i+1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')

plt.tight_layout()
plt.savefig("outputs/comparison.png")
plt.show()

# -------------------------------
# Analysis
# -------------------------------

print("\n=== Analysis ===")
print("Gaussian Noise: Gaussian filter performs best.")
print("Salt & Pepper Noise: Median filter performs best.")
print("Mean filter blurs image and loses details.")