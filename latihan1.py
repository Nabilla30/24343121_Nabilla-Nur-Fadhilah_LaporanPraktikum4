# ============================================
# LATIHAN 1: MANUAL HISTOGRAM EQUALIZATION
# ============================================

import cv2
import numpy as np
import matplotlib.pyplot as plt

print("=== MANUAL HISTOGRAM EQUALIZATION ===")

# -------------------------------------------------
# 1. Load atau buat gambar grayscale
# -------------------------------------------------


image = np.random.normal(120, 20, (256, 256))
image = np.clip(image, 0, 255).astype(np.uint8)


# -------------------------------------------------
# 2. Fungsi Manual Histogram Equalization
# -------------------------------------------------

def manual_histogram_equalization(image):
    """
    Manual implementation of histogram equalization
    
    Parameters:
    image: Input grayscale image (0-255)
    
    Returns:
    equalized_image: Image after histogram equalization
    transformation: Mapping function (0-255 → 0-255)
    """

    # 1️⃣ Hitung histogram
    hist = np.zeros(256)
    for pixel in image.flatten():
        hist[pixel] += 1

    # 2️⃣ Hitung CDF (Cumulative Distribution Function)
    cdf = np.cumsum(hist)

    # Normalisasi CDF
    cdf_normalized = cdf / cdf[-1]

    # 3️⃣ Hitung transformation function
    transformation = np.floor(255 * cdf_normalized).astype(np.uint8)

    # 4️⃣ Apply transformation ke semua pixel
    equalized_image = transformation[image]

    return equalized_image, transformation


# -------------------------------------------------
# 3. Jalankan Manual Equalization
# -------------------------------------------------

equalized_image, transform_function = manual_histogram_equalization(image)


# -------------------------------------------------
# 4. Tampilkan Hasil
# -------------------------------------------------

plt.figure(figsize=(12, 8))

# Original Image
plt.subplot(2,2,1)
plt.imshow(image, cmap='gray')
plt.title("Original Image")
plt.axis('off')

# Histogram Original
plt.subplot(2,2,2)
plt.hist(image.ravel(), 256, [0,256], color='gray')
plt.title("Original Histogram")

# Equalized Image
plt.subplot(2,2,3)
plt.imshow(equalized_image, cmap='gray')
plt.title("Manual Equalized Image")
plt.axis('off')

# Histogram Equalized
plt.subplot(2,2,4)
plt.hist(equalized_image.ravel(), 256, [0,256], color='blue')
plt.title("Equalized Histogram")

plt.tight_layout()
plt.show()


# -------------------------------------------------
# 5. Plot Fungsi Transformasi
# -------------------------------------------------

plt.figure(figsize=(6,4))
plt.plot(transform_function)
plt.title("Transformation Function")
plt.xlabel("Input Intensity")
plt.ylabel("Output Intensity")
plt.grid(True)
plt.show()

print("\n=== SELESAI ===")