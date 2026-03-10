# ============================================
# LATIHAN 2: ADAPTIVE MEDICAL IMAGE ENHANCEMENT
# ============================================

import cv2
import numpy as np
from scipy import stats

def calculate_metrics(original, enhanced):
    """Calculate enhancement metrics"""
    
    metrics = {}
    
    # Contrast (std deviation)
    metrics['contrast_original'] = np.std(original)
    metrics['contrast_enhanced'] = np.std(enhanced)
    
    # Entropy
    hist_orig, _ = np.histogram(original.flatten(),256,[0,256])
    hist_enh, _ = np.histogram(enhanced.flatten(),256,[0,256])
    
    metrics['entropy_original'] = stats.entropy(hist_orig + 1e-10)
    metrics['entropy_enhanced'] = stats.entropy(hist_enh + 1e-10)
    
    # MSE
    mse = np.mean((original.astype(float) - enhanced.astype(float))**2)
    metrics['MSE'] = mse
    
    return metrics


def medical_image_enhancement(medical_image, modality='X-ray'):
    """
    Adaptive enhancement for medical images
    
    Parameters:
    medical_image: Input medical image
    modality: Image modality ('X-ray', 'MRI', 'CT', 'Ultrasound')
    
    Returns:
    enhanced_image, report
    """
    
    # Convert to grayscale if needed
    if len(medical_image.shape) == 3:
        medical_image = cv2.cvtColor(medical_image, cv2.COLOR_BGR2GRAY)
    
    # ------------------------------------
    # Enhancement pipeline per modality
    # ------------------------------------
    
    if modality == 'X-ray':
        # Increase bone contrast
        gamma = 0.7
        gamma_corrected = np.power(medical_image/255.0, gamma) * 255
        gamma_corrected = gamma_corrected.astype(np.uint8)
        
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gamma_corrected)
    
    elif modality == 'MRI':
        # Improve soft tissue contrast
        blurred = cv2.GaussianBlur(medical_image,(5,5),0)
        enhanced = cv2.equalizeHist(blurred)
    
    elif modality == 'CT':
        # Contrast stretching
        min_val = np.min(medical_image)
        max_val = np.max(medical_image)
        
        enhanced = ((medical_image - min_val) /
                    (max_val - min_val) * 255).astype(np.uint8)
    
    elif modality == 'Ultrasound':
        # Noise reduction + CLAHE
        denoised = cv2.medianBlur(medical_image,5)
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(denoised)
    
    else:
        enhanced = medical_image.copy()
    
    # ------------------------------------
    # Calculate metrics
    # ------------------------------------
    
    metrics = calculate_metrics(medical_image, enhanced)
    
    report = {
        "modality": modality,
        "contrast_before": metrics['contrast_original'],
        "contrast_after": metrics['contrast_enhanced'],
        "entropy_before": metrics['entropy_original'],
        "entropy_after": metrics['entropy_enhanced'],
        "MSE": metrics['MSE']
    }
    
    return enhanced, report
# Load image
image = cv2.imread("Jantung.jpg",0)

enhanced_image, report = medical_image_enhancement(image, modality='X-ray')

print("Enhancement Report:")
for k,v in report.items():
    print(k,":",v)

import matplotlib.pyplot as plt

plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.imshow(image,cmap='gray')
plt.title("Original")

plt.subplot(1,2,2)
plt.imshow(enhanced_image,cmap='gray')
plt.title("Enhanced")

plt.show()