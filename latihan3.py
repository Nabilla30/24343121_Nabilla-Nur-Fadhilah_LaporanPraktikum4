# ============================================
# LATIHAN 3: REAL-TIME VIDEO ENHANCEMENT
# ============================================

import cv2
import numpy as np
import time


class RealTimeEnhancement:
    
    def __init__(self, target_fps=30):
        self.target_fps = target_fps
        self.history_buffer = []
        

    def enhance_frame(self, frame, enhancement_type='adaptive'):
        """
        Enhance single frame with real-time constraints
        """

        # Convert ke grayscale untuk proses cepat
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if enhancement_type == 'adaptive':
            
            # CLAHE untuk kontras lokal
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            enhanced = clahe.apply(gray)

        elif enhancement_type == 'gamma':
            
            gamma = 0.8
            invGamma = 1.0 / gamma
            table = np.array([(i / 255.0) ** invGamma * 255
                              for i in np.arange(256)]).astype("uint8")
            enhanced = cv2.LUT(gray, table)

        elif enhancement_type == 'denoise':
            
            enhanced = cv2.GaussianBlur(gray, (5,5), 0)

        else:
            enhanced = gray

        # Simpan beberapa frame untuk temporal consistency
        self.history_buffer.append(enhanced)

        if len(self.history_buffer) > 5:
            self.history_buffer.pop(0)

        # Average dengan history frame
        avg_frame = np.mean(self.history_buffer, axis=0).astype(np.uint8)

        return avg_frame


# ============================================
# REAL-TIME VIDEO STREAM
# ============================================

cap = cv2.VideoCapture(0)  # 0 = webcam

enhancer = RealTimeEnhancement(target_fps=30)

while True:

    ret, frame = cap.read()
    if not ret:
        break

    enhanced_frame = enhancer.enhance_frame(frame, 'adaptive')

    cv2.imshow("Original Video", frame)
    cv2.imshow("Enhanced Video", enhanced_frame)

    # tekan q untuk keluar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()