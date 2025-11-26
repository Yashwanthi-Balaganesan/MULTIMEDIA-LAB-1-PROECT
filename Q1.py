from PIL import Image
import numpy as np
import cv2

# ---------------------------
# 1️⃣  Greyscale via Desaturation
# ---------------------------
def to_greyscale(image_path):
    img = Image.open(image_path).convert("RGB")
    np_img = np.array(img)
    
    # Desaturation: max(R,G,B)+min(R,G,B) / 2
    max_val = np.max(np_img, axis=2)
    min_val = np.min(np_img, axis=2)
    grey = ((max_val + min_val) / 2).astype(np.uint8)
    
    grey_img = Image.fromarray(grey)
    return grey_img

# ---------------------------
# 2️⃣  Median Cut Quantization (using Pillow built-in quantize)
# ---------------------------
def median_cut_quantize(img, colors=16):
    return img.convert("RGB").quantize(colors=colors, method=Image.MEDIANCUT)

# ---------------------------
# 3️⃣  Octree Quantization (OpenCV K-means based)
# ---------------------------
def octree_kmeans_quantize(img, k=16):
    img = np.array(img)
    Z = img.reshape((-1, 1)).astype(np.float32)  # Greyscale so 1-channel

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    ret, label, center = cv2.kmeans(Z, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS)

    center = np.uint8(center)
    quantized = center[label.flatten()]
    quantized = quantized.reshape(img.shape)

    return Image.fromarray(quantized)

# ---------------------------
# RUN ALL
# ---------------------------
def main():
    input_img = "example.jpg"  # change path before running
    
    grey = to_greyscale(input_img)
    grey.save("output_greyscale.png")

    median_cut = median_cut_quantize(grey, colors=16)
    median_cut.save("output_median_cut.png")

    octree = octree_kmeans_quantize(grey, k=16)
    octree.save("output_octree.png")

    print("Quantization Done! Saved Images: greyscale, median_cut, octree")

main()
