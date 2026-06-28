import cv2
import numpy as np
import os

def cartoonize_image(img_path, output_path=None, show_steps=False):
    # Load image
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Image not found at: {img_path}")

    img = cv2.resize(img, (800, 800))  # Resize for consistency

    # Step 1: Convert to grayscale & detect edges
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.medianBlur(gray, 7)
    edges = cv2.adaptiveThreshold(
        gray_blur, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        blockSize=9,
        C=2
    )

    # Step 2: Color quantization using k-means clustering
    def color_quantization(image, k=9):
        data = np.float32(image).reshape((-1, 3))
        _, labels, centers = cv2.kmeans(
            data, k, None,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2),
            10, cv2.KMEANS_RANDOM_CENTERS
        )
        centers = np.uint8(centers)
        result = centers[labels.flatten()]
        return result.reshape(image.shape)

    quantized = color_quantization(img, k=9)

    # Step 3: Smooth the image using bilateral filter
    blurred = cv2.bilateralFilter(quantized, d=9, sigmaColor=300, sigmaSpace=300)

    # Step 4: Combine edges with the smoothed image
    cartoon = cv2.bitwise_and(blurred, blurred, mask=edges)

    # Show images if requested
    if show_steps:
        cv2.imshow("Original", img)
        cv2.imshow("Edges", edges)
        cv2.imshow("Smoothed", blurred)
        cv2.imshow("Cartoon", cartoon)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # Save if output path is given
    if output_path:
        cv2.imwrite(output_path, cartoon)
        print(f"\nCartoon image saved to: {output_path}")

    return cartoon

# 🧑 User interaction
def main():
    print(" Cartoon Image Generator using OpenCV\n")
    
    # Input image path
    img_path = input("Enter the path to the input image: ").strip()
    if not os.path.isfile(img_path):
        print(" File does not exist.")
        return

    # Show processing steps?
    show_steps_input = input("Do you want to see each processing step? (y/n): ").strip().lower()
    show_steps = show_steps_input == 'y'

    # Save output?
    save_output_input = input("Do you want to save the cartoon image? (y/n): ").strip().lower()
    output_path = None
    if save_output_input == 'y':
        filename = input("Enter the output filename (e.g., cartoon.jpg): ").strip()
        output_path = os.path.join(os.path.dirname(img_path), filename)

    try:
        cartoonize_image(img_path, output_path=output_path, show_steps=show_steps)
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()

