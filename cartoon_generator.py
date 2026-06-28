import cv2
import numpy as np

def color_quantization(img, k=9):
    data = np.float32(img).reshape((-1, 3))

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        0.2
    )

    _, labels, centers = cv2.kmeans(
        data,
        k,
        None,
        criteria,
        10,
        cv2.KMEANS_RANDOM_CENTERS
    )

    centers = np.uint8(centers)
    result = centers[labels.flatten()]
    return result.reshape(img.shape)


def cartoonize(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 7)

    edges = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        9,
        2
    )

    color = color_quantization(img)

    blurred = cv2.bilateralFilter(
        color,
        d=9,
        sigmaColor=300,
        sigmaSpace=300
    )

    cartoon = cv2.bitwise_and(
        blurred,
        blurred,
        mask=edges
    )

    return cartoon