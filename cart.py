import cv2
import numpy as np
from tkinter import filedialog, Tk, simpledialog


# -------------------- Cartoon Filters --------------------

def classic_cartoon(img):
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

    color = cv2.bilateralFilter(img, 9, 300, 300)
    cartoon = cv2.bitwise_and(color, color, mask=edges)

    return cartoon


def sketch_cartoon(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    inv = 255 - gray
    blur = cv2.GaussianBlur(inv, (21, 21), 0)
    sketch = cv2.divide(gray, 255 - blur, scale=256)

    return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)


def oil_painting_cartoon(img):
    try:
        return cv2.xphoto.oilPainting(img, 7, 1)
    except AttributeError:
        print("⚠️ Oil Painting effect requires opencv-contrib-python.")
        return img


def stylized_cartoon(img):
    return cv2.stylization(img, sigma_s=150, sigma_r=0.25)


def pencil_edge_color(img):
    gray, color = cv2.pencilSketch(
        img,
        sigma_s=60,
        sigma_r=0.07,
        shade_factor=0.05
    )
    return color


def detail_enhance_cartoon(img):
    img_color = cv2.detailEnhance(
        img,
        sigma_s=10,
        sigma_r=0.15
    )

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    edges = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        9,
        2
    )

    return cv2.bitwise_and(img_color, img_color, mask=edges)


# -------------------- GUI App --------------------

def cartoonize():
    root = Tk()
    root.withdraw()

    path = filedialog.askopenfilename(title="Select an Image")

    if not path:
        print("No file selected.")
        return

    img = cv2.imread(path)
    img = cv2.resize(img, (600, 600))

    # Style Selection
    style_number = simpledialog.askinteger(
        "Style",
        "Choose Cartoon Style:\n"
        "1 - Classic\n"
        "2 - Sketch\n"
        "3 - Oil Painting\n"
        "4 - Stylized\n"
        "5 - Pencil Edge Color\n"
        "6 - Detail Enhance Cartoon"
    )

    if style_number == 1:
        cartoon = classic_cartoon(img)

    elif style_number == 2:
        cartoon = sketch_cartoon(img)

    elif style_number == 3:
        cartoon = oil_painting_cartoon(img)

    elif style_number == 4:
        cartoon = stylized_cartoon(img)

    elif style_number == 5:
        cartoon = pencil_edge_color(img)

    elif style_number == 6:
        cartoon = detail_enhance_cartoon(img)

    else:
        print("Invalid style selection.")
        return

    cv2.imshow("Cartoon Image", cartoon)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    save = simpledialog.askstring(
        "Save",
        "Do you want to save the image? (y/n):"
    )

    if save and save.lower() == 'y':
        filename = simpledialog.askstring(
            "Filename",
            "Enter output filename (e.g., cartoon.jpg):"
        )

        if filename:
            cv2.imwrite(filename, cartoon)
            print(f"✅ Cartoon saved at: {filename}")


# -------------------- Main --------------------

if __name__ == "__main__":
    cartoonize()