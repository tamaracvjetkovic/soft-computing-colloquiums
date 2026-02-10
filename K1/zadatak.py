import numpy as np
import cv2 # OpenCV biblioteka
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import sys

matplotlib.rcParams['figure.figsize'] = 16,12

# ----------------------------------------------------

''' Helper funckije '''

def read_image(filename):
    return cv2.imread(filename)

def convert_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_HSV2RGB)

def convert_to_hsv(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# ----------------------------------------------------

''' Helper funckija za plot '''

def plot_image(img):
    plt.imshow(img); plt.show()

''' Helper funckija za plotovanje HSV detalja '''

def plot_image_with_title(img, title, pos):
    plt.subplot(3, 2, pos)
    plt.title(title); plt.axis("off")
    plt.imshow(img)

def plot_hsv_details(img):
    h, s, v = cv2.split(img)
    plt.figure(figsize=(16, 12))

    plot_image_with_title(convert_to_rgb(img), "RGB", 1)
    plot_image_with_title(img, "HSV", 2)
    plot_image_with_title(h, "Hue", 3)
    plot_image_with_title(s, "Saturation", 4)
    plot_image_with_title(v, "Value", 5)

    plt.tight_layout(); plt.show()

# ----------------------------------------------------

''' Color picker (GPT generisao) - prikaze text: (H=.. S=.. V=..) na mjesto gdje kliknes na slici '''

def show_hsv_and_draw(event, x, y, flags, param):
    img_hsv, img_bgr = param
    if event == cv2.EVENT_LBUTTONDOWN:
        h, s, v = img_hsv[y, x]
        img_copy = img_bgr.copy()
        text = f"H:{h} S:{s} V:{v}"
        cv2.circle(img_copy, (x, y), 8, (0, 0, 255), -1)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.2
        thickness = 3
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        img_h, img_w = img_bgr.shape[:2]
        offset = 15
        box_x = x + offset
        box_y = y - offset
        if box_x + tw + 15 > img_w:
            box_x = x - tw - 20
        if box_y - th - 10 < 0:
            box_y = y + th + 20
        x1 = box_x
        y1 = box_y - th - 10
        x2 = box_x + tw + 10
        y2 = box_y + baseline + 5
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 0, 0), -1)
        cv2.putText(img_copy, text, (box_x + 5, box_y), font, font_scale, (0, 255, 255), thickness, cv2.LINE_AA)
        cv2.imshow("HSV Picker", img_copy)

def play_with_hsv_picker(filepath):
    img_bgr = read_image(filepath)
    img_hsv = convert_to_hsv(img_bgr)
    cv2.namedWindow("HSV Picker")
    cv2.setMouseCallback("HSV Picker", show_hsv_and_draw, (img_hsv, img_bgr))
    cv2.imshow("HSV Picker", img_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ----------------------------------------------------

''' Konture - parametri rucno podesavani (plotovano nakon svake izmjene) '''

def find_coin_contours(mask, min_area, max_area, min_h, max_h, min_w, max_w, min_roundness=0.4):
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    result = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        if h < min_h or h > max_h:
            continue
        if w < min_w or w > max_w:
            continue

        # https://stackoverflow.com/questions/42203898/python-opencv-blob-detection-or-circle-detection
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue
        contour_length = cv2.arcLength(contour, True)
        if contour_length < 100:
            continue
        roundness = 4 * np.pi * area / (contour_length * contour_length)
        if roundness < min_roundness:
            continue

        result.append(contour)

    return result

# ----------------------------------------------------

''' Maske - rucno podesavano pomocu play_with_hsv_picker() funkcije '''

def apply_morphology(mask):
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    #mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)  # daje gori rezultat
    return mask

def get_gold_coin_mask(img):
    h, s, v = cv2.split(img)
    h_min_gold = 20
    h_max_gold = 33
    s_min = 150  # sto vise zbog svjetlosti
    v_min = 50  # sto manje zbog sjenke (slika 9)
    gold_mask_bool = (
        (h >= h_min_gold) & (h <= h_max_gold) &
        (s >= s_min) &
        (v >= v_min)
    )
    gold_mask = gold_mask_bool.astype('uint8') * 255
    gold_mask = apply_morphology(gold_mask)
    return gold_mask

def get_red_coin_mask(img):
    h, s, v = cv2.split(img)
    h_min_red = 5  # min=5 zbog crvene gljivice
    h_max_red = 10
    s_min_red = 160
    v_min_red = 140
    red_mask_bool = (
        (h >= h_min_red) & (h <= h_max_red) &
        (s >= s_min_red) &
        (v >= v_min_red)
    )
    red_mask_bool = red_mask_bool
    red_mask = red_mask_bool.astype('uint8') * 255
    red_mask = apply_morphology(red_mask)
    return red_mask

# ----------------------------------------------------

''' Rad na jednoj HSV slici '''

def process_image(img):
    #plot_hsv_details(img)
    gold_mask = get_gold_coin_mask(img)
    red_mask = get_red_coin_mask(img)

    #plot_image(gold_mask)
    #plot_image(img)
    #plot_image(red_mask)

    gold_small_contours = find_coin_contours(gold_mask, 1000, 5000, 40, 80, 30, 110)
    gold_big_contours = find_coin_contours(gold_mask, 9000, 12000, 115, 160, 110, 150, min_roundness=0.3)
    red_contours = find_coin_contours(red_mask, 550, 5000, 36, 80, 23, 110)

    #print(f"Broj malih zlatnih novcica: {len(gold_small_contours)}")
    #print(f"Broj velikih zlatnih novcica: {len(gold_big_contours)}")
    #print(f"Broj crvenih novcica: {len(red_contours)}")

    img_with_contours = convert_to_rgb(img)
    cv2.drawContours(img_with_contours, gold_small_contours, -1, (0, 255, 241), 4)
    cv2.drawContours(img_with_contours, gold_big_contours, -1, (220, 50, 170), 4)
    cv2.drawContours(img_with_contours, red_contours, -1, (0, 0, 255), 4)
    #plot_image(img_with_contours)

    return len(gold_small_contours) + len(gold_big_contours) * 5 + len(red_contours) * 2

# ----------------------------------------------------

''' Main '''

def print_result_test():
    count = 0
    for i in range(10):
        filepath = f"data/image_{i + 1}.jpg"
        # filepath= f"data/image_{i+5}.jpg"  # sa svjetlom
        # filepath= f"data/image_{i+9}.jpg"  # tri novcica zatamjena

        # play_with_hsv_picker(filepath)
        count += process_image(convert_to_hsv(read_image(filepath)))
    print(count)


def print_result(arg):
    df = pd.read_csv(f"{arg}coin_value_count.csv")

    actual = []
    calculated = []

    for _, row in df.iterrows():
        image_name = row["image_name"]
        actual_value = row["coins_value"]

        filepath = f"{arg}{image_name}"
        calculated_value = process_image(convert_to_hsv(read_image(filepath)))

        actual.append(actual_value)
        calculated.append(calculated_value)

    actual = np.array(actual, dtype=np.float32)
    calculated = np.array(calculated, dtype=np.float32)
    mae = np.mean(np.abs(actual - calculated))
    print(mae)


if __name__ == "__main__":
    arg = "data/"
    if len(sys.argv) > 1:
        arg = sys.argv[1]

    #print_result_test()
    print_result(arg)






