import numpy as np
import cv2 # OpenCV biblioteka
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import sys
import os

matplotlib.rcParams['figure.figsize'] = 16,12

# ----------------------------------------------------

''' Helper funckije '''

def read_image(filename):
    return cv2.imread(filename)

def convert_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_HSV2RGB)

def convert_to_hsv(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

def crop_center(img, size=200):
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    half = size // 2
    return img[cy-half:cy+half, cx-half:cx+half]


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

def play_with_hsv_picker(img_bgr):
    img_hsv = convert_to_hsv(img_bgr)
    cv2.namedWindow("HSV Picker")
    cv2.setMouseCallback("HSV Picker", show_hsv_and_draw, (img_hsv, img_bgr))
    cv2.imshow("HSV Picker", img_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ----------------------------------------------------

''' Konture - parametri rucno podesavani (plotovano nakon svake izmjene) '''

def find_circle_contours(mask):
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    result = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)


        #if h < min_h or h > max_h:
           # continue
        #if w < min_w or w > max_w:
            #continue

        # https://stackoverflow.com/questions/42203898/python-opencv-blob-detection-or-circle-detection
        area = cv2.contourArea(contour)
        if area < 50 or area > 300:
            continue
        contour_length = cv2.arcLength(contour, True)
        if contour_length < 100:
            continue
        roundness = 4 * np.pi * area / (contour_length * contour_length)
        if 0.6 < roundness < 1.2:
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

def apply_dilation(mask):
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=2)
    return mask

def get_gold_circle_mask(img):
    h, s, v = cv2.split(img)

    h_min, h_max = 23, 35
    s_min, s_max = 100, 150
    v_min, v_max = 50, 150

    gold_mask_bool = (
        (h >= h_min) & (h <= h_max) &
        (s >= s_min) & (s <= s_max) &
        (v >= v_min) & (v <= v_max)
    )
    gold_mask = gold_mask_bool.astype('uint8') * 255

    gold_mask = apply_morphology(gold_mask)
    return gold_mask

# ----------------------------------------------------

''' Rad na videu '''

def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video: {video_path}")
        return 0

    bone_count = 0
    cooldown_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Skip logic: 0.2s is roughly 6 frames at 30fps.
        # Using 10 frames to be safe (avoid double counting the same expanding ring).
        if cooldown_frames > 0:
            cooldown_frames -= 1
            continue

        # 1. ROI (Lab v3): Crop Center (Ring is always around the character)
        roi = crop_center(frame, 200)

        # 2. Preprocessing: Blur & HSV
        roi = cv2.GaussianBlur(roi, (5, 5), 0)
        hsv_roi = convert_to_hsv(roi)

        # 3. Segmentation: Mask Gold Color
        mask = get_gold_circle_mask(hsv_roi)

        # 4. Identification: Check for Circular Shape
        if find_circle_contours(mask):
            bone_count += 1
            cooldown_frames = 15  # Trigger cooldown

    cap.release()
    return bone_count

# ----------------------------------------------------

''' Main '''

def tune_parameters(video_path):
    # Extracts a frame from video to use with the picker
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()

    if ret:
        roi = crop_center(frame, 200)
        print("Click on the Gold Ring to see HSV values. Press ESC to exit.")
        play_with_hsv_picker(roi)

    cap.release()


def print_result(data_folder):
    csv_path = os.path.join(data_folder, "count.csv")
    df = pd.read_csv(csv_path)

    actual = []
    calculated = []

    for index, row in df.iterrows():
        video_name = row['name']
        count = row['count']

        video_path = os.path.join(data_folder, video_name)

        predicted = process_video(video_path)

        actual.append(count)
        calculated.append(predicted)
        print(f"Video: {video_name} | Actual count: {count} | Predicted: {predicted}")

    actual_values = np.array(actual)
    calculated_values = np.array(calculated)
    mae = np.mean(np.abs(actual_values - calculated_values))
    print(f"MAE: {mae}")


if __name__ == "__main__":
    arg = "data/"
    if len(sys.argv) > 1:
        arg = sys.argv[1]

    #tune_parameters(os.path.join(arg, "video1.mp4"))

    print_result(arg)






