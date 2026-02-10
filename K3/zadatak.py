import math
import os
import random
import sys
import time

import cv2  # OpenCV biblioteka
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

np.random.seed(0)
random.seed(0)
tf.random.set_seed(0)

from scipy import ndimage

# keras
from keras.models import Sequential
from keras.layers import Dense, Input

from tensorflow.keras.optimizers import SGD

# ----------------------------------------------------

matplotlib.rcParams['figure.figsize'] = 16,12

SPACING_THRESHOLD_PX = 9.81  # :))

# ----------------------------------------------------

''' Helper metode - preuzeto sa V5 '''

def load_image(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)

def rgb_to_gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

def gray_to_binary(image_gs):
    _, image_binary = cv2.threshold(image_gs, 127, 255, cv2.THRESH_BINARY)
    return image_binary

# ----------------------------------------------------

''' Rotacija slike - preuzeto sa V5 '''

def rotate_back_image(image):
    # 1. Canny - detect edges
    img_gray = rgb_to_gray(image)
    img_edges = cv2.Canny(img_gray, 50, 150, apertureSize=3)

    # 2. Hough - detect lines
    lines = cv2.HoughLinesP(img_edges, 1, math.pi / 180.0, 10, minLineLength=2, maxLineGap=5)
    if lines is None or len(lines) == 0:
        return image

    angles = []
    for [[x1, y1, x2, y2]] in lines:
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        angles.append(angle)

    median_angle = float(np.median(angles))  # sa V5

    # note: we use ndimage.rotate bcs to not crop text that spans from corner to corner
    rotated_image = ndimage.rotate(image, median_angle, reshape=True)

    return rotated_image

# ----------------------------------------------------

''' Helper metode za process_image(): '''


''' 1. Preprocess image '''

def prepare_img_binary(image_path):
    image = load_image(image_path)

    img_rotated = rotate_back_image(image)
    img_gray = rgb_to_gray(img_rotated)
    img_binary = gray_to_binary(img_gray)

    return img_binary

# ----------------------------------------------------

''' 2. Detect valid boxes '''

# cv2.RETR_EXTERNAL - only outer borders/edges (e.g., in this case don't detect hole in 'O')
def extract_valid_boxes(img_binary):
    contours, _ = cv2.findContours(img_binary.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if area > 5 and w > 1 and h > 1:  # just formally here, doesn't do much :)
             boxes.append((x, y, w, h))
    return boxes

# ----------------------------------------------------

''' 3. Merge overlapping boxes by x ('%') '''

# handle/merge multiple contour boxes that belong to one character (%)
# https://stackoverflow.com/questions/20925818/algorithm-to-check-if-two-boxes-overlap
# => we don't need 'y' or 'h' because the "boxes" are stacked one on another
def is_overlapping_x(box1, box2):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    start = max(x1, x2)           # start of second box
    end = min(x1 + w1, x2 + w2)   # end of first box

    return start < end

# for merging '%' selected contour boxes to create one big box
def merge_boxes_overlapping_by_x(boxes):
    if boxes is None or len(boxes) == 0:
        return []

    boxes.sort(key=lambda xywh: (xywh[0], xywh[1]))
    merged_boxes = [boxes[0]]

    for current_box in boxes[1:]:
        last_box = merged_boxes[-1]
        if is_overlapping_x(last_box, current_box):
            x1, y1, w1, h1 = last_box
            x2, y2, w2, h2 = current_box

            x = min(x1, x2)                 # xMin
            w = max(x1 + w1, x2 + w2) - x   # xMax = (x + w)

            y = min(y1, y2)                 # yMin
            h = max(y1 + h1, y2 + h2) - y   # yMax = (y + h)

            merged_boxes[-1] = (x, y, w, h)
        else:
            merged_boxes.append(current_box)

    return merged_boxes

# ----------------------------------------------------

''' 4. Extract final images and distances '''

# prekopirano sa V5
def resize_region(region):
    return cv2.resize(region, (28, 28), interpolation=cv2.INTER_NEAREST)
    # interpolation=cv2.INTER_NEAREST - keep sharp edges, don't create blurry gray pixels

def extract_final_regions_and_distances(img_binary, merged_boxes):
    final_regions = []
    final_distances = []

    for i, box in enumerate(merged_boxes):
        x, y, w, h = box
        region = img_binary[y:y + h, x:x + w]
        final_regions.append(resize_region(region))

        if i < len(merged_boxes) - 1:
            next_box = merged_boxes[i + 1]
            dist = next_box[0] - (x + w)
            final_distances.append(dist)

    return final_regions, final_distances

# ----------------------------------------------------

''' Rad na jednoj slici '''

def process_image(image_path):
    # 1. preprocess image
    img_binary = prepare_img_binary(image_path)

    # 2. detect valid boxes
    boxes = extract_valid_boxes(img_binary)

    # 3. merge overlapping boxes by x ('%')
    merged_boxes = merge_boxes_overlapping_by_x(boxes)

    # 4. extract final images and distances
    return extract_final_regions_and_distances(img_binary, merged_boxes)

# ----------------------------------------------------

''' ANN - prekopirano sa V5 '''

def create_ann(output_size):
    ann = Sequential()
    ann.add(Input(shape=(784, )))
    ann.add(Dense(128, activation='sigmoid'))
    ann.add(Dense(output_size, activation='sigmoid'))

    return ann

def train_ann(ann, x_train, y_train, loops_cnt):
    x_train = np.array(x_train, np.float32)  # dati ulaz
    y_train = np.array(y_train, np.float32)  # zeljeni izlazi na date ulaze

    sgd = SGD(learning_rate=0.01, momentum=0.9)
    ann.compile(loss='mean_squared_error', optimizer=sgd)
    ann.fit(x_train, y_train, epochs=loops_cnt, batch_size=1, verbose=0, shuffle=False)
    return ann

def winner(output):
    return max(enumerate(output), key=lambda x: x[1])[0]

# ----------------------------------------------------

''' Hamming distance - for calculating diff with actual text '''

def hamming_distance(str1, str2):
    if len(str1) == len(str2):
        return sum(c1 != c2 for c1, c2 in zip(str1, str2))

    if len(str1) < len(str2):
        shorter, longer = str1, str2
    else:
        shorter, longer = str2, str1

    # AMA
    # TAMA
    length_diff = len(longer) - len(shorter)  # diff = 1
    min_dist = 99999

    for i in range(length_diff + 1):  # [0, 1]
        sub_str = longer[i: i + len(shorter)]  # ['TAM', 'AMA']
        dist = sum(c1 != c2 for c1, c2 in zip(shorter, sub_str))
        if dist < min_dist:
            min_dist = dist

    return min_dist + length_diff

# ----------------------------------------------------

''' Helper metode za print_result() '''


''' 1. Load images and texts from data/.. '''

def load_images_and_texts(data_folder):
    csv_path = os.path.join(data_folder, "texts.csv")
    df = pd.read_csv(csv_path, sep="|")
    return df['image'].values, df['text'].values

# ----------------------------------------------------

''' 2. Extract training data from images and texts '''

def extract_training_data(data_folder, image_names, texts):
    training_rois = []  # region of interest (28x28)
    training_labels = []  # correct answers
    alphabet_chars = set()

    for img_name, text in zip(image_names, texts):
        text_str = str(text)
        for char in text_str:
            if char != ' ':
                alphabet_chars.add(char)

        img_path = os.path.join(data_folder, img_name)
        rois, _ = process_image(img_path)

        text_without_space = text_str.replace(" ", "")
        min_len = min(len(rois), len(text_without_space))

        for i in range(min_len):
            training_rois.append(rois[i])
            training_labels.append(text_without_space[i])

    alphabet = sorted(list(alphabet_chars))
    return training_rois, training_labels, alphabet

# ----------------------------------------------------

''' 3. Train model - prve 3 metode su sa V5 '''

def scale_to_range(image):
    return image / 255  # to [0, 1] range

def matrix_to_vector(image):
    return image.flatten()

def prepare_for_ann(regions):
    ready_for_ann = []
    for region in regions:
        scale = scale_to_range(region)
        ready_for_ann.append(matrix_to_vector(scale))
    return ready_for_ann

def train_ocr_model(training_rois, training_labels, alphabet):
    char_to_index = {}
    for i, char in enumerate(alphabet):
        char_to_index[char] = i

    inputs = prepare_for_ann(training_rois)

    outputs = []
    for char in training_labels:
        arr = np.zeros(len(alphabet))
        if char in char_to_index:
            arr[char_to_index[char]] = 1
        outputs.append(arr)
    outputs = np.array(outputs)

    ann = create_ann(output_size=len(alphabet))
    return train_ann(ann, inputs, outputs, loops_cnt=650)

# ----------------------------------------------------

''' 4. Predict text - preuzeto sa V5, dodan je samo dist > SPACING_THRESHOLD_PX check '''

def predict_text(ann, alphabet, rois, distances):
    inputs = prepare_for_ann(rois)
    predictions = ann.predict(np.array(inputs, np.float32), verbose=0)

    res = alphabet[winner(predictions[0])]

    for i, dist in enumerate(distances):
        if dist > SPACING_THRESHOLD_PX:
            res += ' '
        res += alphabet[winner(predictions[i + 1])]

    return res

# ----------------------------------------------------

''' Helper metoda za plotovanje - GPT generisao '''

def plot_processing_steps(image_path):
    """
    Detailed visualization of the OCR process for a single image.
    Plots: Raw boxes and Merged boxes.
    """
    # 1. Re-create the preprocessing steps manually to get the color rotated image
    image_orig = load_image(image_path)
    image_rotated = rotate_back_image(image_orig)  # Rotate correction
    img_gray = rgb_to_gray(image_rotated)
    img_binary = gray_to_binary(img_gray)

    # 2. Draw Raw Boxes (Blue)
    raw_boxes = extract_valid_boxes(img_binary)
    img_raw_viz = image_rotated.copy()
    for (x, y, w, h) in raw_boxes:
        cv2.rectangle(img_raw_viz, (x, y), (x + w, y + h), (0, 0, 255), 1)  # Blue in RGB (actually red in plt, let's use blue logic)
        # Note: matplotlib expects RGB. (0,0,255) is Blue.

    # 3. Draw Merged Boxes (Red)
    merged_boxes = merge_boxes_overlapping_by_x(raw_boxes)
    img_merged_viz = image_rotated.copy()

    for i, box in enumerate(merged_boxes):
        x, y, w, h = box

        # Draw box (Red: 255, 0, 0)
        cv2.rectangle(img_merged_viz, (x, y), (x + w, y + h), (255, 0, 0), 2)

        # Draw index number above box
        cv2.putText(img_merged_viz, str(i), (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    # 4. PLOTTING
    plt.figure(figsize=(20, 8))
    plt.suptitle(f"OCR Processing Steps for image: {os.path.basename(image_path)}", fontsize=16)

    # Subplot 1: Raw Detected Contours
    plt.subplot(1, 2, 1)
    plt.imshow(img_raw_viz)
    plt.title(f"1. Raw Detected Contours ({len(raw_boxes)} found)")
    plt.axis('off')

    # Subplot 2: Final Merged Boxes
    plt.subplot(1, 2, 2)
    plt.imshow(img_merged_viz)
    plt.title(f"2. Merged Boxes ({len(merged_boxes)} characters)")
    plt.axis('off')

    plt.tight_layout()
    plt.show(block=True)

# ----------------------------------------------------

''' Main '''

def print_result(data_folder):
    # 1. load images and text from data/...
    #print("Step 1: Loading images and texts started...")
    start_time = time.time()
    image_names, texts = load_images_and_texts(data_folder)
    end_time = time.time()
    #print(f"Step 1 finished. Time taken: {end_time - start_time:.2f}s")

    # 2. extract training data
    #print("Step 2: Extracting training data started...")
    start_time = time.time()
    training_rois, training_labels, alphabet = extract_training_data(data_folder, image_names, texts)
    end_time = time.time()
    #print(f"Step 2 finished. Time taken: {end_time - start_time:.2f}s")

    # 3. train model
    #print("Step 3: Training model started...")
    start_time = time.time()
    ann = train_ocr_model(training_rois, training_labels, alphabet)
    end_time = time.time()
    #print(f"Step 3 finished. Time taken: {end_time - start_time:.2f}s")

    # 4. predict text and evaluate
    #print("Step 4: Predicting text and evaluating started...")
    start_time = time.time()
    total_distance = 0
    for img_name, text in zip(image_names, texts):
        img_path = os.path.join(data_folder, img_name)
        rois, distances = process_image(img_path)

        predicted = predict_text(ann, alphabet, rois, distances)
        distance = hamming_distance(str(text), predicted)
        #print(f"Image: {img_name} - Predicted: '{predicted}' - Original: '{text}' - Hamming distance: {distance}")
        total_distance += distance
    end_time = time.time()
    #print(f"Step 4 finished. Time taken: {end_time - start_time:.2f}s")

    #print(f"Total Hamming distance: {total_distance}")
    print(total_distance)


if __name__ == "__main__":
    arg = "data/"
    if len(sys.argv) > 1:
        arg = sys.argv[1]

    #plot_processing_steps(os.path.join(arg, "picture_9.png"))
    print_result(arg)







