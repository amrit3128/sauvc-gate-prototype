import cv2
import os
import glob
import time
import numpy as np

image_folder = 'Half_time/'

def Filters(image):
    image_copy = image.copy()

    lab_image = cv2.cvtColor(image_copy, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab_image)

    clahe_for_l = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(16,16))
    clahe_for_b = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4,4))
    clahe_b = clahe_for_b.apply(b_channel)
    clahe_l = clahe_for_l.apply(l_channel)

    # Merge CLAHE processed channels back
    lab_clahe = cv2.merge((clahe_l, a_channel, clahe_b))
    image_clahe = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)

    # Adjust brightness and exposure
    gray_image = cv2.cvtColor(image_copy, cv2.COLOR_BGR2GRAY)
    brightness = np.mean(gray_image)
    exposure_factor = (-0.0044117) * brightness + 1.695287
    balanced_image = np.clip(image_clahe * exposure_factor, 0, 255).astype(np.uint8)

    # Apply Sobel Edge Detection
    scale = 1.2
    delta = 0
    ddepth = cv2.CV_16S
    blurred_image = cv2.GaussianBlur(balanced_image, (3, 3), 0)
    gray = cv2.cvtColor(blurred_image, cv2.COLOR_BGR2GRAY)
    grad_x = cv2.Sobel(gray, ddepth, 1, 0, ksize=3, scale=scale, delta=delta, borderType=cv2.BORDER_DEFAULT)
    grad_y = cv2.Sobel(gray, ddepth, 0, 1, ksize=3, scale=scale, delta=delta, borderType=cv2.BORDER_DEFAULT)

    abs_grad_x = cv2.convertScaleAbs(grad_x)
    abs_grad_y = cv2.convertScaleAbs(grad_y)
    grad = cv2.addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0)

    # Threshold the Sobel output
    _, grad = cv2.threshold(grad, 50, 255, cv2.THRESH_BINARY)

    # Detect lines using Hough Line Transform
    linesP = cv2.HoughLinesP(grad, 1, np.pi / 180, 50, None, 50, 10)

    if linesP is not None:
        for i in range(0, len(linesP)):
            l = linesP[i][0]
            cv2.line(image_copy, (l[0], l[1]), (l[2], l[3]), (0, 0, 255), 3, cv2.LINE_AA)

    return image_copy

# Get all image file paths from the folder (assuming .png files, adjust as necessary)
image_paths = sorted(glob.glob(os.path.join(image_folder, '*.png')))

# Check if any images exist in the folder
if not image_paths:
    print(f"No images found in folder: {image_folder}")
    exit()

# Read the first image to get dimensions (assuming all images are the same size)
first_image = cv2.imread(image_paths[0])
if first_image is None:
    print("Error reading images. Exiting...")
    exit()

# Get image dimensions
height, width, _ = first_image.shape

# Create a window to display video
cv2.namedWindow('Original and Filtered Footage', cv2.WINDOW_NORMAL)

# FPS counter variables
prev_time = time.time()

# Loop through all images and process them
for image_path in image_paths:
    # Read the image
    original_image = cv2.imread(image_path)
    
    if original_image is None:
        print(f"Error reading image: {image_path}")
        continue

    # Apply the Filters function to the image
    filtered_image = Filters(original_image)

    # Concatenate the original and filtered image horizontally for side-by-side view
    combined_frame = cv2.hconcat([original_image, filtered_image])

    # Calculate FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    # Put the FPS text on the combined image
    cv2.putText(combined_frame, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Display the side-by-side images as video footage
    cv2.imshow('Original and Filtered Footage', combined_frame)

    # Wait for 30ms between frames (adjust for different playback speeds)
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

# Close all OpenCV windows
cv2.destroyAllWindows()
