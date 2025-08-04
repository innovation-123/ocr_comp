#train
'''from ultralytics import YOLO

# Load a model
model = YOLO("yolo11s-seg.pt")  # load a pretrained model (recommended for training)

# Train the model
results = model.train(data="data.yaml", epochs=500, device=0)'''

#annotate
'''from ultralytics.data.annotator import auto_annotate

auto_annotate(data="dataset/train/images", det_model="best_det.pt", sam_model="sam_b.pt") '''

#show bad files
'''from pathlib import Path

label_dir = Path("/home/innovationlab1/Desktop/Receipt_seg/dataset1/valid/labels")
broken_files = []

for label_file in label_dir.glob("*.txt"):
    with open(label_file, "r") as f:
        lines = f.readlines()

    for line_num, line in enumerate(lines):
        items = line.strip().split()
        if len(items) < 7:
            broken_files.append((label_file.name, line_num + 1, items))
            break  # one bad line is enough to flag the file

print(f"\nFound {len(broken_files)} bad label files.\n")
for name, line_no, items in broken_files:
    print(f"⚠️ {name}, line {line_no}: only {len(items)} items → {items}") '''
    
    
#predict
'''from ultralytics import YOLO

# Load a model
model = YOLO("best.pt")  # load a pretrained model (recommended for training)

# Train the model
results = model.predict(source=0, show=True, conf=0.8, show_boxes=True)'''

#chech stability and rectify
'''import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLOv8-seg model
model = YOLO("best.pt")  # your segmentation model

# Initialize video capture
cap = cv2.VideoCapture(0)

stable_counter = 0
stable_threshold = 30
last_box = None
snapshot_taken = False

def is_stable(box1, box2, threshold=20):
    if box1 is None or box2 is None:
        return False
    return np.linalg.norm(np.array(box1) - np.array(box2)) < threshold

def rectify_perspective(image, mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    cnt = max(contours, key=cv2.contourArea)
    epsilon = 0.02 * cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, epsilon, True)

    if len(approx) != 4:
        return None

    pts = approx.reshape(4, 2).astype(np.float32)

    # Order points: top-left, top-right, bottom-right, bottom-left
    def order_points(pts):
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect

    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxWidth = int(max(widthA, widthB))
    maxHeight = int(max(heightA, heightB))

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))

    return warped

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(source=frame, conf=0.8, verbose=False)[0]

    if results.masks is not None and results.boxes is not None:
        if len(results.masks.data) > 0:
            mask = results.masks.data[0].cpu().numpy().astype(np.uint8)
            box = results.boxes.xyxy[0].cpu().numpy()

            # Compare box to previous
            if is_stable(box, last_box):
                stable_counter += 1
            else:
                stable_counter = 0
            last_box = box

            # Resize mask to frame size
            mask_resized = cv2.resize(mask, (frame.shape[1], frame.shape[0])) * 255
            frame_masked = cv2.bitwise_and(frame, frame, mask=mask_resized.astype(np.uint8))

            if stable_counter >= stable_threshold and not snapshot_taken:
                print("📸 Stable detection — capturing and rectifying!")
                rectified = rectify_perspective(frame, mask_resized.astype(np.uint8))
                if rectified is not None:
                    cv2.imwrite("rectified_receipt.jpg", rectified)
                    # Display the rectified color image
                    cv2.imshow("Rectified Receipt", rectified)
                    snapshot_taken = True

            # Draw the detection
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"Stable: {stable_counter}", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    cv2.imshow("Segmented Stream", frame)
    if cv2.waitKey(1) == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows() ''' 

#best one sofar

'''import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("best.pt")
cap = cv2.VideoCapture(0)

stable_counter = 0
stable_threshold = 30
last_box = None
snapshot_taken = False
rectified = None

def is_stable(box1, box2, threshold=20):
    if box1 is None or box2 is None:
        return False
    return np.linalg.norm(np.array(box1) - np.array(box2)) < threshold

def improve_contour_detection(mask):
    kernel = np.ones((5,5), np.uint8)
    processed_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    processed_mask = cv2.morphologyEx(processed_mask, cv2.MORPH_OPEN, kernel)
    return processed_mask

def get_best_quadrilateral(contour):
    """Convert any contour to best-fit quadrilateral"""
    epsilon = 0.02 * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    
    # If we already have 4 points, return them
    if len(approx) == 4:
        return approx.reshape(4, 2)
    
    # If we have more than 4 points, try to simplify
    while len(approx) > 4:
        epsilon *= 1.2
        approx = cv2.approxPolyDP(contour, epsilon, True)
        if len(approx) <= 4:
            break
    
    # If we still have more than 4 points, take the convex hull
    if len(approx) > 4:
        approx = cv2.convexHull(contour)
    
    # If we have less than 4 points, use bounding rectangle
    if len(approx) < 4:
        rect = cv2.minAreaRect(contour)
        box = cv2.boxPoints(rect)
        return box
    
    # Final check - if we somehow still don't have 4 points
    if len(approx) != 4:
        return None
    
    return approx.reshape(4, 2)

def rectify_perspective(image, mask):
    processed_mask = improve_contour_detection(mask)
    contours, _ = cv2.findContours(processed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None

    cnt = max(contours, key=cv2.contourArea)
    pts = get_best_quadrilateral(cnt)
    
    if pts is None:
        return None

    # Order points: top-left, top-right, bottom-right, bottom-left
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # Top-left
    rect[2] = pts[np.argmax(s)]  # Bottom-right
    
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # Top-right
    rect[3] = pts[np.argmax(diff)]  # Bottom-left

    # Calculate destination points
    width = max(
        np.linalg.norm(rect[1] - rect[0]),
        np.linalg.norm(rect[3] - rect[2])
    )
    height = max(
        np.linalg.norm(rect[3] - rect[0]),
        np.linalg.norm(rect[2] - rect[1])
    )
    
    # Skip unrealistic aspect ratios
    if width/height > 5 or height/width > 5:
        return None

    dst = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (int(width), int(height)))
    
    return warped

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(source=frame, conf=0.9, verbose=False)[0]
    status = "NO RECEIPT DETECTED"

    if results.masks is not None and results.boxes is not None:
        if len(results.masks.data) > 0:
            mask = results.masks.data[0].cpu().numpy().astype(np.uint8)
            box = results.boxes.xyxy[0].cpu().numpy()

            if is_stable(box, last_box):
                stable_counter += 1
            else:
                stable_counter = 0
            last_box = box

            # Resize mask to frame dimensions
            mask_resized = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
            
            # Create a colored mask (green in this case)
            color_mask = np.zeros_like(frame)
            color_mask[mask_resized > 0] = [0, 255, 0]  # Green color for mask
            
            # Blend mask with original frame
            alpha = 0.8  # Transparency factor
            frame_with_mask = cv2.addWeighted(frame, 1, color_mask, alpha, 0)
            
            # Draw bounding box (optional)
            #x1, y1, x2, y2 = box.astype(int)
            #cv2.rectangle(frame_with_mask, (x1, y1), (x2, y2), (255, 255, 0), 2)

            if stable_counter >= stable_threshold and not snapshot_taken:
                print("Attempting rectification...")
                rectified = rectify_perspective(frame, mask_resized * 255)  # Multiply by 255 for binary mask
                
                if rectified is not None:
                    cv2.imwrite("rectified_receipt.jpg", rectified)
                    cv2.imshow("Rectified Receipt", rectified)
                    snapshot_taken = True
                    print("Successfully rectified receipt!")
                    status = "RECEIPT CAPTURED"
                else:
                    print("Rectification failed - adjusting position")
                    stable_counter = stable_threshold - 5
                    status = "ADJUST POSITION"
            else:
                status = "READY" if stable_counter >= stable_threshold else "STABILIZING"
            
            # Display frame with mask overlay
            display_frame = frame_with_mask
    else:
        display_frame = frame  # Show original frame if no detection
    
    cv2.putText(display_frame, f"Status: {status} | Stable: {stable_counter}/{stable_threshold}", 
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    cv2.imshow("Segmented Stream", display_frame)
    if cv2.waitKey(1) == 27:
        break '''
        

import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("best.pt")
cap = cv2.VideoCapture(0)

stable_counter = 0
stable_threshold = 30
last_box = None
snapshot_taken = False
rectified = None

def is_stable(box1, box2, threshold=20):
    if box1 is None or box2 is None:
        return False
    return np.linalg.norm(np.array(box1) - np.array(box2)) < threshold

def improve_contour_detection(mask):
    # More aggressive morphological operations
    kernel = np.ones((7,7), np.uint8)
    processed_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    processed_mask = cv2.morphologyEx(processed_mask, cv2.MORPH_OPEN, kernel)
    
    # Additional noise removal
    processed_mask = cv2.medianBlur(processed_mask, 5)
    return processed_mask

def order_points(pts):
    """Order points consistently: top-left, top-right, bottom-right, bottom-left"""
    rect = np.zeros((4, 2), dtype="float32")
    
    # Sum and difference method for ordering
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # Top-left (smallest sum)
    rect[2] = pts[np.argmax(s)]  # Bottom-right (largest sum)
    
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # Top-right (smallest difference)
    rect[3] = pts[np.argmax(diff)]  # Bottom-left (largest difference)
    
    return rect

def get_best_quadrilateral(contour):
    """Convert any contour to best-fit quadrilateral with better approximation"""
    # Start with a smaller epsilon for better precision
    epsilon = 0.01 * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    
    # Gradually increase epsilon until we get 4 points or fewer
    max_iterations = 10
    iteration = 0
    while len(approx) > 4 and iteration < max_iterations:
        epsilon *= 1.15
        approx = cv2.approxPolyDP(contour, epsilon, True)
        iteration += 1
    
    # If we have exactly 4 points, great!
    if len(approx) == 4:
        return approx.reshape(4, 2)
    
    # If we have more than 4 points, use convex hull and then approximate
    if len(approx) > 4:
        hull = cv2.convexHull(contour)
        epsilon = 0.02 * cv2.arcLength(hull, True)
        approx = cv2.approxPolyDP(hull, epsilon, True)
        
        if len(approx) == 4:
            return approx.reshape(4, 2)
    
    # Fallback: use minimum area rectangle
    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect)
    return box.astype(np.float32)

def validate_quadrilateral(pts, min_area=1000):
    """Validate if the quadrilateral makes sense for a receipt"""
    if pts is None or len(pts) != 4:
        return False
    
    # Check if area is reasonable
    area = cv2.contourArea(pts.astype(np.int32))
    if area < min_area:
        return False
    
    # Check if points form a reasonable quadrilateral (not too degenerate)
    # Calculate distances between consecutive points
    distances = []
    for i in range(4):
        p1 = pts[i]
        p2 = pts[(i + 1) % 4]
        distances.append(np.linalg.norm(p2 - p1))
    
    # Check if any side is too short compared to others
    min_dist = min(distances)
    max_dist = max(distances)
    if min_dist < max_dist * 0.1:  # If one side is less than 10% of the longest side
        return False
    
    return True

def rectify_perspective(image, mask):
    processed_mask = improve_contour_detection(mask)
    contours, _ = cv2.findContours(processed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        print("No contours found")
        return None

    # Get the largest contour
    cnt = max(contours, key=cv2.contourArea)
    
    # Check if contour is large enough
    if cv2.contourArea(cnt) < 5000:  # Minimum area threshold
        print("Contour too small")
        return None
    
    pts = get_best_quadrilateral(cnt)
    
    if pts is None or not validate_quadrilateral(pts):
        print("Invalid quadrilateral detected")
        return None

    # Order points consistently
    rect = order_points(pts)
    
    # Calculate dimensions more robustly
    # Width: average of top and bottom edges
    top_width = np.linalg.norm(rect[1] - rect[0])
    bottom_width = np.linalg.norm(rect[2] - rect[3])
    width = int((top_width + bottom_width) / 2)
    
    # Height: average of left and right edges
    left_height = np.linalg.norm(rect[3] - rect[0])
    right_height = np.linalg.norm(rect[2] - rect[1])
    height = int((left_height + right_height) / 2)
    
    # Ensure minimum dimensions
    width = max(width, 200)
    height = max(height, 200)
    
    # Check aspect ratio is reasonable for a receipt
    aspect_ratio = width / height if height > 0 else 0
    if aspect_ratio > 3 or aspect_ratio < 0.3:  # More lenient aspect ratio
        print(f"Unrealistic aspect ratio: {aspect_ratio:.2f}")
        # Don't return None, but adjust dimensions
        if aspect_ratio > 3:
            height = int(width / 2)  # Make it more rectangular
        else:
            width = int(height / 2)
    
    # Define destination points for rectification
    dst = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype="float32")

    try:
        # Get perspective transform matrix
        M = cv2.getPerspectiveTransform(rect, dst)
        
        # Apply perspective transformation
        warped = cv2.warpPerspective(image, M, (width, height))
        
        # Validate the result
        if warped is None or warped.size == 0:
            print("Warping resulted in empty image")
            return None
            
        # Check if the warped image has reasonable content (not all black/white)
        gray_warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        mean_intensity = np.mean(gray_warped)
        if mean_intensity < 10 or mean_intensity > 245:
            print(f"Warped image has poor intensity distribution: {mean_intensity}")
            return None
        
        return warped
        
    except Exception as e:
        print(f"Error during perspective transformation: {e}")
        return None

# Add debug visualization function
def visualize_detection(frame, mask, pts=None):
    """Visualize the detection process for debugging"""
    debug_frame = frame.copy()
    
    # Show mask overlay
    color_mask = np.zeros_like(frame)
    color_mask[mask > 0] = [0, 255, 0]
    debug_frame = cv2.addWeighted(debug_frame, 0.7, color_mask, 0.3, 0)
    
    # Draw detected corners if available
    if pts is not None:
        for i, pt in enumerate(pts):
            cv2.circle(debug_frame, tuple(pt.astype(int)), 8, (0, 0, 255), -1)
            cv2.putText(debug_frame, str(i), tuple(pt.astype(int)), 
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    return debug_frame

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(source=frame, conf=0.9, verbose=False)[0]
    status = "NO RECEIPT DETECTED"

    if results.masks is not None and results.boxes is not None:
        if len(results.masks.data) > 0:
            mask = results.masks.data[0].cpu().numpy().astype(np.uint8)
            box = results.boxes.xyxy[0].cpu().numpy()

            if is_stable(box, last_box):
                stable_counter += 1
            else:
                stable_counter = 0
            last_box = box

            # Resize mask to frame dimensions
            mask_resized = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
            
            # Create debug visualization
            display_frame = visualize_detection(frame, mask_resized)

            if stable_counter >= stable_threshold and not snapshot_taken:
                print("Attempting rectification...")
                
                # Try rectification with better error handling
                rectified = rectify_perspective(frame, mask_resized * 255)
                
                if rectified is not None:
                    cv2.imwrite("rectified_receipt.jpg", rectified)
                    cv2.imshow("Rectified Receipt", rectified)
                    snapshot_taken = True
                    print("Successfully rectified receipt!")
                    status = "RECEIPT CAPTURED"
                else:
                    print("Rectification failed - need better positioning")
                    stable_counter = max(0, stable_counter - 10)  # Reset counter more aggressively
                    status = "ADJUST POSITION - MOVE RECEIPT"
            else:
                if stable_counter >= stable_threshold:
                    status = "READY TO CAPTURE"
                else:
                    status = f"STABILIZING ({stable_counter}/{stable_threshold})"
    else:
        display_frame = frame  # Show original frame if no detection
    
    # Add more informative status display
    cv2.putText(display_frame, f"Status: {status}", 
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(display_frame, f"Status: {status}", 
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)

    cv2.imshow("Receipt Detection", display_frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC key
        break
    elif key == ord('r'):  # Reset capture
        snapshot_taken = False
        stable_counter = 0
        print("Reset capture state")

cap.release()
cv2.destroyAllWindows()