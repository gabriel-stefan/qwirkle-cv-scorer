import cv2 as cv
import numpy as np
import os
import sys
import glob


def show_image(title, image, cmap_type='gray'):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8,6))
    if len(image.shape) == 3 and image.shape[2] == 3:
        image_rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        plt.imshow(image_rgb)
    else:
        plt.imshow(image, cmap=cmap_type)
    plt.title(title)
    plt.axis('off')
    plt.show()


def get_top_corner(img):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    gray = cv.GaussianBlur(gray, (25, 25), 0)
    _, thresh = cv.threshold(gray, 60, 255, cv.THRESH_BINARY_INV)
    kernel = np.ones((15, 15), np.uint8)
    thresh = cv.morphologyEx(thresh, cv.MORPH_CLOSE, kernel)
    
    contours, _ = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return None
    
    all_points = np.vstack(contours)
    x, y, w, h = cv.boundingRect(all_points)
    
    return (x, y)


def detect_tiles_bonus(img, top_corner):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    gray = cv.GaussianBlur(gray, (25, 25), 0)
    _, thresh = cv.threshold(gray, 61, 255, cv.THRESH_BINARY_INV)
    kernel = np.ones((17, 17), np.uint8)
    thresh = cv.morphologyEx(thresh, cv.MORPH_CLOSE, kernel)
    kernel2 = np.ones((11, 11), np.uint8)
    thresh = cv.dilate(thresh, kernel2, iterations=1)

    contours, _ = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    thresh_filled = np.zeros_like(thresh)
    cv.drawContours(thresh_filled, contours, -1, 255, cv.FILLED)
    
    x_start, y_start = top_corner
    h, w = img.shape[:2]
    
    tiles = []
    cell_size = 165
    white_threshold = 0.53

    cells_left = (x_start // cell_size) + 1
    cells_above = (y_start // cell_size) + 1
    
    cells_right = ((w - x_start) // cell_size) + 1
    cells_below = ((h - y_start) // cell_size) + 1
    
    for row in range(-cells_above, cells_below):
        for col in range(-cells_left, cells_right):
            y1 = y_start + row * cell_size
            y2 = y_start + (row + 1) * cell_size
            x1 = x_start + col * cell_size
            x2 = x_start + (col + 1) * cell_size
            
            if y1 < 0 or y2 > h or x1 < 0 or x2 > w:
                continue
            
            patch = thresh_filled[y1:y2, x1:x2]
            
            if patch.size == 0:
                continue
            
            white_pixel_ratio = np.sum(patch == 255) / (cell_size * cell_size)
            
            if white_pixel_ratio > white_threshold:
                tiles.append((row, col))
    
    return tiles


def load_templates(template_folder='templates'):
    templates = {}
    template_files = {
        'circle': 'circle.jpg',
        'clover': 'clover.jpg',
        'diamond': 'diamond.jpg',
        'eight-star': 'eight-star.jpg',
        'four-star': 'four-star.jpg',
        'square': 'square.jpg'
    }
    
    for shape_name, filename in template_files.items():
        path = os.path.join(template_folder, filename)
        template = cv.imread(path, cv.IMREAD_GRAYSCALE)
        template = cv.GaussianBlur(template, (7, 7), 0)
        templates[shape_name] = template
    
    return templates


def match_shape(patch, templates):
    best_shape = None
    best_score = -1
    best_location = None
    best_template = None
    
    for shape_name, template in templates.items():
        result = cv.matchTemplate(patch, template, cv.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv.minMaxLoc(result)
        
        if max_val > best_score:
            best_score = max_val
            best_shape = shape_name
            best_location = max_loc
            best_template = template
    
    return best_shape, best_location, best_template


def detect_color(patch_bgr, template, match_location):
    color_ranges = {
        'red': [([160, 100, 100], [180, 255, 255])],
        'orange': [([0, 150, 150], [10, 255, 255])],
        'yellow': [([20, 140, 140], [60, 255, 255])],
        'green': [([40, 150, 0], [90, 255, 150])],
        'blue': [([90, 100, 80], [150, 255, 255])],
        'white': [([53, 0, 180], [150, 70, 255])],
    }
    
    h, w = template.shape
    x, y = match_location
    
    y_end = min(y + h, patch_bgr.shape[0])
    x_end = min(x + w, patch_bgr.shape[1])
    shape_region = patch_bgr[y:y_end, x:x_end]
    
    hsv = cv.cvtColor(shape_region, cv.COLOR_BGR2HSV)
    
    color_scores = {}
    for color_name, ranges in color_ranges.items():
        total_pixels = 0
        for lower, upper in ranges:
            mask = cv.inRange(hsv, np.array(lower), np.array(upper))
            total_pixels += np.sum(mask > 0)
        color_scores[color_name] = total_pixels
    
    best_color = max(color_scores.items(), key=lambda x: x[1])
    return best_color[0]


def extract_tile_patch_bonus(img, row, col, top_corner):
    x_start, y_start = top_corner
    h, w = img.shape[:2]
    
    cell_size = 165
    patch_size = 300
    center_x = x_start + col * cell_size + cell_size // 2
    center_y = y_start + row * cell_size + cell_size // 2
    
    half_patch = patch_size // 2
    y1 = max(0, center_y - half_patch)
    y2 = min(h, center_y + half_patch)
    x1 = max(0, center_x - half_patch)
    x2 = min(w, center_x + half_patch)
    
    if y2 - y1 < 50 or x2 - x1 < 50:  
        return None
    
    return img[y1:y2, x1:x2]


def calculate_score_bonus(all_tiles, new_tiles):
    if not new_tiles:
        return 0
    
    score = 0
    processed_lines = set()
    
    for (row, col) in new_tiles:
        line_key_h = ('h', row)
        if line_key_h not in processed_lines:
            tiles_in_row = [c for (r, c) in all_tiles if r == row]
            if tiles_in_row:
                tiles_in_row.sort()
                segments = []
                current_segment = [tiles_in_row[0]]
                for i in range(1, len(tiles_in_row)):
                    if tiles_in_row[i] == current_segment[-1] + 1:
                        current_segment.append(tiles_in_row[i])
                    else:
                        if len(current_segment) > 1:
                            segments.append(current_segment)
                        current_segment = [tiles_in_row[i]]
                if len(current_segment) > 1:
                    segments.append(current_segment)
                
                for segment in segments:
                    if col in segment:
                        line_length = len(segment)
                        score += line_length
                        if line_length == 6:  
                            score += 6
                        processed_lines.add(line_key_h)
                        break
        
        line_key_v = ('v', col)
        if line_key_v not in processed_lines:
            tiles_in_col = [r for (r, c) in all_tiles if c == col]
            if tiles_in_col:
                tiles_in_col.sort()
                segments = []
                current_segment = [tiles_in_col[0]]
                for i in range(1, len(tiles_in_col)):
                    if tiles_in_col[i] == current_segment[-1] + 1:
                        current_segment.append(tiles_in_col[i])
                    else:
                        if len(current_segment) > 1:
                            segments.append(current_segment)
                        current_segment = [tiles_in_col[i]]
                if len(current_segment) > 1:
                    segments.append(current_segment)
                
                for segment in segments:
                    if row in segment:
                        line_length = len(segment)
                        score += line_length
                        if line_length == 6: 
                            score += 6
                        processed_lines.add(line_key_v)
                        break
    
    if score == 0 and len(new_tiles) == 1:
        score = 1
    
    return score


def evaluate_bonus(folder_path, output_folder='results_bonus'):
    shape_to_code = {
        'circle': '1',
        'clover': '2',
        'diamond': '3',
        'square': '4',
        'four-star': '5',
        'eight-star': '6'
    }
    
    color_to_code = {
        'red': 'R',
        'blue': 'B',
        'green': 'G',
        'yellow': 'Y',
        'orange': 'O',
        'white': 'W'
    }
    
    os.makedirs(output_folder, exist_ok=True)
    
    templates = load_templates('templates')
    if not templates:
        print("Error: No templates loaded. Please check templates folder path.")
        return
    
    images = sorted(glob.glob(f'{folder_path}/*.jpg'))
    if not images:
        print(f"No images found in {folder_path}")
        return None
    
    first_img = cv.imread(images[0])
    top_corner = get_top_corner(first_img)
    
    prev_tiles = set()
    
    for idx, img_path in enumerate(images):
        basename = os.path.basename(img_path)
        move_name = basename.replace('.jpg', '')
        img = cv.imread(img_path)
        if img is None:
            continue
        
        tiles = detect_tiles_bonus(img, top_corner)
        tiles_set = set(tiles)
        added_tiles = tiles_set if idx == 0 else tiles_set - prev_tiles
        
        all_tiles_inverted = {(-r, c) for (r, c) in tiles_set}
        new_tiles_inverted = {(-r, c) for (r, c) in added_tiles}
        
        detected_tiles = []
        for (row, col) in added_tiles:
            row_inverted = -row
            patch_bgr = extract_tile_patch_bonus(img, row, col, top_corner)
            if patch_bgr is None:
                continue
            
            patch_gray = cv.cvtColor(patch_bgr, cv.COLOR_BGR2GRAY)
            patch_gray = cv.GaussianBlur(patch_gray, (7, 7), 0)
            shape, location, template = match_shape(patch_gray, templates)
            color = detect_color(patch_bgr, template, location)
            
            shape_code = shape_to_code.get(shape, '1')
            color_code = color_to_code.get(color, 'R')
            
            detected_tiles.append((col, row_inverted, f"{shape_code}{color_code}"))
        
        calculated_score = calculate_score_bonus(all_tiles_inverted, new_tiles_inverted)
        
        output_filename = f'{move_name}.txt'
        output_path = os.path.join(output_folder, output_filename)
        
        with open(output_path, 'w') as f:
            for col, row, tile_code in sorted(detected_tiles, key=lambda x: (x[0], -x[1])):
                f.write(f"{col} {row} {tile_code}\n")
            f.write(f"{calculated_score}\n")
        
        prev_tiles = tiles_set
    
    print(f"\nAll results written to '{output_folder}/' folder.")


if __name__ == '__main__':
    if len(sys.argv) == 3:
        input_folder = sys.argv[1]
        output_folder = sys.argv[2]
    else:
        sys.exit("Incorrect format. Please check ReadME.txt for instructions.")
    
    print(f"Input folder: {input_folder}")
    print(f"Output folder: {output_folder}")
    print()
    
    evaluate_bonus(input_folder, output_folder)
