import cv2 as cv
import numpy as np
import os
import matplotlib.pyplot as plt
import glob
import sys


def show_image(title, image, cmap_type='gray'):
    plt.figure(figsize=(8,6))
    if len(image.shape) == 3 and image.shape[2] == 3:
        image_rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        plt.imshow(image_rgb)
    else:
        plt.imshow(image, cmap=cmap_type)
    plt.title(title)
    plt.axis('off')
    plt.show()


def extract_board(image_path):
    img = cv.imread(image_path)
    if img is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    gray_blurred = cv.GaussianBlur(gray, (25, 25), 0)
    thresh = cv.adaptiveThreshold(gray_blurred, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv.THRESH_BINARY_INV, 15, 3)
    kernel = np.ones((15, 15), np.uint8)
    clean = cv.morphologyEx(thresh, cv.MORPH_CLOSE, kernel)

    contours, _ = cv.findContours(clean, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        raise ValueError(f"No contours found in image: {image_path}")
    
    max_area = 0
    top_left = top_right = bottom_left = bottom_right = None
    
    for i in range(len(contours)):
        if len(contours[i]) > 3:
            possible_top_left = None
            possible_bottom_right = None
            
            for point in contours[i].squeeze():
                if possible_top_left is None or point[0] + point[1] < possible_top_left[0] + possible_top_left[1]:
                    possible_top_left = point
                if possible_bottom_right is None or point[0] + point[1] > possible_bottom_right[0] + possible_bottom_right[1]:
                    possible_bottom_right = point

            diff = np.diff(contours[i].squeeze(), axis=1)
            possible_top_right = contours[i].squeeze()[np.argmin(diff)]
            possible_bottom_left = contours[i].squeeze()[np.argmax(diff)]
            
            candidate_area = cv.contourArea(np.array([[possible_top_left], [possible_top_right], 
                                                        [possible_bottom_right], [possible_bottom_left]]))
            if candidate_area > max_area:
                max_area = candidate_area
                top_left = possible_top_left
                bottom_right = possible_bottom_right
                top_right = possible_top_right
                bottom_left = possible_bottom_left
    
    if top_left is None:
        raise ValueError(f"Failed to detect board corners in image: {image_path}")
    
    board_size = 2400
    output_size = (2500, 2500)
    puzzle = np.array([top_left, top_right, bottom_right, bottom_left], dtype="float32")
    padding = 50
    destination_of_puzzle = np.array([
        [padding, padding],
        [board_size + padding, padding],
        [board_size + padding, board_size + padding],
        [padding, board_size + padding]
    ], dtype="float32")
    
    M = cv.getPerspectiveTransform(puzzle, destination_of_puzzle)
    warped = cv.warpPerspective(img, M, output_size)
    
    return warped


def detect_black_tiles(img):
    
    tile_matrix = np.full((16, 16), '.', dtype=str)
    
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    _, thresh = cv.threshold(gray, 60, 255, cv.THRESH_BINARY_INV)
    kernel = np.ones((15, 15), np.uint8)
    thresh = cv.morphologyEx(thresh, cv.MORPH_CLOSE, kernel)
    
    cell_size = 150
    padding = 50

    for row in range(16):
        for col in range(16):
            y1 = padding + row * cell_size
            y2 = padding + (row + 1) * cell_size
            x1 = padding + col * cell_size
            x2 = padding + (col + 1) * cell_size
            
            patch = thresh[y1:y2, x1:x2]
            
            white_pixel_ratio = np.sum(patch == 255) / (cell_size * cell_size)
            
            if white_pixel_ratio > 0.3:
                tile_matrix[row][col] = 'X'
    
    return tile_matrix


def initialize_board_with_bonuses(img):
    tile_matrix = detect_black_tiles(img)
    
    board = np.full((16, 16), None, dtype=object)
    
    for row in range(16):
        for col in range(16):
            if tile_matrix[row][col] == 'X':
                board[row][col] = ('X', 0)
            else:
                board[row][col] = ('.', 0)
    
    forbidden_cols = {0, 7, 8, 15}
    
    for row in range(16):
        for col in range(16):
            if board[row][col][0] == 'X': 
                for neighbor_col in [col - 1, col + 1]:
                    if 0 <= neighbor_col < 16 and neighbor_col not in forbidden_cols:
                        if board[row][neighbor_col][0] != 'X':
                            board[row][neighbor_col] = ('-', 1)
    
    bonus2_rows = [1, 6, 9, 14]
    bonus2_pairs = [(1, 6), (9, 14)]  
    
    for row in bonus2_rows:
        for col1, col2 in bonus2_pairs:
            if board[row][col1][0] == 'X' and board[row][col2][0] != 'X':
                board[row][col2] = ('-', 2)
            if board[row][col2][0] == 'X' and board[row][col1][0] != 'X':
                board[row][col1] = ('-', 2)
    
    return board


def calculate_score(board, new_tiles):
   
    score = 0
    seen_lines = set()
    
    for row, col in new_tiles:
        left = col
        right = col
        while left > 0 and board[row][left - 1][0] == 'X':
            left -= 1
        while right < 15 and board[row][right + 1][0] == 'X':
            right += 1
        
        h_len = right - left + 1
        if h_len >= 2:
            line_id = ('H', row, left, right)
            if line_id not in seen_lines:
                seen_lines.add(line_id)
                score += h_len + (6 if h_len == 6 else 0) 
        
        top = row
        bottom = row
        while top > 0 and board[top - 1][col][0] == 'X':
            top -= 1
        while bottom < 15 and board[bottom + 1][col][0] == 'X':
            bottom += 1
        
        v_len = bottom - top + 1
        if v_len >= 2:
            line_id = ('V', col, top, bottom)
            if line_id not in seen_lines:
                seen_lines.add(line_id)
                score += v_len + (6 if v_len == 6 else 0)  # Qwirkle bonus
        
        score += board[row][col][1]
    
    return score


def extract_tile_patches(img_prev, img_next):
    prev_tiles = detect_black_tiles(img_prev)
    next_tiles = detect_black_tiles(img_next)
    
    new_tiles = []
    patches_gray = []
    patches_color = []
    
    patch_size = 300
    cell_size = 150 
    padding = 50
    
    for row in range(16):
        for col in range(16):
            if next_tiles[row][col] == 'X' and prev_tiles[row][col] != 'X':
                new_tiles.append((row, col))
                
                center_y = padding + row * cell_size + cell_size // 2
                center_x = padding + col * cell_size + cell_size // 2
                
                y1 = max(center_y - patch_size // 2, 0)
                y2 = min(center_y + patch_size // 2, img_next.shape[0])
                x1 = max(center_x - patch_size // 2, 0)
                x2 = min(center_x + patch_size // 2, img_next.shape[1])
                
                patch_color = img_next[y1:y2, x1:x2].copy()
                patches_color.append(patch_color)
                
                patch_gray = cv.cvtColor(patch_color, cv.COLOR_BGR2GRAY)
                patch_gray = cv.GaussianBlur(patch_gray, (7, 7), 0)
                patches_gray.append(patch_gray)
    
    return patches_gray, patches_color, new_tiles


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


def evaluate(folder_path, output_folder='results'):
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
    
    templates = load_templates()
    if not templates:
        print("Error: No templates loaded. Please check templates folder path.")
        return
    
    search_pattern = os.path.join(folder_path, '*.jpg')
    all_images = sorted(glob.glob(search_pattern))
    
    games = {}
    for img_path in all_images:
        basename = os.path.basename(img_path)
        try:
            game_num = int(basename.split('_')[0])
        except:
            continue
        
        if game_num not in games:
            games[game_num] = []
        games[game_num].append(img_path)
    
    print(f"Processing {len(games)} games...")
    
    for game_num in sorted(games.keys()):
        first_image = os.path.join(folder_path, f'{game_num}_00.jpg')
        img = extract_board(first_image)
        current_board = initialize_board_with_bonuses(img)
        prev_img = img
        
        for move_num in range(1, 21):
            image_path = os.path.join(folder_path, f'{game_num}_{move_num:02d}.jpg')
            
            if not os.path.exists(image_path):
                continue
            
            img = extract_board(image_path)
            
            tile_matrix = detect_black_tiles(img)
            new_tiles_coords = []
            
            for row in range(16):
                for col in range(16):
                    if tile_matrix[row][col] == 'X' and current_board[row][col][0] != 'X':
                        new_tiles_coords.append((row, col))
                        current_board[row][col] = ('X', current_board[row][col][1])
            
            detected_tiles = []  
            
            if len(new_tiles_coords) > 0:
                patches_gray, patches_color, patches_coords = extract_tile_patches(prev_img, img)
                
                for patch_gray, patch_color, (row, col) in zip(patches_gray, patches_color, patches_coords):
                    shape, match_loc, template = match_shape(patch_gray, templates)
                    color = detect_color(patch_color, template, match_loc)
                    
                    position = f"{row + 1}{chr(ord('A') + col)}"
                    
                    shape_code = shape_to_code.get(shape, '1')
                    color_code = color_to_code.get(color, 'R')
                    
                    detected_tiles.append((position, shape_code, color_code))
            
            calculated_score = calculate_score(current_board, new_tiles_coords)
            
            output_filename = f'{game_num}_{move_num:02d}.txt'
            output_path = os.path.join(output_folder, output_filename)
            
            with open(output_path, 'w') as f:
                for position, shape_code, color_code in detected_tiles:
                    f.write(f"{position} {shape_code}{color_code}\n")
                f.write(f"{calculated_score}\n")
            
            prev_img = img
        
        print(f"Game {game_num} completed.")
    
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
    
    evaluate(input_folder, output_folder)
