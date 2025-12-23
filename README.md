# Qwirkle CV Scorer

A computer vision-based system for automatically analyzing Qwirkle board game images, detecting game pieces, validating moves, and calculating scores using OpenCV and Python.

## About Qwirkle

Qwirkle is a tile-based game where players score points by creating lines of tiles that share either the same color or the same shape. Each line must contain tiles that are all different in the attribute not being matched.

## Overview

This project implements an automated evaluation system for the Qwirkle board game. Using computer vision techniques, it processes images of game boards to:

- **Detect and extract the game board** from images
- **Identify individual pieces** by shape and color
- **Validate moves** according to Qwirkle rules
- **Calculate scores** for each move
- **Handle bonus scenarios** with extended validation

The system uses template matching, contour detection, and color analysis to recognize six different shapes (circle, square, diamond, four-star, eight-star, clover) in six colors (red, orange, yellow, green, blue, purple).

## Features & Technical Details

### Computer Vision Pipeline

1. **Image Preprocessing**
   - Grayscale conversion
   - Gaussian blur for noise reduction
   - Adaptive thresholding

2. **Board Detection**
   - Automatic detection with perspective correction
   - Contour detection
   - Corner point identification
   - Perspective transformation

3. **Grid Extraction**
   - Cell segmentation
   - Individual tile extraction

4. **Piece Recognition**
   - Robust recognition using template matching for shapes
   - HSV color space analysis
   - High-accuracy color classification using predefined ranges
   - Supports six shapes and six colors

5. **Validation & Scoring**
   - Rule-based move validation ensuring legal moves
   - Line detection (rows/columns)
   - Score calculation per official Qwirkle rules

For in-depth details regarding the methodology, please refer to `documentation.pdf`.



## Project Structure

```
.
├── evaluate.py                 # Main evaluation script
├── evaluate_bonus.py           # Bonus scenarios evaluation
├── evaluate.ipynb              # Interactive notebook (main)
├── evaluate_bonus.ipynb        # Interactive notebook (bonus)
├── requirements.txt            # Python dependencies
├── README.md                   
├── documentation.pdf           # Detailed project documentation
├── templates/                  # Shape templates for matching
│   ├── circle.jpg
│   ├── square.jpg
│   ├── diamond.jpg
│   ├── four-star.jpg
│   ├── eight-star.jpg
│   └── clover.jpg
├── test/                       # Test images
│   └── bonus/                  # Bonus game test images
└── results/                    # Output results (generated)
```

## Getting Started

### Prerequisites

- Python 3.x
- pip package manager

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/qwirkle-cv-scorer.git
cd qwirkle-cv-scorer
```

2. Create and activate a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Main Game Evaluation

Evaluate standard Qwirkle game moves:

```bash
python evaluate.py <input_folder> <output_folder>
```

**Arguments:**
- `<input_folder>`: Path to folder containing game images (.jpg files)
- `<output_folder>`: Path where result .txt files will be saved


**Output Format:**
- Generated files: `<game>_<move>.txt` (e.g., `1_01.txt`, `2_15.txt`)
- Each file contains: position (Row/Col), piece type (Shape/Color), and calculated score

### Bonus Evaluation

Evaluate bonus scenarios with extended validation:

```bash
python evaluate_bonus.py <input_folder> <output_folder>
```


