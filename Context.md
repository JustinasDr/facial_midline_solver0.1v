# Facial Midline Solver for QC Team

## 1\. Overview

A Python application that automatically detects facial landmarks using MediaPipe, openCV, estimates the facial midline, and rotates facial photographs so that the facial midline is vertically aligned.

**GUI IMPLEMENTATION**
Using CustomTkinter interface user chooses a picture in variuos image formats such as jpg, jpeg, png and other.

### 1.0 Programming Language

* Python 3.12+

### 1.1 Technology Stack

* OpenCV(`cv2`)
* MediaPipe
* CustomTkinter
* Numpy

When writing the MediaPipe Python script, use only the modern mp.tasks API.
Use MediaPipe Tasks Vision equivalents for face landmarks
Do not use the legacy mp.solutions API anywhere in the script.
Follow this style:

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

### 1.2 Python script goals

1. Load facial photograph from user input through GUI.
2. MediaPipe Detect 468 facial landmarks.
3. Extract central facial landmarks.
4. Estimate facial midline.
5. Calculate head roll angle.
6. Rotate image.
7. Validate alignment.
8. Give output of aligned image.

### 1.3 GUI goals

1. Allow the user to select an input image.
2. Process the image through python script.
3. Display the processed result.
4. Allow the user to choose an output directory.
5. Save the processed image.

\---

# User workflow

### Step 1

User opens the application.

### Step 2

User clicks

> Upload Image

A file picker opens.

Supported formats:

* JPG
* JPEG
* PNG
* BMP

## Step 3

The selected image is displayed inside the application.

\---

## Step 4

The user clicks

> Process Image

The application performs image processing.

Processing may include:

1. Load facial photograph
2. Detect 468 facial landmarks
3. Extract central facial landmarks
4. Estimate facial midline
5. Calculate head roll angle
6. Rotate image
7. Validate alignment
8. Draw an opencv lines marking the averaged midline for the face.
9. The ouput image should have a straight midline, midline landmarks, also countour of the face. These should be sized accordingly by the picture to have aesthetic look.
10. For landmarks colors is neon green and for the midline is navy blue.

\---

## Step 5

The processed image is shown in a preview area.

\---

## Step 6

The user clicks

> Save Output

A directory picker opens.

The user chooses an output folder.

The processed image is saved there.

Example filename:
output.png
or
image\_processed.png

# GUI Layout

```
+--------------------------------------------------+
|                Image Processor                   |
+--------------------------------------------------+

\[ Upload Image ]

+-------------------+
|                   |
|   Original Image  |
|                   |
+-------------------+

        ↓

\[ Process Image ]

+-------------------+
|                   |
| Processed Image   |
|                   |
+-------------------+

\[ Save Output ]

Status:
Image loaded.
```

\---

# Functional Requirements

## Image Loading

* User can upload one image.
* Validate file type.
* Show error if loading fails.

\---

## Image Processing

The processing pipeline should be isolated from the GUI.

Example:

Input Image

↓

MediaPipe

↓

OpenCV Processing

↓

Output Image

\---

## Saving

User selects output directory.

Application saves

* PNG

or

* JPG

Display confirmation after saving.

\---

# Suggested Project Structure

```
project/

│
├── main.py
├── gui.py
├── image\_processor.py
├── file\_manager.py
├── config.py
│
├── assets/
│
├── output/
│
├── models/
│
├── README.md
│
└── requirements.txt
```

\---

# Module Responsibilities

## main.py

Starts the application.

\---

## gui.py

Responsible for

* buttons
* image preview
* dialogs
* status messages

\---

## image\_processor.py

Contains all MediaPipe and OpenCV logic.

Functions should not depend on Tkinter.

\---

## file\_manager.py

Responsible for

* opening file dialog
* selecting output directory
* saving images

\---

# Processing Pipeline

```
Upload Image
      │
      ▼
Read Image (OpenCV)
      │
      ▼
MediaPipe Processing
      │
      ▼
OpenCV Drawing
      │
      ▼
Processed Image
      │
      ▼
Display Preview
      │
      ▼
Save Image
```

\---

# Error Handling

The application should gracefully handle:

* invalid file format
* missing file
* unreadable image
* MediaPipe processing failure
* save failure
* permission denied
* cancelled dialogs

\---

# Future Features

Possible future improvements:

* Batch image processing
* Drag-and-drop image upload
* Progress bar
* Dark mode
* Export processing settings
* Undo processing
* Zoom and pan image preview

\---

# Coding Guidelines

* Use type hints.
* Follow PEP 8.
* Keep GUI logic separate from image processing.
* Use classes where appropriate.
* Avoid global variables.
* Write reusable functions.

\---

# Dependencies

```
opencv-python
mediapipe
numpy
Pillow
```

\---

# Success Criteria

The project is complete when a user can:

* Launch the application.
* Upload an image.
* View the original image.
* Process the image.
* View the processed result.
* Choose an output directory.
* Save the processed image successfully.

