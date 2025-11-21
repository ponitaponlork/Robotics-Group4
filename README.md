# Robotics-Group4
# AUPPBot Line Follower with Object Detection and QR Code Support
An integrated robotic control system for the AUPPBot platform that combines line following, ultrasonic obstacle detection, color-based object recognition (using YOLO and HSV fallback), and QR code command execution.

## Features

### Core Functionality

- **Line Following**: Follows black lines using Left/Middle/Right ROI (Region of Interest) detection
- **Ultrasonic Obstacle Detection**: Continuously monitors distance and stops when obstacles are detected within 20cm
- **Color-Based Object Recognition**: 
  - Primary: YOLO model detection for red/green boxes (`best.onnx`)
  - Fallback: HSV color space detection for reliable color identification
- **QR Code Command Execution**: Scans and executes commands from QR codes when no color objects are detected
- **Web-Based Monitoring UI**: Real-time video feed, mask visualization, and status monitoring via Flask web server

### State Machine

The robot operates in two main states:
- **FOLLOW**: Normal line following mode
- **COLOR_ACTION**: Executing color-based maneuver sequence

## Hardware Requirements

- **Robot Platform**: AUPPBot compatible robot
- **Camera**: USB camera (default index 0)
- **Ultrasonic Sensor**: HC-SR04 or compatible
  - Trigger Pin: GPIO 24 (BCM)
  - Echo Pin: GPIO 23 (BCM)
- **Raspberry Pi** (or compatible Linux system with GPIO support)

## Software Dependencies

Install required Python packages:

```bash
pip install opencv-python numpy flask pyzbar ultralytics
```

For Raspberry Pi GPIO support:
```bash
pip install RPi.GPIO
```

### Required Files

- `best.onnx`: YOLO model file for object detection (must be in the same directory as `last.py`)
- `auppbot` module: AUPPBot Python library

## Configuration

### Camera Settings
```python
CAM_INDEX = 0          # Camera device index
W, H = 640, 480        # Frame resolution
ROTATE_180 = True      # Rotate camera feed 180°
BAND_HEIGHT_FRAC = 0.10  # Line detection band height (10% of frame)
```

### Line Detection Parameters
```python
LEFT_PCT = 0.25        # Left ROI width percentage
MID_PCT = 0.50         # Middle ROI width percentage
RIGHT_PCT = 0.25       # Right ROI width percentage
AREA_MIN_L = 1200      # Minimum blob area for left detection
AREA_MIN_M = 1500      # Minimum blob area for middle detection
AREA_MIN_R = 1200      # Minimum blob area for right detection
```

### Motor Control
```python
PORT = "/dev/ttyUSB0"  # Serial port (adjust as needed)
BAUD = 115200          # Baud rate
BASE = 14              # Forward cruise speed
DELTA = 10             # Steering differential
```

### Ultrasonic Sensor
```python
TRIG = 24              # GPIO trigger pin (BCM)
ECHO = 23              # GPIO echo pin (BCM)
OBSTACLE_DISTANCE_CM = 20.0  # Detection threshold (cm)
```

### Color Detection
- **YOLO Model**: `best.onnx` (must be present)
- **HSV Thresholds**: Configured for red and green detection
- **Minimum Area**: 400 pixels for color detection

### QR Code Commands

The system recognizes two QR code commands:

1. **Reverse Left**: `https://qr1.me-qr.com/text/Ot2R1yXg`
   - Executes 180° left turn
   - Searches for line after turn

2. **Reverse Right**: `https://qr1.me-qr.com/text/V1uzCDL3`
   - Executes 180° right turn
   - Searches for line after turn

## Usage

### Basic Execution

```bash
python3 last.py
```

### Web UI Access

Once running, access the web interface at:
```
http://<robot-ip>:5000
```

The web UI provides:
- Live video feed (`/video_feed`)
- Line detection mask visualization (`/mask_feed`)
- Real-time status JSON (`/status_json`)
- Dashboard with L/M/R areas, detection status, current action, FPS, recovery state, and detected color

### Disabling Web UI

Set `ENABLE_WEB_VIEW = False` in the configuration section.

## How It Works

### Line Following Algorithm

1. **Frame Capture**: Captures frame from camera and rotates if needed
2. **ROI Extraction**: Extracts a horizontal band (10% of frame height) centered vertically
3. **Color Masking**: Converts to HSV and creates mask for black line detection
4. **Blob Detection**: Finds largest contours in Left, Middle, and Right regions
5. **Motor Control**: Adjusts motor speeds based on detected line position:
   - Middle detected: Forward
   - Left detected: Turn left
   - Right detected: Turn right
   - No line: Recovery mode

### Obstacle Detection Flow

1. **Distance Monitoring**: Ultrasonic sensor continuously measures distance
2. **Obstacle Detection**: When distance ≤ 20cm:
   - Robot stops immediately
   - Analyzes obstacle using camera
3. **Object Recognition**:
   - **First**: Attempts YOLO detection for red/green boxes
   - **Second**: Falls back to HSV color detection
   - **Third**: If no color detected, scans for QR codes
4. **Action Execution**:
   - **Red Box**: Executes right-turn maneuver sequence
   - **Green Box**: Executes left-turn maneuver sequence
   - **QR Code**: Executes 180° turn based on QR command
   - **Unknown**: Continues forward after timeout

### Color Maneuver Sequences

**Red Box Sequence**:
1. Stop (0.5s)
2. Turn right gently (0.5s)
3. Stop (0.5s)
4. Forward (1.45s)
5. Stop (0.5s)
6. Turn left (1.15s)
7. Crawl forward until line detected

**Green Box Sequence**:
1. Stop (0.5s)
2. Turn left (0.5s)
3. Stop (0.5s)
4. Forward (1.45s)
5. Stop (0.5s)
6. Turn right (1.15s)
7. Crawl forward until line detected

### QR Code Scanning

When an obstacle is detected but no color is identified:
1. Robot stops and waits 2.5 seconds for stabilization
2. Attempts QR code scanning (up to 50 attempts)
3. Every 5 failed attempts, robot adjusts position slightly
4. On successful scan:
   - Parses QR content
   - Executes corresponding 180° turn
   - Searches for line in appropriate direction
5. If no QR found after 50 attempts, continues forward

### Line Recovery System

When the line is lost, the robot enters a multi-stage recovery:

1. **Memory Stage** (0.5s): Continues in last known direction
2. **Scan Stage** (2.0s): Rotates to search for line
3. **Backtrack Stage** (3.0s): Reverses to find line
4. **Aggressive Scan** (3.0s+): Fast rotation search
5. **Crawl**: Slow forward movement

## Troubleshooting

### Camera Issues
- **Cannot open camera**: Check `CAM_INDEX` value and camera permissions
- **No video feed**: Ensure camera is connected and not used by another process

### Ultrasonic Sensor Issues
- **No distance readings**: 
  - Check GPIO pin connections (TRIG=24, ECHO=23)
  - Verify `RPi.GPIO` is installed
  - System will gracefully degrade if GPIO unavailable

### YOLO Model Issues
- **Model not loading**: Ensure `best.onnx` is in the same directory
- **No detections**: System falls back to HSV color detection automatically

### Motor Control Issues
- **Robot not responding**: Check serial port (`/dev/ttyUSB0`, `/dev/ttyAMA0`, etc.)
- **Wrong direction**: Adjust `LEFT_SIGN` and `RIGHT_SIGN` values

### QR Code Detection Issues
- **QR not detected**: 
  - Ensure good lighting
  - QR code should be clearly visible in camera frame
  - Robot will adjust position automatically during scanning
- **Unknown QR command**: Only specific QR URLs are recognized

## Performance Tuning

### Line Detection Sensitivity
- Adjust `AREA_MIN_L`, `AREA_MIN_M`, `AREA_MIN_R` for different line thicknesses
- Modify `BAND_HEIGHT_FRAC` to change detection band height
- Tune `SIDE_MARGIN` for turn sensitivity

### Motor Speeds
- `BASE`: Forward speed (default: 14)
- `DELTA`: Turn differential (default: 10)
- Adjust based on robot characteristics and track conditions

### Obstacle Detection
- `OBSTACLE_DISTANCE_CM`: Detection threshold (default: 20cm)
- Increase for earlier detection, decrease for later detection

### QR Code Scanning
- `QR_MOVE_EVERY`: Attempts before position adjustment (default: 5)
- `QR_MOVE_SPEED`: Adjustment movement speed (default: 10)
- `QR_MOVE_TIME`: Duration of adjustment movement (default: 0.3s)

## Safety Features

- **Immediate Stop**: Robot stops immediately when obstacle detected
- **Graceful Degradation**: System continues operating if optional components fail
- **Cleanup**: Proper GPIO and resource cleanup on exit (Ctrl+C)
- **Timeout Protection**: All sensor operations have timeout protection

## Debugging

Enable debug output by setting `SHOW_DEBUG = True` (default: enabled).

Debug output includes:
- Current state
- L/M/R detection areas
- Detection status (L/M/R indicators)
- Current motor action
- Detected color
- Ultrasonic distance readings

## Notes

- The system is designed to run continuously until interrupted (Ctrl+C)
- Web UI runs in a separate thread and doesn't block main control loop
- If running without Raspberry Pi GPIO, ultrasonic sensor gracefully disables
- Camera feed is rotated 180° by default (adjust `ROTATE_180` if needed)
- QR code detection is case-insensitive and searches for URL fragments

## License

This code is provided as-is for educational and research purposes.

## Author Notes

- TRIG/ECHO pins are defined separately from main CONFIG block
- System falls back to mock ultrasonic reader if GPIO unavailable
- Color detection uses hybrid YOLO + HSV approach for reliability
- QR code scanning includes automatic position adjustment for better detection
