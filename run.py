#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AUPPBot Line Follower + Color Maneuver + Ultrasonic + QR Code Detection
- Follows black line using L/M/R ROI detection (unchanged)
- Ultrasonic added: measure distance every loop and PRINT it
- Only trigger color action when an object is detected within ≤ 15 cm
- After color sequence: immediately resume FOLLOW (no search)
- QR Code Detection (NEW): If no red/green detected, scans for QR codes
 * Reverse Left QR: https://qr1.me-qr.com/text/Ot2R1yXg
 * Reverse Right QR: https://qr1.me-qr.com/text/V1uzCDL3
 * Executes 180° turn in specified direction
- Web UI: /, /video_feed, /mask_feed, /status_json (unchanged)


Notes:
- TRIG/ECHO pins are defined below (not in the CONFIG block) to respect your request
 of not changing the bot configuration section.
- If running off the Pi or without RPi.GPIO, the code falls back to a mock reader that
 returns None (no object), so behavior is unchanged.
"""


import os
os.environ["QT_QPA_PLATFORM"] = "offscreen"


import cv2
import time
import numpy as np
import socket
import threading
from pyzbar import pyzbar
from flask import Flask, Response, render_template_string
from auppbot import AUPPBot
# ================= YOLO (NEW) =================
# Requires ultralytics package: pip install ultralytics
try:
   from ultralytics import YOLO
   YOLO_ENABLED = True
   # Load pretrained custom model or COCO (for example purposes)
   # You can replace "yolov8n.pt" with your trained model for red/green boxes.
   yolo_model = YOLO("best.onnx")
   print("✅ YOLO model loaded")
except Exception as e:
   print("⚠️ YOLO disabled:", e)
   YOLO_ENABLED = False
   yolo_model = None




# ================= CONFIG (UNCHANGED) =================
CAM_INDEX = 0
W, H = 640, 480
ROTATE_180 = True
BAND_HEIGHT_FRAC = 0.10


LEFT_PCT, MID_PCT, RIGHT_PCT = 0.25, 0.50, 0.25


LOWER_BLACK = np.array([0, 0, 0], dtype=np.uint8)
UPPER_BLACK = np.array([180, 255, 110], dtype=np.uint8)


GAUSS_KSIZE = (3, 3)
OPEN_KSIZE = (3, 3)
MIN_BLOB_AREA = 800
AREA_MIN_L, AREA_MIN_M, AREA_MIN_R = 1200, 1500, 1200
SIDE_MARGIN = 0.35


PORT = "/dev/ttyUSB0"   # <-- change as needed (/dev/ttyAMA0, /dev/ttyACM0, etc.)
BAUD = 115200
BASE = 14
DELTA = 10


SEARCH_SPIN_SLOW = 6
SEARCH_SPIN_FAST = 12
REVERSE_SPEED = 12
FORWARD_CRAWL = 14
MEMORY_DURATION = 0.5
SCAN_DURATION = 2.0
BACKTRACK_DURATION = 3
AGGRESSIVE_SCAN = 3.0


LEFT_SIGN, RIGHT_SIGN = +1, +1


# Web
ENABLE_WEB_VIEW = True
WEB_PORT = 5000
SHOW_DEBUG = True


# Color detection (HSV)
HSV_GREEN_LOW  = np.array([35, 80, 60],  dtype=np.uint8)
HSV_GREEN_HIGH = np.array([85, 255, 255], dtype=np.uint8)
HSV_RED_LOW1   = np.array([0,  80, 60],  dtype=np.uint8)
HSV_RED_HIGH1  = np.array([10, 255, 255], dtype=np.uint8)
HSV_RED_LOW2   = np.array([170,80, 60],  dtype=np.uint8)
HSV_RED_HIGH2  = np.array([180,255,255], dtype=np.uint8)
COLOR_MIN_AREA = 400  # Lowered from 600 for better detection at 25cm distance


# ======== Color action speeds & timings (UNCHANGED) ========
TURN_SPEED       = 10     # in-place pivot speed
TURN1_DURATION   = 1.0    # first turn
FWD_SPEED        = 13     # forward segment speed
FWD_DURATION     = 0.75   # forward
TURN2_DURATION   = 1.25   # second turn


STOP_DURATION = 0.5       # optional small stop before resuming


# ======== QR Code Detection (NEW) ========
# QR Code URLs (case-insensitive detection):
#   Reverse Left:  https://qr1.me-qr.com/text/Ot2R1yXg
#   Reverse Right: https://qr1.me-qr.com/text/V1uzCDL3
TURN_180_TIME = 2.08       # How long to spin for ~180° turn (reduced from 180° to stay closer to line)
TURN_180_SPEED = 24       # Speed used for the turn
QR_MOVE_EVERY = 5         # Move robot after this many failed scan attempts
QR_MOVE_SPEED = 10        # Speed for adjustment movements (14)
QR_MOVE_TIME = 0.3        # Time to move forward/backward for better QR view


# ================= Ultrasonic (NEW, kept separate from CONFIG) =================
# Uses BCM numbering like your snippet
ULTRASONIC_ENABLED = True
TRIG = 24
ECHO = 23
OBSTACLE_DISTANCE_CM = 20.0  # Detection distance in cm (20cm gives time to stop)


try:
   import RPi.GPIO as GPIO
   _HAS_GPIO = True
except Exception:
   _HAS_GPIO = False
   ULTRASONIC_ENABLED = False




def ultrasonic_setup():
   if not (ULTRASONIC_ENABLED and _HAS_GPIO):
       return
   GPIO.setmode(GPIO.BCM)
   GPIO.setup(TRIG, GPIO.OUT)
   GPIO.setup(ECHO, GPIO.IN)
   GPIO.output(TRIG, False)
   time.sleep(0.1)




def read_distance_cm(timeout=0.04):
   """Return distance in cm (float) or None if no echo/timeout. Non-blocking-ish with timeouts."""
   if not (ULTRASONIC_ENABLED and _HAS_GPIO):
       return None
   # Ensure trigger low
   GPIO.output(TRIG, False)
   time.sleep(0.0002)


   # 10us trigger pulse
   GPIO.output(TRIG, True)
   time.sleep(0.00001)
   GPIO.output(TRIG, False)


   t0 = time.time()
   # Wait for echo to go HIGH
   while GPIO.input(ECHO) == 0:
       if time.time() - t0 > timeout:
           return None
   pulse_start = time.time()


   # Wait for echo to go LOW
   while GPIO.input(ECHO) == 1:
       if time.time() - pulse_start > timeout:
           return None
   pulse_end = time.time()


   pulse_duration = pulse_end - pulse_start
   # distance (cm) = (duration * speed_of_sound_cm_per_s) / 2
   distance = pulse_duration * 34300 / 2.0
   return round(distance, 2)




# ================= QR CODE FUNCTIONS (NEW) =================
def scan_qr(frame):
   """
   Scan the provided frame for QR codes using pyzbar.
   Returns the decoded text (lowercased & stripped) or None.
   """
   try:
       decoded = pyzbar.decode(frame)
       for d in decoded:
           try:
               text = d.data.decode('utf-8').strip().lower()
               if text:
                   print(f"🔎 QR detected: '{text}'")
                   return text
           except Exception as e:
               print(f"⚠️ QR decode inner error: {e}")
               continue
       return None
   except Exception as e:
       print(f"❌ QR scan error: {e}")
       return None




def turn_180(bot, direction):
   """
   Turn the robot ~180 degrees in the requested direction.
   direction: 'left' or 'right'
   Tuning: adjust TURN_180_TIME and TURN_180_SPEED for precise rotation.
   """
   print(f"↩️ Performing 180° turn {direction.upper()}")
   if direction == 'left':
       # left spin: left backward, right forward
       set_tank(bot, -TURN_180_SPEED, TURN_180_SPEED)
       time.sleep(TURN_180_TIME-0.3)
   else:
       # right spin: left forward, right backward
       set_tank(bot, TURN_180_SPEED, -TURN_180_SPEED-0.60)
       time.sleep(TURN_180_TIME-0.60)
   set_tank(bot, 0, 0)
   time.sleep(0.2)
   print("✅ 180° turn complete")




# ================== HTML (UNCHANGED) ==================
HTML_TEMPLATE = """
<!doctype html>
<html><head>
<meta charset="utf-8" />
<title>AUPPBot Debug View</title>
<style>
body{background:#0b0f12;color:#eee;font-family:Arial;margin:0;padding:20px}
.wrap{max-width:1300px;margin:0 auto}
h1{color:#7fffd4}
.grid{display:flex;gap:14px;flex-wrap:wrap}
.card{background:#0f1720;padding:10px 14px;border-radius:8px;margin:4px;display:inline-block}
.small{color:#9aa7b2;font-size:0.9em}
</style></head>
<body>
<div class="wrap">
<h1>🤖 AUPPBot — Line Follower + Color Maneuver</h1>
<div class="grid">
<div><img src="/video_feed" width="640" height="480"></div>
<div><img src="/mask_feed" width="640" height="480"></div>
</div>
<div>
<span class="card">L/M/R: <b id="areas">0/0/0</b></span>
<span class="card">Detect: <b id="detect">---</b></span>
<span class="card">Action: <b id="action">-</b></span>
<span class="card">State: <b id="state">FOLLOW</b></span>
<span class="card">FPS: <b id="fps">0</b></span>
<span class="card">Recovery: <b id="recovery">Idle</b></span>
<span class="card">Color: <b id="color">--</b></span>
</div>
<p class="small">Auto-updates every 0.5s.</p>
</div>
<script>
setInterval(()=>{
fetch('/status_json').then(r=>r.json()).then(d=>{
 document.getElementById('areas').textContent = d.area_l+"/"+d.area_m+"/"+d.area_r;
 document.getElementById('detect').textContent = d.detect;
 document.getElementById('action').textContent = d.action;
 document.getElementById('state').textContent = d.state;
 document.getElementById('fps').textContent = d.fps;
 document.getElementById('recovery').textContent = d.recovery;
 document.getElementById('color').textContent = d.color;
});
},500);
</script></body></html>
"""


# ================= Helpers =================
def clamp99(x): return int(max(-99, min(99, int(x))))


def get_ip_address():
   try:
       s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);s.connect(("8.8.8.8",80))
       ip=s.getsockname()[0];s.close();return ip
   except: return "localhost"


def centered_band_y(h, frac):
   roi_h=int(h*frac); y0=max(0,(h-roi_h)//2); y1=min(h,y0+roi_h); return y0,y1


def biggest_blob(mask, min_area=MIN_BLOB_AREA):
   cnts,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
   if not cnts: return 0,None,None
   c=max(cnts,key=cv2.contourArea); a=cv2.contourArea(c)
   if a<min_area: return 0,None,None
   M=cv2.moments(c)
   if M["m00"]==0: return 0,None,None
   return int(a), int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"])


# ================= Recovery (unchanged behavior) =================
class LineRecovery:
   def __init__(self):
       self.last_seen_dir='M'; self.recovery_start=None; self.recovery_stage=0
       self.scan_dir=1; self.last_areas={'L':0,'M':0,'R':0}
   def update(self,hasL,hasM,hasR,aL,aM,aR):
       if hasL or hasM or hasR:
           self.last_areas={'L':aL,'M':aM,'R':aR}
           if hasM:self.last_seen_dir='M'
           elif hasL and hasR:self.last_seen_dir='L' if aL>aR else 'R'
           elif hasL:self.last_seen_dir='L'
           elif hasR:self.last_seen_dir='R'
           self.recovery_start=None; self.recovery_stage=0
   def get_action(self):
       now=time.time()
       if self.recovery_start is None:
           self.recovery_start=now; self.recovery_stage=1
           print(f"🔍 Recovery start (last={self.last_seen_dir})")
       t=now-self.recovery_start
       if self.recovery_stage==1 and t<MEMORY_DURATION:
           if self.last_seen_dir=='L':return('memL',BASE-DELTA,BASE+DELTA)
           elif self.last_seen_dir=='R':return('memR',BASE+DELTA,BASE-DELTA)
           return('memM',BASE,BASE)
       if self.recovery_stage<=2 and t<MEMORY_DURATION+SCAN_DURATION:
           self.recovery_stage=2; return('scan',self.scan_dir*SEARCH_SPIN_SLOW,-self.scan_dir*SEARCH_SPIN_SLOW)
       if self.recovery_stage<=3 and t<MEMORY_DURATION+SCAN_DURATION+BACKTRACK_DURATION:
           self.recovery_stage=3; return('back',-REVERSE_SPEED,-REVERSE_SPEED)
       if self.recovery_stage<=4 and t<MEMORY_DURATION+SCAN_DURATION+BACKTRACK_DURATION+AGGRESSIVE_SCAN+1:
           self.recovery_stage=4
           if int(t*2)%2==0:self.scan_dir*=-1
           return('agg',self.scan_dir*SEARCH_SPIN_FAST,-self.scan_dir*SEARCH_SPIN_FAST)
       return('crawl',FORWARD_CRAWL,FORWARD_CRAWL)
   def status(self):
       return ["Idle","Memory","Scan","Back","Aggressive","Crawl"][min(self.recovery_stage,5)]


# ================= Robot =================
def set_tank(bot,left,right):
   l=clamp99(LEFT_SIGN*left); r=clamp99(RIGHT_SIGN*right)
   try:
       bot.motor1.speed(l); bot.motor2.speed(l)
       bot.motor3.speed(r); bot.motor4.speed(r)
   except: pass


# ================= Simple states =================
STATE_FOLLOW = "FOLLOW"
STATE_COLOR  = "COLOR_ACTION"


# ================= Web UI =================
app=Flask(__name__)
latest_frame=None; latest_mask=None; frame_lock=threading.Lock()
status_info={"fps":0,"area_l":0,"area_m":0,"area_r":0,"detect":"---","action":"-","recovery":"Idle","color":"--","state":STATE_FOLLOW}


@app.route("/")
def index(): return render_template_string(HTML_TEMPLATE)


def _encode(img):
   ok,buf=cv2.imencode(".jpg",img,[cv2.IMWRITE_JPEG_QUALITY,85])
   return buf.tobytes() if ok else None


@app.route("/video_feed")
def video_feed():
   def gen():
       while True:
           with frame_lock:
               f=latest_frame if latest_frame is not None else np.zeros((H,W,3),np.uint8)
           data=_encode(f); yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"+data+b"\r\n"; time.sleep(0.03)
   return Response(gen(),mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/mask_feed")
def mask_feed():
   def gen():
       while True:
           with frame_lock:
               f=latest_mask if latest_mask is not None else np.zeros((H,W,3),np.uint8)
           data=_encode(f); yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"+data+b"\r\n"; time.sleep(0.03)
   return Response(gen(),mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/status_json")
def status_json(): return status_info


# ================= MAIN =================
def main():
   global latest_frame,latest_mask,status_info


   if ENABLE_WEB_VIEW:
       threading.Thread(target=lambda:app.run(host="0.0.0.0",port=WEB_PORT,debug=False,use_reloader=False,threaded=True),daemon=True).start()
       time.sleep(0.8); print(f"🌐 Web UI: http://{get_ip_address()}:{WEB_PORT}")


   # Ultrasonic init
   ultrasonic_setup()


   # Connect robot
   try:
       bot=AUPPBot(PORT,BAUD,auto_safe=True); print(f"✓ Connected to {PORT}")
   except Exception as e:
       print("⚠️ Dry mode:",e); bot=None


   cap=cv2.VideoCapture(CAM_INDEX)
   if not cap.isOpened(): print("❌ Cannot open camera"); return
   cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
   cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)


   kernel_open=np.ones(OPEN_KSIZE,np.uint8)
   recovery=LineRecovery()
   fps_time=time.time(); fps_counter=0; fps_disp=0; last_print=0


   state = STATE_FOLLOW
   color_name = None           # "red" or "green"
   step_idx = 0
   step_start = 0.0
   searching_line_after_qr = False  # Flag to indicate we need to find line after QR turn
   qr_search_direction = 1  # 1 for clockwise, -1 for counter-clockwise
   qr_line_seen_during_search = False  # Track if we've seen line during QR search
   qr_search_speed = 2  # Ultra-slow search speed for reliable line detection


   print("✅ Line Follower + Color Maneuver + Ultrasonic + QR Detection started.\n")
   try:
       while True:
           ok,frame=cap.read()
           if not ok: print("Frame grab failed"); break
           if ROTATE_180: frame=cv2.rotate(frame,cv2.ROTATE_180)
           frame=cv2.resize(frame,(W,H)); h,w=frame.shape[:2]


           # --- ULTRASONIC: read and PRINT distance ---
           dist_cm = read_distance_cm()
           if dist_cm is not None:
               print(f"📏 Distance: {dist_cm} cm")


           # --- COLOR DETECTION + YOLO (NEW HYBRID) ---
           detected_color = None
           obstacle_detected = False
           qr_code_detected = False
           yolo_detected_object = False
          
           # Only process if obstacle is close AND we're in FOLLOW state
           # Using OBSTACLE_DISTANCE_CM to give robot time to stop before collision
           if (dist_cm is not None) and (dist_cm <= OBSTACLE_DISTANCE_CM) and (state == STATE_FOLLOW):
               print(f"⚠️ Obstacle detected at {dist_cm} cm - STOPPING and analyzing...")
               # STOP IMMEDIATELY when obstacle detected
               set_tank(bot, 0, 0)
               time.sleep(0.3)  # Brief pause to ensure full stop
              
               # Use larger ROI for better detection at 25cm distance
               # Top 70% of frame, center 70% width
               roi = frame[int(h*0.3):h, int(w*0.15):int(w*0.85)]
               obstacle_detected = True
              
               # ---- Try YOLO first ----
               if YOLO_ENABLED:
                   results = yolo_model.predict(roi, imgsz=320, verbose=False)
                   for r in results:              # iterate through images
                       for box in r.boxes:        # iterate through detections
                           cls = int(box.cls[0]) if hasattr(box.cls, "__len__") else int(box.cls)
                           cls_name = r.names[cls]
                           conf = float(box.conf)
                           if conf < 0.5:
                               continue
                          
                           yolo_detected_object = True  # YOLO found something
                           print(f"🔍 YOLO detected: {cls_name} (conf: {conf:.2f})")
                          
                           # If the YOLO label explicitly says red_box or green_box
                           if "greenbox" in cls_name.lower():
                               detected_color = "green"
                               print(f"✅ GREEN BOX identified")
                               break
                           elif "redbox" in cls_name.lower():
                               detected_color = "red"
                               print(f"✅ RED BOX identified")
                               break
                           else:
                               # Optional: check box color if model not trained for these labels
                               x1, y1, x2, y2 = map(int, box.xyxy[0])
                               sub = roi[y1:y2, x1:x2]
                               if sub.size > 0:
                                   mean_bgr = sub.mean(axis=(0, 1))
                                   b, g, r = mean_bgr
                                   if g > 1.4*r and g > 80:
                                       detected_color = "green"
                                       print(f"✅ GREEN BOX identified via color analysis")
                                       break
                                   elif r > 1.4*g and r > 80:
                                       detected_color = "red"
                                       print(f"✅ RED BOX identified via color analysis")
                                       break
                                  
                # ---- If YOLO found nothing, fallback to HSV ----
               if detected_color is None:
                    print("⚠️ YOLO didn't find red/green, trying HSV color detection...")
                    hsv_full = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                    g = cv2.inRange(hsv_full, HSV_GREEN_LOW, HSV_GREEN_HIGH)
                    r1 = cv2.inRange(hsv_full, HSV_RED_LOW1, HSV_RED_HIGH1)
                    r2 = cv2.inRange(hsv_full, HSV_RED_LOW2, HSV_RED_HIGH2)
                    r = cv2.bitwise_or(r1, r2)
                    gA = cv2.countNonZero(g)
                    rA = cv2.countNonZero(r)
                    if gA > COLOR_MIN_AREA:
                        detected_color = "green"
                        print(f"✅ GREEN BOX detected via HSV (area: {gA})")
                    elif rA > COLOR_MIN_AREA:
                        detected_color = "red"
                        print(f"✅ RED BOX detected via HSV (area: {rA})")
               
               # ---- NEW: If no red/green detected but obstacle present, try QR code scanning ----
               # This handles white QR blocks that YOLO won't detect
               # ONLY scan for QR if we haven't detected a color box
               if detected_color is not None:
                   # Color detected - skip QR scanning entirely
                   print(f"✅ Color detected: {detected_color.upper()} - skipping QR scan")
               elif obstacle_detected:
                   if yolo_detected_object:
                       print("⚠️ YOLO detected object but not red/green — attempting QR-code scan.")
                   else:
                       print(f"⚠️ Obstacle at {dist_cm} cm but no color box detected — attempting QR-code scan.")
                   # Stop for 2-3 seconds
                   set_tank(bot, 0, 0)
                   time.sleep(2.5)
                  
                   print("🔎 Starting QR scanning (max 100 attempts)...")
                   scan_attempt = 0
                   max_attempts = 50
                   move_direction = 1  # 1 for forward, -1 for backward (alternates each adjustment)
                   qr_text = None
                  
                   while scan_attempt < max_attempts:
                       ok_qr, qr_frame = cap.read()
                       if not ok_qr or qr_frame is None:
                           time.sleep(0.05)
                           continue
                       if ROTATE_180:
                           qr_frame = cv2.rotate(qr_frame, cv2.ROTATE_180)
                      
                       # Attempt to decode QR
                       qr_text = scan_qr(qr_frame)
                       if qr_text:
                           # Found a QR. Stop scanning loop.
                           print(f"   ✅ QR code found after {scan_attempt + 1} attempts!")
                           break
                      
                       # Increment failed attempt counter
                       scan_attempt += 1
                      
                       # Every QR_MOVE_EVERY failed attempts, move robot slightly
                       if scan_attempt % QR_MOVE_EVERY == 0:
                           if move_direction == 1:
                               print(f"   🔄 Attempt {scan_attempt}: Moving backward slightly for better QR view...")
                               set_tank(bot, -QR_MOVE_SPEED, -QR_MOVE_SPEED)
                               time.sleep(QR_MOVE_TIME)
                               set_tank(bot, 0, 0)
                               move_direction = -1
                           else:
                               print(f"   🔄 Attempt {scan_attempt}: Moving forward slightly for better QR view...")
                               set_tank(bot, QR_MOVE_SPEED, QR_MOVE_SPEED)
                               time.sleep(QR_MOVE_TIME)
                               set_tank(bot, 0, 0)
                               move_direction = 1
                           time.sleep(0.2)
                      
                       # Short delay to avoid busy loop
                       time.sleep(0.05)
                  
                   # Check if we exceeded max attempts without finding a QR code
                   if scan_attempt >= max_attempts and qr_text is None:
                       print(f"⚠️ No QR code found after {max_attempts} attempts. Continuing forward...")
                       # Continue forward - don't set qr_code_detected, just let the robot continue
                       obstacle_detected = False  # Clear obstacle flag to continue line following
                  
                   # Interpret QR text
                   # Reverse Left: https://qr1.me-qr.com/text/Ot2R1yXg
                   # Reverse Right: https://qr1.me-qr.com/text/V1uzCDL3
                   if qr_text and ("ot2r1yxg" in qr_text or "reverse left" in qr_text):
                       print(f"✅ QR command: REVERSE LEFT (detected: '{qr_text}')")
                       turn_180(bot, 'left')
                       qr_code_detected = True
                       searching_line_after_qr = True
                       qr_line_seen_during_search = False  # Reset search tracking
                       qr_search_direction = 1  # Start searching clockwise
                       print("🔍 Starting slow line search after QR turn...")
                   elif qr_text and ("v1uzcdl3" in qr_text or "reverse right" in qr_text):
                       print(f"✅ QR command: REVERSE RIGHT (detected: '{qr_text}')")
                       turn_180(bot, 'right')
                       qr_code_detected = True
                       searching_line_after_qr = True
                       qr_line_seen_during_search = False  # Reset search tracking
                       qr_search_direction = -1  # Start searching counter-clockwise
                       print("🔍 Starting slow line search after QR turn...")
                   else:
                       # Unknown QR content or no QR found -> continue forward
                       if qr_text:
                           print(f"⚠️ QR content not recognized ('{qr_text}'), continuing forward.")
                       # If no QR was found, the code above already set obstacle_detected = False


           # --- LINE DETECTION (centered band) ---
           y0,y1=centered_band_y(h,BAND_HEIGHT_FRAC)
           band=frame[y0:y1,0:w]
           hsv=cv2.cvtColor(band,cv2.COLOR_BGR2HSV)
           mask=cv2.inRange(hsv,LOWER_BLACK,UPPER_BLACK)
           mask=cv2.GaussianBlur(mask,GAUSS_KSIZE,0)
           mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel_open)


           lx1=int(LEFT_PCT*w); mx1=int((LEFT_PCT+MID_PCT)*w)
           mL=mask[:,0:lx1]; aL,_,_=biggest_blob(mL)
           mM=mask[:,lx1:mx1]; aM,_,_=biggest_blob(mM)
           mR=mask[:,mx1:w]; aR,_,_=biggest_blob(mR)
           hasL,hasM,hasR = (aL>=AREA_MIN_L),(aM>=AREA_MIN_M),(aR>=AREA_MIN_R)
           recovery.update(hasL,hasM,hasR,aL,aM,aR)


           motor_action="-"


           # ================= STATE MACHINE =================
           if state == STATE_FOLLOW:
               status_info["state"]=STATE_FOLLOW
               
               # Priority 1: If searching for line after QR turn
               if searching_line_after_qr:
                   if hasL or hasM or hasR:
                       # Line found! Stop and resume normal line following
                       set_tank(bot, 0, 0)
                       time.sleep(0.2)
                       searching_line_after_qr = False
                       qr_code_detected = False
                       qr_line_seen_during_search = False
                       motor_action = "line_found_resuming"
                       print("✅ Black line found! Resuming normal line following.")
                   else:
                       # Keep rotating slowly until we find the line
                       set_tank(bot, qr_search_direction * qr_search_speed, -qr_search_direction * qr_search_speed)
                       motor_action = "rotating_to_find_line"
               
               # Priority 2: Skip color sequence if QR code was detected (180° turn already done)
               elif qr_code_detected:
                   # QR turn already executed, just continue line following
                   motor_action = "qr_turn_complete"
                   qr_code_detected = False  # Reset for next detection
               
               # Priority 3: Color detection
               elif detected_color is not None:
                   color_name = detected_color
                   step_idx = 0
                   step_start = time.time()
                   state = STATE_COLOR
                   motor_action = f"begin_{color_name}"
                   set_tank(bot, 0, 0)
                   print(f"🎨 Detected {color_name.upper()} at ≤15 cm → start color sequence")
               
               # Priority 4: Normal line following
               else:
                   if hasM or hasL or hasR:
                       if hasM:
                           turnR = hasR and (aR > aL*(1+SIDE_MARGIN))
                           turnL = hasL and (aL > aR*(1+SIDE_MARGIN))
                           if turnR: set_tank(bot, BASE+DELTA, BASE-DELTA); motor_action="turn_right"
                           elif turnL: set_tank(bot, BASE-DELTA, BASE+DELTA); motor_action="turn_left"
                           else: set_tank(bot, BASE, BASE); motor_action="forward"
                       else:
                           if hasL and not hasR: set_tank(bot, BASE-DELTA, BASE+DELTA); motor_action="turn_left"
                           elif hasR and not hasL: set_tank(bot, BASE+DELTA, BASE-DELTA); motor_action="turn_right"
                           elif hasL and hasR:
                               if aL > aR*(1+SIDE_MARGIN): set_tank(bot, BASE-DELTA, BASE+DELTA); motor_action="turn_left"
                               elif aR > aL*(1+SIDE_MARGIN): set_tank(bot, BASE+DELTA, BASE-DELTA); motor_action="turn_right"
                               else: set_tank(bot, BASE, BASE); motor_action="forward"
                   else:
                       # If line is lost during NORMAL follow, use recovery.
                       act,l,r = recovery.get_action()
                       set_tank(bot,l,r); motor_action=act


           elif state == STATE_COLOR:
               status_info["state"]=STATE_COLOR
               # RED: right -> forward -> left -> FOLLOW
               # GREEN: left -> forward -> right -> FOLLOW
               elapsed = time.time() - step_start


               if color_name == "red":
                   sequence = [
                       ("stop", 0, 0, 0.5),
                       ("turn_right_gentle", BASE+DELTA, -(BASE+DELTA), 0.5),  # Reduced from 1.0s to 0.5s for gentler turn
                       ("stop", 0, 0 ,0.5),
                       ("forward_2s",   +FWD_SPEED+5,  +FWD_SPEED+5,  FWD_DURATION+0.7),
                       ("stop", 0, 0 ,0.5),
                       ("turn_left_3s", -(BASE+DELTA+2), BASE+DELTA+2, TURN2_DURATION-0.1),
                       ("CRAWL", FORWARD_CRAWL,FORWARD_CRAWL,10),
                   ]
               else:
                   sequence = [
                       ("stop", 0, 0, 0.5),
                       ("turn_left_2s",  -(BASE+DELTA),BASE+DELTA, TURN1_DURATION-0.5),
                       ("stop", 0, 0 ,0.5),
                       ("forward_2s",    +FWD_SPEED+5,  +FWD_SPEED+5,  FWD_DURATION+0.70),
                       ("stop", 0, 0 ,0.5),
                       ("turn_right_3s", BASE+DELTA, -(BASE+DELTA), TURN2_DURATION-0.1),
                       ("CRAWL", FORWARD_CRAWL,FORWARD_CRAWL,10),
                   ]


               if step_idx < len(sequence):
                   name,lsp,rsp,dur = sequence[step_idx]
                   set_tank(bot,lsp, rsp)
                   motor_action = f"{color_name}_{name}"
                   if ((hasL or hasM or hasR) == True) and step_idx + 1 == len(sequence):
                       set_tank(bot,0,0)
                       step_idx += 1
                   elif elapsed >= dur:
                       step_idx += 1
                       step_start = time.time()
               else:
                   # OPTIONAL tiny stop before resuming normal follow
                   set_tank(bot, 0, 0)
                   time.sleep(STOP_DURATION)
                   # Immediately resume FOLLOW (same logic as beginning). No SEARCH stage.
                   state = STATE_FOLLOW
                   color_name = None
                   motor_action = "resume_follow"
                   print("✅ Color sequence done → directly resume FOLLOW")


           # --- Visualization ---
           vis=frame.copy()
           y0,y1=centered_band_y(h,BAND_HEIGHT_FRAC)
           cv2.rectangle(vis,(0,y0),(w,y1),(0,255,255),2)
           cv2.putText(vis,f"State:{status_info['state']}",(10,28),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)
           cv2.putText(vis,f"Action:{motor_action}",(10,56),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,200),2)
           if color_name:
               cv2.putText(vis,f"Color:{color_name}",(10,84),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255) if color_name=="red" else (0,255,0),2)
           mask_full=np.zeros((h,w),np.uint8); mask_full[y0:y1,0:w]=mask
           mask_bgr=cv2.cvtColor(mask_full,cv2.COLOR_GRAY2BGR)
           cv2.line(mask_bgr,(int(LEFT_PCT*w),y0),(int(LEFT_PCT*w),y1),(0,255,255),1)
           cv2.line(mask_bgr,(int((LEFT_PCT+MID_PCT)*w),y0),(int((LEFT_PCT+MID_PCT)*w),y1),(0,255,255),1)
           with frame_lock:
               latest_frame=vis; latest_mask=mask_bgr


           # --- Status ---
           fps_counter+=1; now=time.time()
           if now-fps_time>=1.0: fps_disp=fps_counter; fps_counter=0; fps_time=now
           detect=f"{'L' if hasL else '-'}{'M' if hasM else '-'}{'R' if hasR else '-'}"
           status_info.update({"fps":int(fps_disp),"area_l":int(aL),"area_m":int(aM),"area_r":int(aR),
                               "detect":detect,"action":motor_action,"recovery":recovery.status(),
                               "color":color_name or "--","state":status_info["state"]})
           if SHOW_DEBUG and now-last_print>0.3:
               print(f"[{status_info['state']}] L/M/R={aL:.0f}/{aM:.0f}/{aR:.0f} | Detect={detect} | Color={color_name or '-'} | Act={motor_action}")
               last_print=now


   except KeyboardInterrupt:
       print("\n⚠️ Interrupted by user.")
   finally:
       try:set_tank(bot,0,0)
       except:pass
       try:bot.stop_all()
       except:pass
       try:bot.close()
       except:pass
       try:
           if ULTRASONIC_ENABLED and _HAS_GPIO:
               GPIO.cleanup()
       except: pass
       cap.release()
       print("✅ Cleanup complete")


if __name__=="__main__":
   main()



