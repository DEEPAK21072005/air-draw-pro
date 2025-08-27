# air_draw_pro_stable.py
import cv2
import numpy as np
import mediapipe as mp
import time
import os

# -------------------
# Settings
# -------------------
CAM_W, CAM_H = 1280, 720
MIN_DETECTION_CONF = 0.75
MIN_TRACKING_CONF = 0.75

BRUSH_COLOR = (0, 255, 0)     # Green (BGR)
BRUSH_RADIUS = 6
ERASER_RADIUS = 50

SMOOTHING_ALPHA = 0.25        # lower = smoother, higher = more responsive

# Stable frame thresholds
DRAW_FRAMES_REQUIRED = 3
ERASE_FRAMES_REQUIRED = 4
CLEAR_FRAMES_REQUIRED = 15
CLEAR_COOLDOWN = 1.2          # seconds

# -------------------
# Init
# -------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=MIN_DETECTION_CONF,
    min_tracking_confidence=MIN_TRACKING_CONF
)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

WIN_NAME = "Air Drawing Pro"
cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
try:
    cv2.setWindowProperty(WIN_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    is_fullscreen = True
except Exception:
    is_fullscreen = False
    cv2.setWindowProperty(WIN_NAME, cv2.WND_PROP_FULLSCREEN, 0)

canvas = None

# smoothing / state
prev_x = prev_y = 0.0
last_draw_point = None

draw_count = erase_count = clear_count = 0
last_clear_time = 0
mode = "Idle"
pTime = time.time()

# Utility: check if finger is up
def finger_is_up(landmarks, tip, pip):
    return landmarks[tip].y < landmarks[pip].y

# -------------------
# Main Loop
# -------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    if canvas is None:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    gesture = None

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]

        # detect fingers
        idx_up = finger_is_up(hand.landmark, 8, 6)
        mid_up = finger_is_up(hand.landmark, 12, 10)
        ring_up = finger_is_up(hand.landmark, 16, 14)
        pinky_up = finger_is_up(hand.landmark, 20, 18)

        # index tip
        raw_x = int(hand.landmark[8].x * w)
        raw_y = int(hand.landmark[8].y * h)

        # exponential smoothing
        prev_x = prev_x * (1 - SMOOTHING_ALPHA) + raw_x * SMOOTHING_ALPHA
        prev_y = prev_y * (1 - SMOOTHING_ALPHA) + raw_y * SMOOTHING_ALPHA
        cx, cy = int(prev_x), int(prev_y)

        total_fingers = sum([idx_up, mid_up, ring_up, pinky_up])

        # Gesture stability logic
        if idx_up and total_fingers == 1:
            draw_count += 1
            erase_count = clear_count = 0
        elif idx_up and mid_up and total_fingers == 2:
            erase_count += 1
            draw_count = clear_count = 0
        elif total_fingers >= 4:
            clear_count += 1
            draw_count = erase_count = 0
        else:
            draw_count = erase_count = clear_count = 0
            last_draw_point = None
            mode = "Idle"

        # Confirmed gestures
        if draw_count >= DRAW_FRAMES_REQUIRED:
            mode = "Drawing"
            if last_draw_point is None:
                last_draw_point = (cx, cy)
            else:
                cv2.line(canvas, last_draw_point, (cx, cy), BRUSH_COLOR, BRUSH_RADIUS, cv2.LINE_AA)
                last_draw_point = (cx, cy)

        elif erase_count >= ERASE_FRAMES_REQUIRED:
            mode = "Erasing"
            cv2.circle(canvas, (cx, cy), ERASER_RADIUS, (0, 0, 0), -1)
            last_draw_point = None

        elif clear_count >= CLEAR_FRAMES_REQUIRED and (time.time() - last_clear_time) > CLEAR_COOLDOWN:
            mode = "Clearing"
            canvas[:] = 0
            last_clear_time = time.time()
            draw_count = erase_count = clear_count = 0
            last_draw_point = None

        # Hand landmarks (debug)
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS,
                               mp_draw.DrawingSpec(color=(100,100,100), thickness=1, circle_radius=2),
                               mp_draw.DrawingSpec(color=(200,200,200), thickness=1))

        # Cursor
        cv2.circle(frame, (cx, cy), 8, BRUSH_COLOR, cv2.FILLED)

    else:
        last_draw_point = None

    # Overlay canvas on top of frame
    gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray_canvas, 10, 255, cv2.THRESH_BINARY)
    mask_inv = cv2.bitwise_not(mask)

    frame_bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
    canvas_fg = cv2.bitwise_and(canvas, canvas, mask=mask)
    out = cv2.add(frame_bg, canvas_fg)

    # HUD
    hud = out.copy()
    cv2.rectangle(hud, (8, 8), (390, 110), (0, 0, 0), -1)
    out = cv2.addWeighted(hud, 0.5, out, 0.5, 0)

    cv2.putText(out, f"Mode: {mode}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
    cv2.putText(out, "INDEX=Draw | INDEX+MIDDLE=Erase | OpenPalm=Clear", (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)

    # FPS
    cTime = time.time()
    fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
    pTime = cTime
    cv2.putText(out, f"FPS: {int(fps)}", (280, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180,180,180), 2)

    cv2.imshow(WIN_NAME, out)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break
    elif key == ord('c'):
        canvas[:] = 0
    elif key == ord('s'):
        fname = f"air_draw_{int(time.time())}.png"
        cv2.imwrite(fname, out)
        print(f"[Saved] {fname} in {os.getcwd()}")
    elif key == ord('f'):
        is_fullscreen = not is_fullscreen
        cv2.setWindowProperty(WIN_NAME, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN if is_fullscreen else 0)

cap.release()
cv2.destroyAllWindows()
