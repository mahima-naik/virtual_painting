"""
air_sketch_recognizer_extended.py

Requirements:
 - Python 3.8+
 - MediaPipe
 - OpenCV
 - numpy

Run: python air_sketch_recognizer_extended.py

Controls:
 - Draw: point index finger (index up, middle down) and move in the air
 - Finish stroke: make a fist (all fingers down) or stop drawing briefly
 - Clear canvas: press 'c'
 - Quit: press 'q'
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import math

# --------- Configuration ----------
CANVAS_W = 640
CANVAS_H = 480
DRAW_COLOR = (255, 0, 255)
DRAW_THICK = 6
RECOGNITION_TIMEOUT = 1.0   # seconds of no movement => finalize stroke
MIN_STROKE_LEN = 18
# ---------------------------------

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# ---------- Helpers ----------
def fingers_up(hand_landmarks):
    """Return booleans [thumb, index, middle, ring, pinky] for whether finger is up."""
    lm = hand_landmarks.landmark
    fingers = []
    # Thumb heuristic (works in many webcam orientations, might need adjustments)
    fingers.append(lm[4].x < lm[3].x)
    fingers.append(lm[8].y < lm[6].y)   # index
    fingers.append(lm[12].y < lm[10].y) # middle
    fingers.append(lm[16].y < lm[14].y) # ring
    fingers.append(lm[20].y < lm[18].y) # pinky
    return fingers

def stroke_to_image(points, size=(256, 256), pad=20):
    """Rasterize stroke points (canvas coords) into a binary image of given size."""
    img = np.zeros(size, dtype=np.uint8)
    if len(points) < 2:
        return img
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    w = maxx - minx + 1
    h = maxy - miny + 1
    if w == 0 or h == 0:
        return img
    scale = min((size[1] - 2*pad) / w, (size[0] - 2*pad) / h)
    pts = []
    for x,y in points:
        nx = int((x - minx) * scale + pad)
        ny = int((y - miny) * scale + pad)
        pts.append((nx, ny))
    for i in range(1, len(pts)):
        cv2.line(img, pts[i-1], pts[i], 255, thickness=8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
    return img

# Heart template moments
def make_heart_template(size=(256,256)):
    img = np.zeros(size, dtype=np.uint8)
    w,h = size
    cx = w//2
    cy = h//3
    r = min(w,h)//6
    cv2.circle(img, (cx - r, cy), r, 255, -1)
    cv2.circle(img, (cx + r, cy), r, 255, -1)
    pts = np.array([[cx - 2*r, cy],[cx + 2*r, cy],[cx, cy + 3*r]], np.int32)
    cv2.fillPoly(img, [pts], 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9,9))
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
    return img

def hu_moments_of(img):
    img2 = img.copy()
    cnts,_ = cv2.findContours(img2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    m = cv2.moments(c)
    if m['m00'] == 0:
        return None
    hu = cv2.HuMoments(m).flatten()
    for i in range(len(hu)):
        hu[i] = -1 * np.sign(hu[i]) * math.log10(abs(hu[i]) + 1e-12)
    return hu

HEART_TEMPLATE = make_heart_template()
HEART_HU = hu_moments_of(HEART_TEMPLATE)

# ---------- Recognition ----------
def recognize_shape(points):
    """Recognize shape from stroke points. Returns (label, params)."""
    if len(points) < 5:
        return "too_short", None
    img = stroke_to_image(points, size=(256,256))
    contours, _ = cv2.findContours(img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return "unknown", None
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    perim = cv2.arcLength(c, True)
    if perim == 0:
        return "unknown", None
    circularity = 4 * math.pi * area / (perim * perim)

    # circle-ish
    if circularity > 0.68 and area > 150:
        return "circle", {"contour": c}

    # polygon approx
    approx = cv2.approxPolyDP(c, 0.03 * perim, True)
    ver = len(approx)
    if ver == 3:
        return "triangle", {"approx": approx, "contour": c}
    if ver == 4:
        x,y,w,h = cv2.boundingRect(approx)
        ar = float(w)/h if h>0 else 0
        if 0.75 <= ar <= 1.33:
            return "square", {"approx": approx, "contour": c}
        else:
            return "rectangle", {"approx": approx, "contour": c}
    #if 5 <= ver <= 8:
        #names = {5: "pentagon", 6: "hexagon", 7: "heptagon", 8: "octagon"}
        #return names.get(ver, "polygon"), {"approx": approx, "contour": c}
    # star detection heuristic: approx ~10 vertices and contour has concave points
    #if ver >= 9 and ver <= 12:
        #return "star", {"approx": approx, "contour": c}

    # heart by Hu moments
    hu = hu_moments_of(img)
    if hu is not None and HEART_HU is not None:
        dist = np.linalg.norm(hu - HEART_HU)
        if dist < 5.5:
            return "heart", {"contour": c}

    # ellipse detection
    if len(c) >= 5:
        try:
            ellipse = cv2.fitEllipse(c)
            (x,y),(MA,ma),angle = ellipse
            ratio = min(MA,ma) / max(MA,ma)
            if 0.45 < ratio < 0.9:
                return "ellipse", {"ellipse": ellipse}
        except Exception:
            pass

    # axes / graph detection (two long nearly perpendicular lines)
    edges = cv2.Canny(img, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=40, minLineLength=40, maxLineGap=25)
    if lines is not None:
        lines = lines[:,0,:]
        longs = sorted(lines, key=lambda l: math.hypot(l[2]-l[0], l[3]-l[1]), reverse=True)[:6]
        angles = []
        for l in longs:
            dx = l[2]-l[0]; dy = l[3]-l[1]
            angles.append(math.degrees(math.atan2(dy, dx)))
        for i in range(len(angles)):
            for j in range(i+1,len(angles)):
                diff = abs(((angles[i]-angles[j])+180)%180 - 90)
                if diff < 18:
                    return "axes", {"lines": (longs[i], longs[j])}

    # parabola detection: tall convex curve with smooth contour
    x,y,w,h = cv2.boundingRect(c)
    if h > w * 1.25 and cv2.isContourConvex(c):
        return "parabola", {"bbox": (x,y,w,h)}

    # sine wave detection: look at x-projection peaks
    proj = np.sum(img, axis=0)
    # smooth projection
    from scipy.signal import find_peaks
    try:
        peaks, _ = find_peaks(proj, distance=6, height=5)
        if len(peaks) >= 3:
            return "sine_wave", {"bbox": (x,y,w,h), "peaks": peaks}
    except Exception:
        # if scipy not present (optional), fallback to simple peak count
        peaks = []
        for i in range(1,len(proj)-1):
            if proj[i] > proj[i-1] and proj[i] > proj[i+1] and proj[i] > 2:
                peaks.append(i)
        if len(peaks) >= 3:
            return "sine_wave", {"bbox": (x,y,w,h), "peaks": peaks}

    return "doodle", {"contour": c}

# ---------- Neat drawing functions ----------
def draw_neat(shape_name, params, canvas):
    h, w = canvas.shape[:2]
    cx, cy = w//2, h//2
    if shape_name == "circle":
        if params and "contour" in params:
            x,y,ww,hh = cv2.boundingRect(params["contour"])
            r = int(max(ww, hh) * 0.5)
            center = (x + ww//2, y + hh//2)
            cv2.circle(canvas, center, r, DRAW_COLOR, thickness=4)
        else:
            cv2.circle(canvas, (cx, cy), min(w,h)//4, DRAW_COLOR, thickness=4)

    elif shape_name in ("rectangle","square"):
        if params and "approx" in params:
            x = cx - w//6; y = cy - h//8
            cv2.rectangle(canvas, (x,y), (x + w//3, y + h//4), DRAW_COLOR, 4)
        else:
            cv2.rectangle(canvas, (cx-100, cy-60), (cx+100, cy+60), DRAW_COLOR, 4)

    elif shape_name == "triangle":
        size = min(w,h)//3
        pts = np.array([(cx, cy - size//2),(cx - size//2, cy + size//3),(cx + size//2, cy + size//3)], np.int32)
        cv2.polylines(canvas, [pts], True, DRAW_COLOR, 4)

    elif shape_name == "pentagon":
        size = min(w,h)//3
        pts = np.array([
            (cx, cy - size//2),
            (cx - size//2, cy - size//8),
            (cx - size//4, cy + size//2),
            (cx + size//4, cy + size//2),
            (cx + size//2, cy - size//8),
        ], np.int32)
        cv2.polylines(canvas, [pts], True, DRAW_COLOR, 3)

    elif shape_name == "hexagon":
        size = min(w,h)//3
        pts = np.array([
            (cx - size//2, cy),
            (cx - size//4, cy - size//2),
            (cx + size//4, cy - size//2),
            (cx + size//2, cy),
            (cx + size//4, cy + size//2),
            (cx - size//4, cy + size//2),
        ], np.int32)
        cv2.polylines(canvas, [pts], True, DRAW_COLOR, 3)

    elif shape_name == "star":
        size = min(w,h)//3
        pts = []
        for i in range(10):
            ang = i * math.pi / 5.0
            r = size if i % 2 == 0 else size//2
            x = int(cx + r * math.cos(ang - math.pi/2))
            y = int(cy + r * math.sin(ang - math.pi/2))
            pts.append((x,y))
        cv2.polylines(canvas, [np.array(pts, np.int32)], True, DRAW_COLOR, 3)

    elif shape_name == "ellipse":
        if params and "ellipse" in params:
            (x,y),(MA,ma),angle = params["ellipse"]
            center = (int(x), int(y))
            axes = (int(MA/2), int(ma/2))
            cv2.ellipse(canvas, center, axes, angle, 0, 360, DRAW_COLOR, 3)
        else:
            cv2.ellipse(canvas, (cx,cy), (120,80), 0, 0, 360, DRAW_COLOR, 3)

    elif shape_name == "parabola":
        pts = []
        for x2 in range(-160,161,4):
            y2 = int(0.005*(x2**2))
            pts.append((cx + x2, cy + y2 - 40))
        for i in range(1,len(pts)):
            cv2.line(canvas, pts[i-1], pts[i], DRAW_COLOR, 2)

    elif shape_name == "sine_wave":
        pts = []
        for x2 in range(-220,221,4):
            y2 = int(40*math.sin(x2/30.0))
            pts.append((cx + x2, cy + y2))
        for i in range(1,len(pts)):
            cv2.line(canvas, pts[i-1], pts[i], DRAW_COLOR, 2)

    elif shape_name == "heart":
        draw_heart(canvas, (cx, cy - 40), scale=1.0, thickness=4)

    elif shape_name == "axes":
        cv2.line(canvas, (cx-200, cy+120), (cx+200, cy+120), (200,200,200), 2)
        cv2.line(canvas, (cx-200, cy+120), (cx-200, cy-120), (200,200,200), 2)
        pts = []
        for x2 in range(-180,181,4):
            y2 = int(0.002*(x2**2))
            pts.append((cx + x2, cy + 120 - y2))
        for i in range(1,len(pts)):
            cv2.line(canvas, pts[i-1], pts[i], DRAW_COLOR, 2)

    else:
        if params and "contour" in params:
            c = params["contour"]
            x,y,wid,hei = cv2.boundingRect(c)
            cv2.ellipse(canvas, (cx,cy), (wid//2 + 20, hei//2 + 20), 0, 0, 360, DRAW_COLOR, 3)
        else:
            cv2.putText(canvas, "Unrecognized doodle", (20,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

def draw_heart(img, center, scale=1.0, thickness=3):
    cx, cy = center
    s = int(40 * scale)
    temp = np.zeros_like(img[:,:,0])
    cv2.circle(temp, (cx - s//2, cy), s, 255, -1)
    cv2.circle(temp, (cx + s//2, cy), s, 255, -1)
    pts = np.array([[cx - s, cy],[cx + s, cy],[cx, cy + int(1.8*s)]], np.int32)
    cv2.fillPoly(temp, [pts], 255)
    contours,_ = cv2.findContours(temp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        cv2.drawContours(img, [c], -1, DRAW_COLOR, thickness)

# ---------- explanations ----------
EXPLANATIONS = {
    "circle": "Circle: all points equidistant from a center. Used in geometry and rotational motion.",
    "triangle": "Triangle: 3-sided polygon. Basics of trigonometry, used in many proofs & structures.",
    "rectangle": "Rectangle: 4-sided polygon with right angles. Area = width × height.",
    "square": "Square: rectangle with equal sides. Area = side².",
    "pentagon": "Pentagon: 5-sided polygon. Observe interior angle sum = 540°.",
    "hexagon": "Hexagon: 6-sided polygon. Common in chemistry (benzene) and honeycombs.",
    "star": "Star: often used to teach symmetry and angles (5-point star has rotational symmetry).",
    "ellipse": "Ellipse: locus of points where sum of distances to two foci is constant. Orbits of planets are ellipses.",
    "parabola": "Parabola: curve y = ax². Appears in projectile motion and reflectors.",
    "sine_wave": "Sine wave: fundamental oscillation used for waves, sound, AC electricity.",
    "heart": "Heart: biological pump that circulates blood. Beats create pulse and maintain circulation.",
    "axes": "Axes/Graph: x and y axes used for plotting functions (e.g., y = x²).",
    "doodle": "Could not classify precisely. Try drawing larger or clearer shapes.",
    "too_short": "Too short — draw a bigger shape."
}

# simple heart animation generator
def animate_heart(canvas, center, loops=10):
    for t in range(loops):
        canvas2 = canvas.copy()
        scale = 0.9 + 0.25 * math.sin((t/loops) * 2*math.pi)
        draw_heart(canvas2, center, scale=scale, thickness=-1)
        blended = cv2.addWeighted(canvas2, 0.9, canvas, 0.1, 0)
        yield blended

# ---------- Main ----------
def text_wrap(text, width):
    words = text.split()
    lines = []
    cur = ""
    for w in words:
        if len(cur) + len(w) + 1 <= width:
            cur = (cur + " " + w).strip()
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CANVAS_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CANVAS_H)
    hands = mp_hands.Hands(min_detection_confidence=0.6, min_tracking_confidence=0.5, max_num_hands=1)

    drawing = False
    stroke = []
    last_draw_time = time.time()
    recognized_label = None
    recognized_params = None
    show_explain_until = 0
    stamp_canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)
        display = frame.copy()
        curr_time = time.time()
        finger_pos = None
        hand_detected = False

        if res.multi_hand_landmarks:
            hand_detected = True
            hand = res.multi_hand_landmarks[0]
            ih, iw = frame.shape[:2]
            ix = int(hand.landmark[8].x * iw)
            iy = int(hand.landmark[8].y * ih)
            finger_pos = (ix, iy)
            ups = fingers_up(hand)
            if ups[1] and not ups[2]:
                stroke.append(finger_pos)
                last_draw_time = curr_time
                drawing = True
            mp_drawing.draw_landmarks(display, hand, mp_hands.HAND_CONNECTIONS)

        overlay = stamp_canvas.copy()
        if len(stroke) >= 2:
            for i in range(1, len(stroke)):
                cv2.line(overlay, stroke[i-1], stroke[i], DRAW_COLOR, DRAW_THICK)
        if finger_pos:
            cv2.circle(overlay, finger_pos, 6, (0,255,0), -1)

        finalize = False
        if drawing:
            if hand_detected:
                ups = fingers_up(hand)
                if not any(ups):
                    finalize = True
            if (curr_time - last_draw_time) > RECOGNITION_TIMEOUT:
                finalize = True

        if finalize and drawing:
            drawing = False
            if len(stroke) >= MIN_STROKE_LEN:
                label, params = recognize_shape(stroke)
            else:
                label, params = "too_short", None
            recognized_label = label
            recognized_params = params
            show_explain_until = curr_time + 4.0

            # stamp neat shape
            if label == "heart":
                # animate a short beating heart, then stamp
                for frame_canvas in animate_heart(stamp_canvas.copy(), (CANVAS_W//2, CANVAS_H//2 - 40), loops=14):
                    combined = cv2.addWeighted(display, 0.6, frame_canvas, 0.4, 0)
                    cv2.imshow("Air Sketch", combined)
                    if cv2.waitKey(30) & 0xFF == ord('q'):
                        cap.release(); cv2.destroyAllWindows(); return
                draw_neat(label, params, stamp_canvas)
            else:
                draw_neat(label, params, stamp_canvas)
            stroke = []
            last_draw_time = time.time()

        combined = cv2.addWeighted(display, 0.6, overlay, 0.4, 0)
        combined = cv2.addWeighted(combined, 0.8, stamp_canvas, 0.2, 0)

        if recognized_label and curr_time < show_explain_until:
            txt = f"Recognized: {recognized_label.upper()}"
            cv2.putText(combined, txt, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
            expl = EXPLANATIONS.get(recognized_label, "")
            y0 = 60
            for i,line in enumerate(text_wrap(expl, 50)):
                cv2.putText(combined, line, (10, y0 + i*22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230,230,230),1)

        cv2.putText(combined, "Draw: index up, middle down. Finish: fist or pause. Clear: 'c'  Quit: 'q'", (10, CANVAS_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200),1)
        cv2.imshow("Air Sketch", combined)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('c'):
            stamp_canvas[:] = 0
            stroke = []
            recognized_label = None

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
