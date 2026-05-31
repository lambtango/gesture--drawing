import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 基础参数
PINCH_THRESH = 38
brush_color = (200, 150, 0)
rect_line_color = (200, 150, 180)
brush_thickness = 6

# 绘图状态
draw_last_point = None
draw_canvas = None
dynamic_rect = None

# --- 初始化 MediaPipe Hand Landmarker (新版 API) ---
model_path = 'hand_landmarker.task'   # 请确保文件在项目目录下

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=model_path),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

# 打开摄像头
cap = cv2.VideoCapture(0)
ret, temp_frame = cap.read()
if not ret:
    print("摄像头打开失败")
    cap.release()
    cv2.destroyAllWindows()
    exit()

img_h, img_w, _ = temp_frame.shape
draw_canvas = np.zeros((img_h, img_w, 3), dtype=np.uint8)

def clamp(val, min_v, max_v):
    return max(min_v, min(val, max_v))

timestamp_ms = 0   # 视频帧时间戳（毫秒）

while True:
    success, frame = cap.read()
    if not success:
        break
    frame = cv2.flip(frame, 1)

    # 生成黑白背景
    gray_img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    black_white_bg = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)

    # 准备 RGB 图像供 MediaPipe 使用
    rgb_input = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    timestamp_ms += int(1000 / 30)   # 假设 30fps，每帧增加约 33ms
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_input)
    detection_result = detector.detect_for_video(mp_image, timestamp_ms)

    hand_info = []        # 存储 (thumb_x, thumb_y, index_x, index_y)
    dynamic_rect = None

    # 处理检测到的手部关键点
    if detection_result.hand_landmarks:
        for hand_landmarks in detection_result.hand_landmarks:
            # 遍历 21 个关键点，找到拇指尖（4）和食指尖（8）
            thumb_pt = None
            index_pt = None
            for idx, landmark in enumerate(hand_landmarks):
                if idx == 4:
                    thumb_pt = landmark
                elif idx == 8:
                    index_pt = landmark
            # 确保两个点都找到了
            if thumb_pt is not None and index_pt is not None:
                tx = int(thumb_pt.x * img_w)
                ty = int(thumb_pt.y * img_h)
                ix = int(index_pt.x * img_w)
                iy = int(index_pt.y * img_h)
                hand_info.append((tx, ty, ix, iy))

    # ---------- 双手模式：动态彩色矩形 ----------
    if len(hand_info) == 2:
        draw_last_point = None
        h1, h2 = hand_info[0], hand_info[1]
        all_x = [h1[0], h1[2], h2[0], h2[2]]
        all_y = [h1[1], h1[3], h2[1], h2[3]]

        x_min = clamp(min(all_x), 0, img_w - 1)
        x_max = clamp(max(all_x), 0, img_w - 1)
        y_min = clamp(min(all_y), 0, img_h - 1)
        y_max = clamp(max(all_y), 0, img_h - 1)

        if x_max > x_min and y_max > y_min:
            dynamic_rect = ((x_min, y_min), (x_max, y_max))

    # ---------- 单手模式：捏合绘画 ----------
    elif len(hand_info) == 1:
        dynamic_rect = None
        tx, ty, ix, iy = hand_info[0]
        pinch_dis = np.hypot(tx - ix, ty - iy)
        current_draw_pt = (ix, iy)

        if pinch_dis < PINCH_THRESH:
            if draw_last_point is not None:
                cv2.line(draw_canvas, draw_last_point, current_draw_pt, brush_color, brush_thickness)
            draw_last_point = current_draw_pt
        else:
            draw_last_point = None

    else:   # 没有检测到手或手数异常
        draw_last_point = None
        dynamic_rect = None

    # 合成图像：黑白背景 + 画布线条
    base_img = cv2.addWeighted(black_white_bg, 1, draw_canvas, 1, 0)
    final_img = base_img.copy()

    # 绘制动态彩色矩形（如果有）
    if dynamic_rect is not None:
        pt1, pt2 = dynamic_rect
        cv2.rectangle(final_img, pt1, pt2, rect_line_color, 6)
        # 将矩形区域替换为原始彩色帧
        roi = frame[pt1[1]:pt2[1], pt1[0]:pt2[0]]
        final_img[pt1[1]:pt2[1], pt1[0]:pt2[0]] = roi

    cv2.imshow("Gesture Program", final_img)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('c'):
        draw_canvas = np.zeros((img_h, img_w, 3), dtype=np.uint8)

# 清理资源
detector.close()
cap.release()
cv2.destroyAllWindows()