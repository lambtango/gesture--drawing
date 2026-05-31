import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ================== 参数配置 ==================
# 捏合阈值（滞后机制）
PINCH_THRESH_ON = 38    # 开始绘画的距离阈值
PINCH_THRESH_OFF = 45   # 停止绘画的距离阈值（更大，避免抖动）

# 画笔样式
brush_color = (200, 150, 0)      # 基础颜色（BGR）
brush_thickness = 6
brush_style = 0                  # 0: 普通, 1: 水彩, 2: 蜡笔

# 矩形框样式
rect_line_color = (200, 150, 180)   # 旧样式保留（未使用），现在用彩虹渐变

# ================== 全局状态 ==================
draw_last_point = None      # 上一次绘画点
draw_canvas = None          # 绘画画布
dynamic_rect = None         # 双手矩形区域
is_drawing = False          # 捏合绘画状态标志（滞后机制用）

# ================== 平滑器类 ==================
class LandmarkSmoother:
    """指数加权平均平滑器，用于减少手指坐标抖动"""
    def __init__(self, alpha=0.3):
        self.alpha = alpha        # 平滑因子，越小越平滑但延迟越高
        self.smoothed = None

    def smooth(self, new_point):
        if self.smoothed is None:
            self.smoothed = new_point
        else:
            self.smoothed = (
                self.alpha * new_point[0] + (1 - self.alpha) * self.smoothed[0],
                self.alpha * new_point[1] + (1 - self.alpha) * self.smoothed[1]
            )
        return (int(self.smoothed[0]), int(self.smoothed[1]))

# 创建平滑器实例
draw_point_smoother = LandmarkSmoother(alpha=0.3)

# ================== 辅助函数 ==================
def clamp(val, min_v, max_v):
    """限制数值范围"""
    return max(min_v, min(val, max_v))

def draw_rainbow_rectangle(img, pt1, pt2, thickness=6):
    """绘制彩虹渐变矩形边框"""
    x_min, y_min = pt1
    x_max, y_max = pt2
    # 彩虹色（BGR顺序）
    rainbow_colors = [
        (0, 0, 255),    # 红
        (0, 165, 255),  # 橙
        (0, 255, 255),  # 黄
        (0, 255, 0),    # 绿
        (255, 255, 0),  # 青
        (255, 0, 0),    # 蓝
        (139, 0, 255)   # 紫
    ]
    num_colors = len(rainbow_colors)
    step = thickness / num_colors
    for i, color in enumerate(rainbow_colors):
        offset = int(i * step)
        inner_pt1 = (x_min + offset, y_min + offset)
        inner_pt2 = (x_max - offset, y_max - offset)
        if inner_pt1[0] < inner_pt2[0] and inner_pt1[1] < inner_pt2[1]:
            cv2.rectangle(img, inner_pt1, inner_pt2, color, int(thickness - i * step))

# ================== MediaPipe 初始化 ==================
model_path = 'hand_landmarker.task'   # 确保此文件在项目目录中
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=model_path),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

# ================== 摄像头初始化 ==================
cap = cv2.VideoCapture(0)
ret, temp_frame = cap.read()
if not ret:
    print("摄像头打开失败")
    cap.release()
    cv2.destroyAllWindows()
    exit()

img_h, img_w, _ = temp_frame.shape
draw_canvas = np.zeros((img_h, img_w, 3), dtype=np.uint8)

timestamp_ms = 0   # 视频帧时间戳（毫秒）

print("程序启动成功！")
print("操作说明：")
print("  单手捏合（拇指+食指距离小于阈值）→ 绘画")
print("  双手 → 显示彩虹矩形框")
print("  按 'C' 键 → 清空画布")
print("  按 '1' → 普通画笔风格")
print("  按 '2' → 水彩风格")
print("  按 '3' → 蜡笔风格")
print("  按 'Q' → 退出程序")

# ================== 主循环 ==================
while True:
    success, frame = cap.read()
    if not success:
        break
    frame = cv2.flip(frame, 1)

    # 生成黑白背景（突出绘画色彩）
    gray_img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    black_white_bg = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)

    # 手部检测
    rgb_input = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    timestamp_ms += int(1000 / 30)   # 假设30fps
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_input)
    detection_result = detector.detect_for_video(mp_image, timestamp_ms)

    hand_info = []   # 存储每只手 (thumb_x, thumb_y, index_x, index_y)
    dynamic_rect = None

    # 解析关键点
    if detection_result.hand_landmarks:
        for hand_landmarks in detection_result.hand_landmarks:
            thumb_pt = None
            index_pt = None
            for idx, landmark in enumerate(hand_landmarks):
                if idx == 4:
                    thumb_pt = landmark
                elif idx == 8:
                    index_pt = landmark
            if thumb_pt is not None and index_pt is not None:
                tx = int(thumb_pt.x * img_w)
                ty = int(thumb_pt.y * img_h)
                ix = int(index_pt.x * img_w)
                iy = int(index_pt.y * img_h)
                hand_info.append((tx, ty, ix, iy))

    # ---------- 双手模式：彩虹矩形 ----------
    if len(hand_info) == 2:
        draw_last_point = None          # 绘画时不会触发
        is_drawing = False              # 重置绘画状态
        h1, h2 = hand_info[0], hand_info[1]
        all_x = [h1[0], h1[2], h2[0], h2[2]]
        all_y = [h1[1], h1[3], h2[1], h2[3]]
        x_min = clamp(min(all_x), 0, img_w - 1)
        x_max = clamp(max(all_x), 0, img_w - 1)
        y_min = clamp(min(all_y), 0, img_h - 1)
        y_max = clamp(max(all_y), 0, img_h - 1)
        if x_max > x_min and y_max > y_min:
            dynamic_rect = ((x_min, y_min), (x_max, y_max))

    # ---------- 单手模式：捏合绘画（滞后 + 平滑） ----------
    elif len(hand_info) == 1:
        dynamic_rect = None
        tx, ty, ix, iy = hand_info[0]
        pinch_dist = np.hypot(tx - ix, ty - iy)
        raw_pt = (ix, iy)
        current_pt = draw_point_smoother.smooth(raw_pt)   # 平滑坐标

        # 滞后阈值逻辑
        if pinch_dist < PINCH_THRESH_ON:
            is_drawing = True
        elif pinch_dist > PINCH_THRESH_OFF:
            is_drawing = False
        # 中间区域保持原状态

        if is_drawing:
            if draw_last_point is not None:
                cv2.line(draw_canvas, draw_last_point, current_pt, brush_color, brush_thickness)
            draw_last_point = current_pt
        else:
            draw_last_point = None

    else:   # 无手或检测异常
        draw_last_point = None
        is_drawing = False
        dynamic_rect = None

    # ========== 合成最终图像 ==========
    # 背景 + 画布线条
    base_img = cv2.addWeighted(black_white_bg, 1, draw_canvas, 1, 0)
    final_img = base_img.copy()

    # 风格化滤镜（根据 brush_style 切换）
    if brush_style == 1:
        # 水彩风格
        final_img = cv2.stylization(final_img, sigma_s=60, sigma_r=0.8)
    elif brush_style == 2:
        # 蜡笔/油画风格（需要 opencv-contrib-python）
        final_img = cv2.xphoto.oilPainting(final_img, 7, 1)

    # 绘制彩虹矩形（如果有双手区域）
    if dynamic_rect is not None:
        pt1, pt2 = dynamic_rect
        draw_rainbow_rectangle(final_img, pt1, pt2, thickness=6)
        # 矩形内部显示彩色原图（透视效果）
        roi = frame[pt1[1]:pt2[1], pt1[0]:pt2[0]]
        if roi.size > 0:
            final_img[pt1[1]:pt2[1], pt1[0]:pt2[0]] = roi

    cv2.imshow("Gesture Painting - 手势绘画", final_img)

    # ========== 按键控制 ==========
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        draw_canvas = np.zeros((img_h, img_w, 3), dtype=np.uint8)
        print("画布已清空")
    elif key == ord('1'):
        brush_style = 0
        print("切换到普通画笔风格")
    elif key == ord('2'):
        brush_style = 1
        print("切换到水彩风格")
    elif key == ord('3'):
        brush_style = 2
        print("切换到蜡笔风格 (需要 opencv-contrib-python)")

# ================== 释放资源 ==================
detector.close()
cap.release()
cv2.destroyAllWindows()