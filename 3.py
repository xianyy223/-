"""
姿势矫正系统 - 主程序 (MediaPipe 0.10.x task API)
=================================================
本文件负责:
  - 摄像头采集 (OpenCV)
  - 人体关键点检测 (MediaPipe Pose — 第三方AI框架)
  - 调用自研核心算法 triangle_algorithm.py 进行几何计算与判定
  - 结果可视化渲染

核心技术栈:
  - 第三方: MediaPipe Pose Landmarker (Google, Apache 2.0)
  - 第三方: OpenCV (Apache 2.0)
  - 自研:   triangle_algorithm.py（纯几何算法，零框架依赖）

版权声明:
  MediaPipe 为 Google 开源项目，本系统仅调用其关键点检测功能。
  所有几何计算、三角特征提取、偏差量化、双层判定逻辑均为自研原创。
"""

import os
import sys
import urllib.request

# 抑制 MediaPipe 内部 GLOG 警告（如 "NORM_RECT without IMAGE_DIMENSIONS"）
# 该警告不影响归一化坐标输出，仅在使用世界坐标投影时才需要图像尺寸
os.environ['GLOG_minloglevel'] = '2'

import cv2

# ============================================================
# MediaPipe 0.10.x Task API 初始化（第三方框架）
# ============================================================
from mediapipe.tasks.python import BaseOptions as _BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)
from mediapipe import Image as _MpImage
from mediapipe import ImageFormat as _MpImageFormat

# ============================================================
# 导入自研核心算法模块
# ============================================================
import triangle_algorithm as ta

# ============================================================
# Pose 模型下载（自动）
# ============================================================
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_heavy/float16/latest/"
    "pose_landmarker_heavy.task"
)
_MODEL_PATH = os.path.join(os.path.dirname(__file__), "pose_landmarker.task")


def _ensure_model():
    """自动下载 Pose Landmarker 模型文件（首次运行）"""
    if os.path.exists(_MODEL_PATH):
        return _MODEL_PATH
    print("[*] 首次运行，正在下载 Pose 模型 (~25MB)...")
    print(f"    下载地址: {_MODEL_URL}")
    try:
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        print("[✓] 模型下载完成")
    except Exception as e:
        print(f"[✘] 模型下载失败: {e}")
        print("    请手动下载并放置到程序目录，文件名为 pose_landmarker.task")
        print(f"    下载地址: {_MODEL_URL}")
        sys.exit(1)
    return _MODEL_PATH


# ============================================================
# 摄像头初始化
# ============================================================
def _init_camera(prefer=0, fallback=1, width=1000, height=600):
    cap = cv2.VideoCapture(prefer)
    if not cap.isOpened():
        cap = cv2.VideoCapture(fallback)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


# ============================================================
# 从 PoseLandmarkerResult 中提取鼻+双肩坐标
# ============================================================
def _extract_triangle_points(result):
    """
    MediaPipe Pose Landmarker → 自研算法 适配层。
    仅提取鼻子(0)、左肩(11)、右肩(12) 归一化坐标。

    返回: (nose, left_shoulder, right_shoulder) 均为 (x, y)
          若无检测结果则 (None, None, None)
    """
    if not result.pose_landmarks:
        return None, None, None

    # result.pose_landmarks[0] → 第一个人的 33 个关键点
    landmarks = result.pose_landmarks[0]

    nose = (landmarks[0].x, landmarks[0].y)           # NOSE
    ls   = (landmarks[11].x, landmarks[11].y)          # LEFT_SHOULDER
    rs   = (landmarks[12].x, landmarks[12].y)          # RIGHT_SHOULDER
    return nose, ls, rs


# ============================================================
# 可视化渲染
# ============================================================
def _draw_triangle(frame, nose, ls, rs):
    """绘制鼻+双肩三角连线"""
    h, w = frame.shape[:2]
    nl = (int(nose[0] * w), int(nose[1] * h))
    ll = (int(ls[0] * w), int(ls[1] * h))
    rl = (int(rs[0] * w), int(rs[1] * h))

    cv2.line(frame, ll, rl, (255, 200, 0), 2)
    cv2.line(frame, nl, ll, (255, 200, 0), 2)
    cv2.line(frame, nl, rl, (255, 200, 0), 2)

    # 垂线
    mid = ((ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2)
    sm = (int(mid[0] * w), int(mid[1] * h))
    cv2.line(frame, nl, sm, (0, 255, 255), 1, cv2.LINE_AA)

    cv2.circle(frame, nl, 6, (0, 255, 0), -1)
    cv2.circle(frame, ll, 6, (255, 0, 0), -1)
    cv2.circle(frame, rl, 6, (255, 0, 0), -1)


def _render_metrics(frame, ft, y=30):
    cv2.putText(frame, f"AR: {ft['aspect_ratio']:.3f}",
                (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Sym: {ft['symmetry']:.3f}",
                (10, y+30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 2, cv2.LINE_AA)


def _render_status(frame, status, details, y=120):
    c = (0, 255, 0) if status == 'GOOD' else (0, 0, 255)
    r = f" ({', '.join(details['reasons'])})" if details['reasons'] else ""
    cv2.putText(frame, f"POSTURE: {status}{r}",
                (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, 3, cv2.LINE_AA)
    cv2.putText(frame,
                f"Score:{details['score']:.1f} | "
                f"R:{details['ratio_dev']:.2%} "
                f"S:{details['sym_dev']:.2%} "
                f"N:{details['neck_dev']:.2%}",
                (10, y+35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220,220,220), 2, cv2.LINE_AA)


def _render_bar(frame, calibrated):
    if calibrated:
        text = "CALIBRATED | 'R' reset | 'Q' quit"
        color = (0, 180, 0)
    else:
        text = "UNCALIBRATED | Press 'C' to capture baseline"
        color = (0, 100, 255)
    h = frame.shape[0]
    cv2.rectangle(frame, (0, h-35), (frame.shape[1], h), color, -1)
    cv2.putText(frame, text, (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)


# ============================================================
# 主循环
# ============================================================
def main():
    # 确保模型文件
    model_path = _ensure_model()

    # 初始化 Pose Landmarker (VIDEO 模式，支持时序追踪)
    options = PoseLandmarkerOptions(
        base_options=_BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = PoseLandmarker.create_from_options(options)

    cap = _init_camera()
    judge = ta.PostureJudge()
    baseline_features = None
    frame_count = 0
    timestamp_ms = 0

    print("=" * 50)
    print("  姿势矫正系统 v2.0 (MediaPipe 0.10.x)")
    print("  关键点检测: MediaPipe Pose Landmarker (Google)")
    print("  自研算法: 鼻+双肩三角基准校准")
    print("=" * 50)
    print("  [C] 采集基准 | [R] 重置 | [Q] 退出")
    print()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            continue
        frame_count += 1
        timestamp_ms = int(cv2.getTickCount() / cv2.getTickFrequency() * 1000)

        # 1. MediaPipe Pose 检测（新版 task API）
        mp_image = _MpImage(image_format=_MpImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        # 2. 提取三点 → 适配层
        nose, ls, rs = _extract_triangle_points(result)

        if nose is not None:
            # 3. 自研算法
            features = ta.extract_triangle_features(nose, ls, rs)
            _draw_triangle(frame, nose, ls, rs)
            _render_metrics(frame, features)

            if baseline_features is not None:
                deviation = ta.quantify_deviation(features, baseline_features)
                status, details = judge.evaluate(deviation)
                _render_status(frame, status, details)

        # 4. 状态栏
        _render_bar(frame, baseline_features is not None)

        cv2.imshow("Posture Correction - Triangle Calibration", frame)

        # 5. 按键
        key = cv2.waitKey(10) & 0xFF
        if key in (ord('q'), ord('Q')):
            break
        elif key in (ord('c'), ord('C')):
            if nose is not None:
                baseline_features = ta.extract_triangle_features(nose, ls, rs)
                judge.reset()
                print(f"[CALIBRATED] AR={baseline_features['aspect_ratio']:.4f} "
                      f"Sym={baseline_features['symmetry']:.4f}")
        elif key in (ord('r'), ord('R')):
            baseline_features = None
            judge.reset()
            print("[RESET] Press 'C' to recalibrate.")

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Total frames: {frame_count}")


if __name__ == '__main__':
    main()
