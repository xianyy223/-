"""
姿势矫正核心算法模块 — 鼻+双肩三角基准校准
==============================================

本模块为完全自研原创代码，不依赖任何第三方AI框架。
仅使用 Python 标准库 + numpy 进行纯几何计算。

算法概要:
  1. 从已检测到的鼻(N) + 左肩(L) + 右肩(R) 三点坐标出发
  2. 构建姿态三角形 N-L-R，提取 5 个无量纲度量指标
  3. 基准帧采集 + 实时帧比对，计算偏差率
  4. 双层判定机制：单维度阈值 + 综合评分

版权声明：本模块所有函数均为原创开发，不包含任何第三方开源代码。
"""

import numpy as np


# ============================================================
# 第一层：基础几何原语（纯数学，无外部依赖）
# ============================================================

def _euclidean_norm(p1, p2):
    """
    两点欧氏距离。
    输入: p1=(x1,y1), p2=(x2,y2) — 归一化坐标系 [0,1]
    输出: 浮点数，无量纲距离
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    return float(np.sqrt(dx * dx + dy * dy))


def _midpoint(p1, p2):
    """两点中点"""
    return ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5)


def _perpendicular_distance(pt, line_a, line_b):
    """
    点到直线的垂直距离。
    
    几何原理: 利用三角形面积公式 S = 0.5 * |AB × AP| = 0.5 * |AB| * h
    推导得 h = |(x2-x1)(y1-y0) - (x1-x0)(y2-y1)| / sqrt((x2-x1)^2 + (y2-y1)^2)
    
    pt:       待测点 (x0, y0)
    line_a:   直线端点A (x1, y1)
    line_b:   直线端点B (x2, y2)
    """
    x0, y0 = pt
    x1, y1 = line_a
    x2, y2 = line_b
    cross = (x2 - x1) * (y1 - y0) - (x1 - x0) * (y2 - y1)
    base = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
    if base < 1e-10:
        return 0.0
    return float(abs(cross) / base)


# ============================================================
# 第二层：三角形特征提取（自研核心算法）
# ============================================================

def extract_triangle_features(nose, left_shoulder, right_shoulder):
    """
    从鼻+双肩三点提取姿态三角形的 5 个无量纲特征。
    
    三角形结构:
    
               鼻 (N)
              / | \\
             /  |  \\    ← h: 鼻到肩线的垂直距离（表征头部垂直偏移）
            /   |   \
       左肩(L)--M--右肩(R)
              ↑ w: 双肩宽度（底边）
    
    提取特征:
      - aspect_ratio  = h / w      : 三角形高宽比。值越大头越靠上，越小则前倾
      - symmetry      = min(NL,NR) / max(NL,NR) : 左右对称度
      - neck_left     = NL / w     : 左侧颈长比
      - neck_right    = NR / w     : 右侧颈长比
      - centroid_y    = (N.y + L.y + R.y) / 3  : 三角重心Y（辅助）

    参数:
        nose:          鼻尖归一化坐标 (x, y)
        left_shoulder: 左肩归一化坐标 (x, y)
        right_shoulder:右肩归一化坐标 (x, y)
    
    返回:
        dict 包含 aspect_ratio, symmetry, neck_left_ratio,
             neck_right_ratio, centroid_y, shoulder_width, triangle_height
    """
    w = _euclidean_norm(left_shoulder, right_shoulder)
    h = _perpendicular_distance(nose, left_shoulder, right_shoulder)
    nl = _euclidean_norm(nose, left_shoulder)
    nr = _euclidean_norm(nose, right_shoulder)

    # 特征1: 宽高比（底边归一化后的三角形高）
    ar = h / w if w > 1e-10 else 0.0

    # 特征2: 左右对称度
    total = nl + nr
    sym = 1.0 - abs(nl - nr) / total if total > 1e-10 else 0.0

    # 特征3/4: 单侧颈长比（相对于肩宽）
    nlr = nl / w if w > 1e-10 else 0.0
    nrr = nr / w if w > 1e-10 else 0.0

    # 特征5: 三角重心Y坐标
    cy = (nose[1] + left_shoulder[1] + right_shoulder[1]) / 3.0

    return {
        'aspect_ratio':       ar,
        'symmetry':           sym,
        'neck_left_ratio':    nlr,
        'neck_right_ratio':   nrr,
        'centroid_y':         cy,
        'shoulder_width':     w,
        'triangle_height':    h,
    }


# ============================================================
# 第三层：偏差量化（自研评分算法）
# ============================================================

def quantify_deviation(current_features, baseline_features):
    """
    将当前帧三角形特征与基准帧进行多维度比对，输出偏差率和综合评分。

    比对策略:
      - 宽高比偏差: 用相对误差率衡量，捕获头部垂直偏移
      - 对称度偏差: 用绝对差值衡量，捕获头部水平偏转
      - 颈长比偏差: 用双侧最大偏差率，捕获单侧耸肩

    综合评分公式:
      penalty = max(ratio_dev, sym_dev, neck_dev)   // 取最差维度
      score   = 100 × (1 - penalty)                  // 映射到 0-100

    设计理由:
      使用 max() 而非均值，因为坐姿只要有一个维度严重超标就算不良，
      避免"一个维度极差但另两个很好"的漏判。

    参数:
        current_features:  extract_triangle_features() 的当前帧输出
        baseline_features: extract_triangle_features() 的基准帧输出
    
    返回:
        dict 包含 score(0-100), ratio_dev, sym_dev, neck_dev,
             is_ratio_ok, is_sym_ok, is_neck_ok
    """
    b = baseline_features
    c = current_features

    # 1) 宽高比偏差率（相对误差）
    if b['aspect_ratio'] > 1e-10:
        ratio_dev = abs(c['aspect_ratio'] - b['aspect_ratio']) / b['aspect_ratio']
    else:
        ratio_dev = 1.0

    # 2) 对称度偏差（绝对差值）
    sym_dev = abs(c['symmetry'] - b['symmetry'])

    # 3) 颈长比偏差（取单侧最大偏差率）
    neck_dev_l = (abs(c['neck_left_ratio'] - b['neck_left_ratio']) /
                  b['neck_left_ratio'] if b['neck_left_ratio'] > 1e-10 else 0.0)
    neck_dev_r = (abs(c['neck_right_ratio'] - b['neck_right_ratio']) /
                  b['neck_right_ratio'] if b['neck_right_ratio'] > 1e-10 else 0.0)
    neck_dev = max(neck_dev_l, neck_dev_r)

    # 综合评分: 取最差维度（惩罚性评分）
    max_dev = max(ratio_dev, sym_dev, neck_dev)
    score = max(0.0, 100.0 * (1.0 - max_dev))

    return {
        'score':        score,
        'ratio_dev':    ratio_dev,
        'sym_dev':      sym_dev,
        'neck_dev':     neck_dev,
        'is_ratio_ok':  ratio_dev < 0.15,
        'is_sym_ok':    sym_dev < 0.10,
        'is_neck_ok':   neck_dev < 0.12,
    }


# ============================================================
# 第四层：姿态状态判定（自研双层判定机制）
# ============================================================

class PostureJudge:
    """
    姿态判定器 — 双层阈值机制。
    
    第一层（单维度阈值）:
      - 宽高比偏差 > 15%  → 头部前倾/后仰
      - 对称度偏差 > 10%  → 头部偏左/偏右
      - 颈长比偏差 > 12%  → 肩部不对称（耸肩/斜肩）
    
    第二层（综合评分阈值）:
      - 评分 ≥ 70 → GOOD
      - 评分 < 70 → BAD（即使所有单维度都没超标，综合也可能触发）
    
    状态保持机制（防抖）:
      - 连续 N 帧一致才切换状态，避免单帧误判
    """

    def __init__(self,
                 ratio_threshold=0.15,
                 symmetry_threshold=0.10,
                 neck_threshold=0.12,
                 score_threshold=70.0,
                 debounce_frames=5):
        self.ratio_threshold = ratio_threshold
        self.symmetry_threshold = symmetry_threshold
        self.neck_threshold = neck_threshold
        self.score_threshold = score_threshold
        self.debounce_frames = debounce_frames

        # 状态保持
        self._current_state = 'UNKNOWN'
        self._bad_streak = 0
        self._good_streak = 0

    def evaluate(self, deviation_result):
        """
        输入 quantify_deviation() 的结果，返回状态字符串和详情。
        
        返回:
            (status, details_dict)
            status: 'GOOD' | 'BAD' | 'UNCALIBRATED'
            details: 包含各维度判定结果和当前评分
        """
        d = deviation_result

        ratio_bad = d['ratio_dev'] >= self.ratio_threshold
        sym_bad   = d['sym_dev']   >= self.symmetry_threshold
        neck_bad  = d['neck_dev']  >= self.neck_threshold
        score_bad = d['score']     <  self.score_threshold

        is_bad = ratio_bad or sym_bad or neck_bad or score_bad

        # 防抖计数
        if is_bad:
            self._bad_streak += 1
            self._good_streak = 0
        else:
            self._good_streak += 1
            self._bad_streak = 0

        # 状态切换
        if self._current_state != 'BAD' and self._bad_streak >= self.debounce_frames:
            self._current_state = 'BAD'
        elif self._current_state != 'GOOD' and self._good_streak >= self.debounce_frames:
            self._current_state = 'GOOD'

        reasons = []
        if ratio_bad:
            reasons.append('HeadTilt(Fwd/Back)')
        if sym_bad:
            reasons.append('HeadTurn(Left/Right)')
        if neck_bad:
            reasons.append('ShoulderAsym(Shrug)')
        if score_bad and not reasons:
            reasons.append('CompositeScore')

        return self._current_state, {
            'score':        d['score'],
            'reasons':      reasons,
            'ratio_dev':    d['ratio_dev'],
            'sym_dev':      d['sym_dev'],
            'neck_dev':     d['neck_dev'],
            'is_bad_frame': is_bad,
        }

    def reset(self):
        """重置状态机"""
        self._current_state = 'UNKNOWN'
        self._bad_streak = 0
        self._good_streak = 0


# ============================================================
# 模块自检（直接运行本文件时执行）
# ============================================================
if __name__ == '__main__':
    # 模拟一个标准坐姿基准
    baseline = extract_triangle_features(
        nose=(0.50, 0.20),
        left_shoulder=(0.35, 0.55),
        right_shoulder=(0.65, 0.55),
    )
    print("=== 基准三角特征 ===")
    for k, v in baseline.items():
        print(f"  {k}: {v:.4f}")

    # 模拟一个前倾的坐姿
    forward = extract_triangle_features(
        nose=(0.50, 0.35),   # 鼻子下沉
        left_shoulder=(0.35, 0.55),
        right_shoulder=(0.65, 0.55),
    )
    print("\n=== 前倾三角特征 ===")
    for k, v in forward.items():
        print(f"  {k}: {v:.4f}")

    # 偏差评估
    dev = quantify_deviation(forward, baseline)
    print("\n=== 偏差评估 ===")
    for k, v in dev.items():
        print(f"  {k}: {v:.4f}")

    # 判定
    judge = PostureJudge()
    status, details = judge.evaluate(dev)
    print(f"\n=== 判定结果 ===\n  Status: {status}")
    for k, v in details.items():
        print(f"  {k}: {v}")
