"""Signal-only feature functions extracted from the supplied FYP implementation.
No data loaders, source mappings or private constants are distributed.
Legacy numerical edge cases are retained; validate features for a new dataset.
"""
import math
import gc
import numpy as np
from sklearn.linear_model import LinearRegression
FEATURE_NUM = 300

def find_local_extremes(data):
    """CPU找局部极值（稳定无依赖）"""
    try:
        data = np.array(data, dtype=np.float32)
        y = data[:, 1]
        local_maxima = []
        local_minima = []
        for i in range(1, len(y) - 1):
            if y[i] > y[i - 1] and y[i] > y[i + 1]:
                local_maxima.append(i)
            if y[i] < y[i - 1] and y[i] < y[i + 1]:
                local_minima.append(i)
        maxima = data[local_maxima].tolist()
        minima = data[local_minima].tolist()
        return (maxima, minima)
    except Exception as e:
        print(f'   ⚠️ 寻找极值出错: {str(e)[:30]}')
        return ([], [])

def calculate_distance(A, B, C):
    """计算交点距离（增加除零保护）"""
    try:
        xA, yA = (float(A[0]), float(A[1]))
        xB, yB = (float(B[0]), float(B[1]))
        xC, yC = (float(C[0]), float(C[1]))
    except (ValueError, TypeError):
        return (float('inf'), float('inf'))
    m_AB = (yB - yA) / (xB - xA) if xB - xA != 0 else float('inf')
    x_intersection_AB = xA - yA / m_AB if m_AB != 0 else float('inf')
    m_AC = (yC - yA) / (xC - xA) if xC - xA != 0 else float('inf')
    x_intersection_AC = xA - yA / m_AC if m_AC != 0 else float('inf')
    return (x_intersection_AB, x_intersection_AC)

def get_line_points_feature1(A, x_intersection_AB, x_intersection_AC, sample):
    """生成Feature1线段点（纯CPU，避免张量错误）"""
    try:
        sample = float(sample)
        x_max = float(A[0])
        y_max = float(A[1])
        line_points = []
        if not math.isinf(x_intersection_AB) and x_intersection_AB < x_max:
            start_x = math.ceil(x_intersection_AB)
            if start_x <= x_max:
                for x in range(start_x, int(x_max) + 1):
                    denominator = x_intersection_AB - x_max
                    if denominator != 0:
                        y = y_max + (sample - y_max) * (x - x_max) / denominator
                        line_points.append([float(x), float(y)])
        if not math.isinf(x_intersection_AC) and x_intersection_AC > x_max:
            end_x = math.floor(x_intersection_AC)
            if end_x >= x_max + 1:
                for x in range(int(x_max) + 1, end_x + 1):
                    denominator = x_intersection_AC - x_max
                    if denominator != 0:
                        y = y_max + (sample - y_max) * (x - x_max) / denominator
                        line_points.append([float(x), float(y)])
        current_len = len(line_points)
        if current_len < 100:
            pad_left = [[float(i), sample] for i in range((100 - current_len) // 2)]
            pad_right = [[float(i + current_len + len(pad_left)), sample] for i in range(100 - current_len - len(pad_left))]
            line_points = pad_left + line_points + pad_right
        elif current_len > 100:
            line_points = line_points[:100]
        line_points = [[float(p[0]), float(p[1])] for p in line_points]
        return line_points[:100]
    except Exception as e:
        default_points = [[float(i), float(sample)] for i in range(100)]
        print(f'   ❗ Feature1线段生成失败: {str(e)[:30]}')
        return default_points

def split_data_at_max_y(data_points):
    """按最大y值分割数据"""
    if not data_points:
        return ([], [])
    try:
        y_vals = [float(p[1]) for p in data_points]
        max_y = max(y_vals)
        max_y_index = y_vals.index(max_y)
        return (data_points[:max_y_index + 1], data_points[max_y_index:])
    except Exception as e:
        print(f'   ⚠️ 分割数据出错: {str(e)[:30]}')
        return (data_points, [])

def get_line_points_feature2(A, x_intersection_AB, x_intersection_AC, sample):
    """Feature2生成线段点（纯CPU）"""
    try:
        sample = float(sample)
        x_max = float(A[0])
        y_max = float(A[1])
        line_points = []
        if not math.isinf(x_intersection_AB) and x_intersection_AB < x_max:
            start_x = math.ceil(x_intersection_AB)
            if start_x <= x_max:
                for x in range(start_x, int(x_max) + 1):
                    denominator = x_intersection_AB - x_max
                    if denominator != 0:
                        y = y_max + (sample - y_max) * (x - x_max) / denominator
                        line_points.append((float(x), float(y)))
        if not math.isinf(x_intersection_AC) and x_intersection_AC > x_max:
            end_x = math.floor(x_intersection_AC)
            if end_x >= x_max + 1:
                for x in range(int(x_max) + 1, end_x + 1):
                    denominator = x_intersection_AC - x_max
                    if denominator != 0:
                        y = y_max + (sample - y_max) * (x - x_max) / denominator
                        line_points.append((float(x), float(y)))
        current_length = len(line_points)
        if current_length < 100:
            points_needed = 100 - current_length
            for i in range(points_needed // 2):
                line_points.insert(0, (float(i), sample))
            for i in range(points_needed // 2, points_needed):
                line_points.append((float(current_length + i), sample))
        if len(line_points) < 100:
            line_points.append((float(len(line_points)), sample))
        line_points = [(float(i), float(y)) for i, (x, y) in enumerate(line_points)]
        return line_points
    except Exception as e:
        default_points = [(float(i), float(sample)) for i in range(100)]
        print(f'   ❗ Feature2线段生成失败: {str(e)[:30]}')
        return default_points

def find_intersection(m1, b1, m2, b2):
    """计算直线交点"""
    try:
        m1, b1, m2, b2 = (float(m1), float(b1), float(m2), float(b2))
        if m1 == m2:
            return (0.0, 0.0)
        x = (b2 - b1) / (m1 - m2)
        y = m1 * x + b1
        return (x, y)
    except Exception as e:
        print(f'   ⚠️ 计算交点出错: {str(e)[:30]}')
        return (0.0, 0.0)

def integrate_data_points(data_points):
    """数值积分（纯CPU梯形法）"""
    if len(data_points) < 2:
        return 0.0
    try:
        x = np.array([float(p[0]) for p in data_points], dtype=np.float32)
        y = np.array([float(p[1]) for p in data_points], dtype=np.float32)
        integral = np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0)
        return float(integral / 32)
    except Exception as e:
        print(f'   ❗ Feature3积分失败: {str(e)[:30]}')
        return 0.0

def downsample_data(data, amount):
    """CPU下采样（稳定无依赖）"""
    try:
        data = np.array(data, dtype=np.float32)
        if len(data) == 0:
            return np.zeros((amount, 2), dtype=np.float32).tolist()
        indices = np.linspace(0, len(data) - 1, amount, dtype=np.float32)
        indices = np.round(indices).astype(int)
        indices = np.clip(indices, 0, len(data) - 1)
        return data[indices].tolist()
    except Exception as e:
        default = np.zeros((amount, 2), dtype=np.float32).tolist()
        print(f'   ❗ 下采样失败: {str(e)[:30]}')
        return default

def process_with_features(raw_data_list, task_config):
    """应用Feature1-3处理（纯CPU稳定版）"""
    clean_data = []
    for x, y in raw_data_list:
        try:
            x_val = float(x)
            y_val = float(y)
            if not math.isnan(x_val) and (not math.isnan(y_val)) and (not math.isinf(x_val)) and (not math.isinf(y_val)):
                clean_data.append((x_val, y_val))
        except (ValueError, TypeError):
            continue
    data_points1 = clean_data.copy()
    data_points2 = clean_data.copy()
    data_points3 = clean_data.copy()
    processed_data = clean_data.copy()
    base_value = float(task_config['base_value'])
    downsample_size = int(task_config['downsample_size'])
    try:
        if len(data_points1) >= 2:
            data_points1 = [(data_points1[1][0] - 1.0, base_value)] + data_points1 + [(data_points1[-2][0] + 1.0, base_value)]
            maxima, minima = find_local_extremes(data_points1)
            if len(maxima) == 1:
                x_intersection_AB, x_intersection_AC = calculate_distance(maxima[0], data_points1[1], data_points1[-2])
                line_points = get_line_points_feature1(maxima[0], x_intersection_AB, x_intersection_AC, base_value)
                processed_data.extend(line_points)
            elif len(maxima) == 2 and len(minima) > 0:
                x_intersection_AB_1, x_intersection_AC_1 = calculate_distance(maxima[0], data_points1[1], minima[0])
                line_points1 = get_line_points_feature1(maxima[0], x_intersection_AB_1, x_intersection_AC_1, base_value)
                x_intersection_AB_2, x_intersection_AC_2 = calculate_distance(maxima[1], minima[0], data_points1[-2])
                line_points2 = get_line_points_feature1(maxima[1], x_intersection_AB_2, x_intersection_AC_2, base_value)
                if maxima[0][0] > maxima[1][0]:
                    processed_data.extend(line_points1)
                else:
                    processed_data.extend(line_points2)
            elif len(maxima) >= 3 and len(minima) > 0:
                sorted_maxima = sorted(maxima, key=lambda x: x[1], reverse=True)[:3]
                for i, maximum in enumerate(sorted_maxima):
                    if i == 0:
                        x_intersection_AB, x_intersection_AC = calculate_distance(maximum, data_points1[1], minima[0])
                        line_points1 = get_line_points_feature1(maximum, x_intersection_AB, x_intersection_AC, base_value)
                        processed_data.extend(line_points1)
                        break
    except Exception as e:
        print(f'   ⚠️ Feature1处理出错: {str(e)[:50]}')
    try:
        data_before_max_y, data_after_max_y = split_data_at_max_y(data_points2)
        if len(data_before_max_y) >= 2 and len(data_after_max_y) >= 2:
            X_before = np.array([[float(p[0])] for p in data_before_max_y], dtype=np.float32)
            y_before = np.array([float(p[1]) for p in data_before_max_y], dtype=np.float32)
            reg_before = LinearRegression().fit(X_before, y_before)
            m_before, b_before = (reg_before.coef_[0], reg_before.intercept_)
            X_after = np.array([[float(p[0])] for p in data_after_max_y], dtype=np.float32)
            y_after = np.array([float(p[1]) for p in data_after_max_y], dtype=np.float32)
            reg_after = LinearRegression().fit(X_after, y_after)
            m_after, b_after = (reg_after.coef_[0], reg_after.intercept_)
            if m_before != 0 and m_after != 0:
                A = find_intersection(m_after, b_after, m_before, b_before)
                x_intersection_AB_f2 = (0 - b_before) / m_before if m_before != 0 else 0.0
                x_intersection_AC_f2 = (0 - b_after) / m_after if m_after != 0 else 0.0
                line_points2 = get_line_points_feature2(A, x_intersection_AB_f2, x_intersection_AC_f2, base_value)
                processed_data.extend(line_points2)
    except Exception as e:
        print(f'   ⚠️ Feature2处理出错: {str(e)[:50]}')
    try:
        if len(data_points3) > 1:
            data_points3[0] = (data_points3[1][0] - 1.0, base_value)
            data_points3[-1] = (data_points3[-2][0] + 1.0, base_value)
        integral_value = integrate_data_points(data_points3)
        for _ in range(100):
            processed_data.append((1.0, float(integral_value)))
    except Exception as e:
        print(f'   ⚠️ Feature3处理出错: {str(e)[:50]}')
    if len(processed_data) > 0:
        processed_data = downsample_data(processed_data, downsample_size)
        processed_data = [(float(i), float(y)) for i, (_, y) in enumerate(processed_data)]
    else:
        processed_data = [(float(i), base_value) for i in range(downsample_size)]
    y_values = [float(y) for _, y in processed_data]
    y_array = np.array(y_values, dtype=np.float32)
    y_array = np.nan_to_num(y_array, nan=0.0, posinf=0.0, neginf=0.0)
    if len(y_array) < FEATURE_NUM:
        pad_val = y_array[-1] if len(y_array) > 0 else 0.0
        y_array = np.pad(y_array, (0, FEATURE_NUM - len(y_array)), mode='constant', constant_values=pad_val)
    elif len(y_array) > FEATURE_NUM:
        y_array = y_array[:FEATURE_NUM]
    gc.collect()
    return y_array
