import cv2
import numpy as np
import logging
import math
import sys

show_image_flag = False

class JdOpencvLaneDetect(object):
    def __init__(self):
        self.curr_steering_angle = 90

    def get_lane(self, frame):
        show_image("original", frame)
        lane_lines, frame_out = detect_lane(frame)
        return lane_lines, frame_out

    def get_steering_angle(self, img_lane, lane_lines):
        if len(lane_lines) == 0:
            return 90, None
        new_steering_angle = compute_steering_angle(img_lane, lane_lines)
        self.curr_steering_angle = stabilize_steering_angle(self.curr_steering_angle, new_steering_angle, len(lane_lines))

        curr_heading_image = display_heading_line(img_lane, self.curr_steering_angle)
        show_image("heading", curr_heading_image)

        return self.curr_steering_angle, curr_heading_image

def detect_lane(frame):
    edges = detect_edges(frame)
    cropped_edges = region_of_interest(edges)
    line_segments = detect_line_segments(cropped_edges)
    line_segment_image = display_lines(frame, line_segments)
    lane_lines = average_slope_intercept(frame, line_segments)
    lane_lines_image = display_lines(frame, lane_lines)
    return lane_lines, lane_lines_image

def detect_edges(frame):
    # Filter for BLACK lane lines (Dark pixels on lighter floor)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_black = np.array([0, 0, 0])
    upper_black = np.array([180, 255, 85])
    mask = cv2.inRange(hsv, lower_black, upper_black)
    edges = cv2.Canny(mask, 200, 400)
    return edges

def region_of_interest(canny):
    height, width = canny.shape
    mask = np.zeros_like(canny)
    polygon = np.array([[
        (0, int(height * 0.5)),
        (width, int(height * 0.5)),
        (width, height),
        (0, height),
    ]], np.int32)
    cv2.fillPoly(mask, polygon, 255)
    masked_image = cv2.bitwise_and(canny, mask)
    return masked_image

def detect_line_segments(cropped_edges):
    rho = 1
    angle = np.pi / 180
    min_threshold = 10
    line_segments = cv2.HoughLinesP(cropped_edges, rho, angle, min_threshold, np.array([]), minLineLength=15, maxLineGap=4)
    return line_segments

def average_slope_intercept(frame, line_segments):
    lane_lines = []
    if line_segments is None:
        return lane_lines

    height, width, _ = frame.shape
    left_fit = []
    right_fit = []
    boundary = 1/3
    left_region_boundary = width * (1 - boundary)
    right_region_boundary = width * boundary
    
    for line_segment in line_segments:
        arr = np.array(line_segment).reshape(-1)
        if len(arr) >= 4:
            x1, y1, x2, y2 = int(arr[0]), int(arr[1]), int(arr[2]), int(arr[3])
            if x1 == x2:
                continue
            fit = np.polyfit((x1, x2), (y1, y2), 1)
            slope = fit[0]
            intercept = fit[1]
            if slope < -0.75 and x1 < left_region_boundary and x2 < left_region_boundary:
                left_fit.append((slope, intercept))
            elif slope > 0.75 and x1 > right_region_boundary and x2 > right_region_boundary:
                right_fit.append((slope, intercept))

    if len(left_fit) > 0:
        left_fit_average = np.average(left_fit, axis=0)
        lane_lines.append(make_points(frame, left_fit_average))

    if len(right_fit) > 0:
        right_fit_average = np.average(right_fit, axis=0)
        lane_lines.append(make_points(frame, right_fit_average))

    return lane_lines

def compute_steering_angle(frame, lane_lines):
    if len(lane_lines) == 0:
        return 90

    height, width, _ = frame.shape
    if len(lane_lines) == 1:
        arr = np.array(lane_lines[0]).reshape(-1)
        if len(arr) >= 4:
            x1, y1, x2, y2 = arr[0], arr[1], arr[2], arr[3]
            x_offset = x2 - x1
        else:
            x_offset = 0
    else:
        arr1 = np.array(lane_lines[0]).reshape(-1)
        arr2 = np.array(lane_lines[1]).reshape(-1)
        left_x2 = arr1[2] if len(arr1) >= 4 else int(width * 0.25)
        right_x2 = arr2[2] if len(arr2) >= 4 else int(width * 0.75)
        camera_mid_offset_percent = 0.02
        mid = int(width / 2 * (1 + camera_mid_offset_percent))
        x_offset = (left_x2 + right_x2) / 2 - mid

    y_offset = int(height / 2)
    angle_to_mid_radian = math.atan(x_offset / y_offset)
    angle_to_mid_deg = int(angle_to_mid_radian * 180.0 / math.pi)
    steering_angle = angle_to_mid_deg + 90
    return max(30, min(150, steering_angle))

def stabilize_steering_angle(curr_steering_angle, new_steering_angle, num_of_lane_lines, max_angle_deviation_two_lines=5, max_angle_deviation_one_lane=3):
    if num_of_lane_lines == 2:
        max_angle_deviation = max_angle_deviation_two_lines
    else:
        max_angle_deviation = max_angle_deviation_one_lane
    
    angle_deviation = new_steering_angle - curr_steering_angle
    if abs(angle_deviation) > max_angle_deviation:
        stabilized_steering_angle = int(curr_steering_angle + max_angle_deviation * angle_deviation / abs(angle_deviation))
    else:
        stabilized_steering_angle = new_steering_angle
    return stabilized_steering_angle

def display_lines(frame, lines, line_color=(0, 255, 0), line_width=10):
    line_image = np.zeros_like(frame)
    if lines is not None:
        try:
            for line in lines:
                arr = np.array(line).reshape(-1)
                if len(arr) >= 4:
                    x1, y1, x2, y2 = int(arr[0]), int(arr[1]), int(arr[2]), int(arr[3])
                    cv2.line(line_image, (x1, y1), (x2, y2), line_color, line_width)
        except Exception:
            pass
    return cv2.addWeighted(frame, 0.8, line_image, 1, 1)

def display_heading_line(frame, steering_angle, line_color=(0, 0, 255), line_width=5):
    heading_image = np.zeros_like(frame)
    height, width, _ = frame.shape
    steering_angle_radian = steering_angle / 180.0 * math.pi
    x1 = int(width / 2)
    y1 = height
    x2 = int(x1 - height / 2 / math.tan(steering_angle_radian)) if math.tan(steering_angle_radian) != 0 else x1
    y2 = int(height / 2)
    cv2.line(heading_image, (x1, y1), (x2, y2), line_color, line_width)
    return cv2.addWeighted(frame, 0.8, heading_image, 1, 1)

def length_of_line_segment(line):
    try:
        arr = np.array(line).reshape(-1)
        if len(arr) >= 4:
            x1, y1, x2, y2 = arr[:4]
            return float(math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2))
    except Exception:
        pass
    return 0.0

def show_image(title, frame, show=show_image_flag):
    if show:
        try:
            cv2.imshow(title, frame)
        except Exception:
            pass

def make_points(frame, line):
    height, width, _ = frame.shape
    slope, intercept = line
    y1 = height
    y2 = int(y1 * 1 / 2)
    x1 = max(-width, min(2 * width, int((y1 - intercept) / slope)))
    x2 = max(-width, min(2 * width, int((y2 - intercept) / slope)))
    return [[x1, y1, x2, y2]]
