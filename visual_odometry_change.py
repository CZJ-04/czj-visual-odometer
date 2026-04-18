from pylab import *
import math
import cv2


#!里程计算法的核心逻辑是通过图像的像素强度来估算相机在环境中的 平移（transV）、偏航角旋转（yawRotV）和高度变化（heightV）
def get_im_xSums(rawImg, ODO_IMG_YAW_ROT_Y_RANGE, ODO_IMG_YAW_ROT_X_RANGE):
    """计算图像部分区域的每列像素强度的和(img_xsums)。然后,将其归一化到0到1之间。"""

    subRawImg = rawImg[ODO_IMG_YAW_ROT_Y_RANGE,
                       ODO_IMG_YAW_ROT_X_RANGE]  # 截取部分图像
    img_xsums = asarray(sum(subRawImg, 0), dtype='float64')  # 行向量
    img_xsums = img_xsums / (sum(img_xsums) / len(img_xsums))  # 归一化 0~1
    return img_xsums


def compare_segments(seg1, seg2, shift_length, compare_length_of_intensity):
    """比较两个信号段的相似度，使用向量化操作代替循环
    
    Args:
        seg1: 第一个信号段
        seg2: 第二个信号段
        shift_length: 最大偏移量
        compare_length_of_intensity: 比较长度
    
    Returns:
        tuple: (最佳偏移量, 最小差异值)
    """
    # 确保不超过比较长度
    shift_length = min(shift_length, compare_length_of_intensity - 1)

    # 创建偏移量数组
    offsets = np.arange(shift_length + 1)

    # 计算正向偏移的差异
    differences_pos = np.zeros(shift_length + 1)
    valid_lengths_pos = np.zeros(shift_length + 1)

    for i, offset in enumerate(offsets):
        seg1_slice = seg1[offset:compare_length_of_intensity]
        seg2_slice = seg2[0:compare_length_of_intensity - offset]
        if len(seg1_slice) > 0 and len(seg2_slice) > 0:
            differences_pos[i] = np.sum(np.abs(seg1_slice - seg2_slice))
            valid_lengths_pos[i] = len(seg1_slice)

    # 计算反向偏移的差异
    differences_neg = np.zeros(shift_length)
    valid_lengths_neg = np.zeros(shift_length)

    for i, offset in enumerate(offsets[1:], 1):
        seg1_slice = seg1[0:compare_length_of_intensity - offset]
        seg2_slice = seg2[offset:compare_length_of_intensity]
        if len(seg1_slice) > 0 and len(seg2_slice) > 0:
            differences_neg[i - 1] = np.sum(np.abs(seg1_slice - seg2_slice))
            valid_lengths_neg[i - 1] = len(seg1_slice)

    # 计算归一化差异
    with np.errstate(divide='ignore', invalid='ignore'):
        normalized_diff_pos = np.where(valid_lengths_pos > 0,
                                       differences_pos / valid_lengths_pos,
                                       float('inf'))
        normalized_diff_neg = np.where(valid_lengths_neg > 0,
                                       differences_neg / valid_lengths_neg,
                                       float('inf'))

    # 找到最小差异及其对应的偏移量
    min_diff_pos = np.min(normalized_diff_pos)
    min_diff_neg = np.min(normalized_diff_neg)

    if min_diff_pos <= min_diff_neg:
        min_offset = np.argmin(normalized_diff_pos)
        min_diff = min_diff_pos
    else:
        min_offset = -(np.argmin(normalized_diff_neg) + 1)
        min_diff = min_diff_neg

    return min_offset, min_diff


class VisualOdometry:

    def __init__(self, img_shape=None, **kwargs):

        # 获取图片尺寸
        if img_shape is not None:
            img_height, img_width = img_shape
        else:
            img_height, img_width = 120, 160  # 默认值

        self.prev_trans_img_sums = kwargs.get("PREV_TRANS_V_IMG_X_SUMS",
                                              np.zeros(img_width))
        self.prev_yaw_img_sums = kwargs.get("PREV_YAW_ROT_V_IMG_X_SUMS",
                                            np.zeros(img_width))
        self.prev_height_img_sums = kwargs.get("PREV_HEIGHT_V_IMG_Y_SUMS",
                                               np.zeros(img_height))

        self.yaw_rot_y_range = kwargs.get("ODO_IMG_YAW_ROT_Y_RANGE",
                                          slice(0, img_height))
        self.yaw_rot_x_range = kwargs.get("ODO_IMG_YAW_ROT_X_RANGE",
                                          slice(0, img_width))
        self.height_y_range = kwargs.get("ODO_IMG_HEIGHT_V_Y_RANGE",
                                         slice(0, img_height))
        self.height_x_range = kwargs.get("ODO_IMG_HEIGHT_V_X_RANGE",
                                         slice(0, img_width))

        # 运动参数和阈值
        self.shift_match_hori = kwargs.get("ODO_SHIFT_MATCH_HORI", 26)
        self.shift_match_vert = kwargs.get("ODO_SHIFT_MATCH_VERT", 20)
        self.yaw_rot_scale = kwargs.get("ODO_YAW_ROT_V_SCALE", 1)
        self.trans_scale = kwargs.get("ODO_TRANS_V_SCALE", 30)
        self.height_scale = kwargs.get("ODO_HEIGHT_V_SCALE", 20)

        self.max_yaw_threshold = kwargs.get("MAX_YAW_ROT_V_THRESHOLD", 2.5)
        self.max_trans_threshold = kwargs.get("MAX_TRANS_V_THRESHOLD", 0.5)
        self.max_height_threshold = kwargs.get("MAX_HEIGHT_V_THRESHOLD", 0.45)

        self.fov_hori_degree = kwargs.get("FOV_HORI_DEGREE", 81.5)
        self.degree_to_radian = np.pi / 180

        self.prev_yaw_rot = kwargs.get("PREV_YAW_ROT_V", 0)
        self.prev_trans = kwargs.get("PREV_TRANS_V", 0.025)
        self.prev_height = kwargs.get("PREV_HEIGHT_V", 0)

        self.odometry = [0.0, 0.0, 0.0, 0]
        self.delta = [0, 0, 0]

        self.detector = cv2.SIFT_create(nfeatures=0,
                                        nOctaveLayers=3,
                                        contrastThreshold=0.04,
                                        edgeThreshold=10,
                                        sigma=1.6)

    def preprocess_image(self, image):

        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(image)

        blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)

        return blurred

    def update(self, raw_img):
        """估算相机的平移和旋转运动。
        
        Args:
            raw_img: 输入的原始图像
            
        Returns:
            list: 包含[x, y, z, yaw]的位姿估计
        """
        processed_img = self.preprocess_image(raw_img)

        self.kp1 = self.detector.detect(processed_img, None)

        sub_image = raw_img[self.yaw_rot_y_range, self.yaw_rot_x_range]
        hori_deg_per_pixel = self.fov_hori_degree / sub_image.shape[1]

        image_sums = self._normalize_intensity(sum(sub_image, 0))

        min_offset, min_diff = compare_segments(image_sums,
                                                self.prev_yaw_img_sums,
                                                self.shift_match_hori,
                                                len(image_sums))

        yaw_rot = self._calculate_yaw_rotation(min_offset, hori_deg_per_pixel)

        self.prev_yaw_img_sums = image_sums
        self.prev_trans_img_sums = image_sums

        trans = self._calculate_translation(min_diff)

        height = self._calculate_height_change(raw_img, min_offset)

        self._update_odometry(trans, yaw_rot, height)
        return self.odometry

    def _normalize_intensity(self, intensity_sums):
        """归一化强度值，避免除零错误"""
        avg_intensity = float64(sum(intensity_sums)) / len(intensity_sums)

        if avg_intensity == 0:
            return np.ones_like(intensity_sums)
        return intensity_sums / avg_intensity

    def _calculate_yaw_rotation(self, min_offset, deg_per_pixel):
        """计算偏航角速度"""
        yaw_rot = self.yaw_rot_scale * min_offset * deg_per_pixel * self.degree_to_radian

        if abs(yaw_rot) > self.max_yaw_threshold:
            yaw_rot = self.prev_yaw_rot
        else:
            self.prev_yaw_rot = yaw_rot

        return yaw_rot

    def _calculate_translation(self, min_diff):
        """计算平移速度"""
        trans = min_diff * self.trans_scale

        if trans > self.max_trans_threshold:
            trans = self.prev_trans
        else:
            self.prev_trans = trans

        return trans

    def _calculate_height_change(self, raw_img, min_offset):
        """计算高度变化
        
        Args:
            raw_img: 原始图像
            min_offset: 偏航角偏移量
            
        Returns:
            float: 高度变化值
        """

        sub_raw_img = raw_img[self.height_y_range, self.height_x_range]

        if min_offset > 0:
            sub_raw_img = sub_raw_img[:, min_offset + 1:]
        else:
            sub_raw_img = sub_raw_img[:, 1:-(-min_offset)]

        image_ysums = sum(sub_raw_img, 1)
        image_ysums = self._normalize_intensity(image_ysums)

        compare_length = min(len(image_ysums), len(self.prev_height_img_sums))

        min_offset_height, min_diff_intensity = compare_segments(
            image_ysums[:compare_length],
            self.prev_height_img_sums[:compare_length], self.shift_match_vert,
            compare_length)

        if min_offset_height < 0:
            min_diff_intensity = -min_diff_intensity

        if min_offset_height > 3:
            height = self.height_scale * min_diff_intensity
        else:
            height = 0

        if abs(height) > self.max_height_threshold:
            height = self.prev_height
        else:
            self.prev_height = height

        self.prev_height_img_sums = image_ysums[:60]

        return height

    def _update_odometry(self, trans, yaw_rot, height):
        """更新位置信息"""
        self.odometry[3] += yaw_rot
        self.odometry[0] += trans * cos(self.odometry[3])
        self.odometry[1] += trans * sin(self.odometry[3])
        self.odometry[2] += height

        self.delta = [trans, yaw_rot, height]
