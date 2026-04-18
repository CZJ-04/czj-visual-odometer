import numpy as np
import math
from scipy.signal import convolve2d
from scipy.ndimage import rotate
global VT


class yawHeightHdcNetwork:

    # ***********************************************************
    # 定义基本参数
    def __init__(self, **kwargs):

        # The dimension of yaw in yaw_height_hdc network
        self.YAW_HEIGHT_HDC_Y_DIM = kwargs.pop("YAW_HEIGHT_HDC_Y_DIM", 36)

        # The dimension of height in yaw_height_hdc network
        self.YAW_HEIGHT_HDC_H_DIM = kwargs.pop("YAW_HEIGHT_HDC_H_DIM", 36)

        # The dimension of local excitation weight matrix for yaw
        self.YAW_HEIGHT_HDC_EXCIT_Y_DIM = kwargs.pop(
            "YAW_HEIGHT_HDC_EXCIT_Y_DIM", 8)

        # The dimension of local excitation weight matrix for height
        self.YAW_HEIGHT_HDC_EXCIT_H_DIM = kwargs.pop(
            "YAW_HEIGHT_HDC_EXCIT_H_DIM", 8)

        # The dimension of local inhibition weight matrix for yaw
        self.YAW_HEIGHT_HDC_INHIB_Y_DIM = kwargs.pop(
            "YAW_HEIGHT_HDC_INHIB_Y_DIM", 5)

        # The dimension of local inhibition weight matrix for height
        self.YAW_HEIGHT_HDC_INHIB_H_DIM = kwargs.pop(
            "YAW_HEIGHT_HDC_INHIB_H_DIM", 5)

        # The global inhibition value
        self.YAW_HEIGHT_HDC_GLOBAL_INHIB = kwargs.pop(
            "YAW_HEIGHT_HDC_GLOBAL_INHIB", 0.0002)

        # amount of energy injected when a view template is re-seen
        self.YAW_HEIGHT_HDC_VT_INJECT_ENERGY = kwargs.pop(
            "YAW_HEIGHT_HDC_VT_INJECT_ENERGY", 0.001)

        # Variance of Excitation and Inhibition in XY and THETA respectively
        self.YAW_HEIGHT_HDC_EXCIT_Y_VAR = kwargs.pop(
            "YAW_HEIGHT_HDC_EXCIT_Y_VAR", 1.9)
        self.YAW_HEIGHT_HDC_EXCIT_H_VAR = kwargs.pop(
            "YAW_HEIGHT_HDC_EXCIT_H_VAR", 1.9)
        self.YAW_HEIGHT_HDC_INHIB_Y_VAR = kwargs.pop(
            "YAW_HEIGHT_HDC_INHIB_Y_VAR", 3.0)
        self.YAW_HEIGHT_HDC_INHIB_H_VAR = kwargs.pop(
            "YAW_HEIGHT_HDC_INHIB_H_VAR", 3.0)

        # The scale of rotation velocity of yaw
        self.YAW_ROT_V_SCALE = kwargs.pop("YAW_ROT_V_SCALE", 1)

        # The scale of rotation velocity of height
        self.HEIGHT_V_SCALE = kwargs.pop("HEIGHT_V_SCALE", 1)

        # packet size for wrap, the left and right activity cells near
        self.YAW_HEIGHT_HDC_PACKET_SIZE = kwargs.pop(
            "YAW_HEIGHT_HDC_PACKET_SIZE", 5)

        self.YAW_HEIGHT_HDC_EXCIT_Y_DIM_HALF = math.floor(
            self.YAW_HEIGHT_HDC_EXCIT_Y_DIM / 2)
        self.YAW_HEIGHT_HDC_EXCIT_H_DIM_HALF = math.floor(
            self.YAW_HEIGHT_HDC_EXCIT_H_DIM / 2)
        self.YAW_HEIGHT_HDC_INHIB_Y_DIM_HALF = math.floor(
            self.YAW_HEIGHT_HDC_INHIB_Y_DIM / 2)
        self.YAW_HEIGHT_HDC_INHIB_H_DIM_HALF = math.floor(
            self.YAW_HEIGHT_HDC_INHIB_H_DIM / 2)

        # The yaw theta size of each unit in radian
        self.YAW_HEIGHT_HDC_Y_TH_SIZE = (2 * np.pi) / self.YAW_HEIGHT_HDC_Y_DIM

        # The yaw theta size of each unit in radian
        self.YAW_HEIGHT_HDC_H_SIZE = (2 * np.pi) / self.YAW_HEIGHT_HDC_H_DIM

        self.YAW_HEIGHT_HDC_Y_SUM_SIN_LOOKUP = np.sin(
            np.arange(1, self.YAW_HEIGHT_HDC_Y_DIM + 1) *
            self.YAW_HEIGHT_HDC_Y_TH_SIZE)
        self.YAW_HEIGHT_HDC_Y_SUM_COS_LOOKUP = np.cos(
            np.arange(1, self.YAW_HEIGHT_HDC_Y_DIM + 1) *
            self.YAW_HEIGHT_HDC_Y_TH_SIZE)

        self.YAW_HEIGHT_HDC_H_SUM_SIN_LOOKUP = np.sin(
            np.arange(1, self.YAW_HEIGHT_HDC_H_DIM + 1) *
            self.YAW_HEIGHT_HDC_H_SIZE)
        self.YAW_HEIGHT_HDC_H_SUM_COS_LOOKUP = np.cos(
            np.arange(1, self.YAW_HEIGHT_HDC_H_DIM + 1) *
            self.YAW_HEIGHT_HDC_H_SIZE)

        self.YAW_HEIGHT_HDC_EXCIT_Y_WRAP = list(range(self.YAW_HEIGHT_HDC_Y_DIM - self.YAW_HEIGHT_HDC_EXCIT_Y_DIM_HALF, self.YAW_HEIGHT_HDC_Y_DIM)) + \
                               list(range(0, self.YAW_HEIGHT_HDC_Y_DIM)) + list(range(0, self.YAW_HEIGHT_HDC_EXCIT_Y_DIM_HALF))
        self.YAW_HEIGHT_HDC_EXCIT_H_WRAP = list(range(self.YAW_HEIGHT_HDC_H_DIM - self.YAW_HEIGHT_HDC_EXCIT_H_DIM_HALF, self.YAW_HEIGHT_HDC_H_DIM)) + \
                               list(range(0, self.YAW_HEIGHT_HDC_H_DIM)) + list(range(0, self.YAW_HEIGHT_HDC_EXCIT_H_DIM_HALF))

        self.YAW_HEIGHT_HDC_INHIB_Y_WRAP = list(range(self.YAW_HEIGHT_HDC_Y_DIM - self.YAW_HEIGHT_HDC_INHIB_Y_DIM_HALF, self.YAW_HEIGHT_HDC_Y_DIM)) + \
                               list(range(0, self.YAW_HEIGHT_HDC_Y_DIM)) + list(range(0, self.YAW_HEIGHT_HDC_INHIB_Y_DIM_HALF))
        self.YAW_HEIGHT_HDC_INHIB_H_WRAP = list(range(self.YAW_HEIGHT_HDC_H_DIM - self.YAW_HEIGHT_HDC_INHIB_H_DIM_HALF, self.YAW_HEIGHT_HDC_H_DIM)) + \
                               list(range(0, self.YAW_HEIGHT_HDC_H_DIM)) + list(range(0, self.YAW_HEIGHT_HDC_INHIB_H_DIM_HALF))

        #  The wrap for finding maximum activity packet
        self.YAW_HEIGHT_HDC_MAX_Y_WRAP = list(range(self.YAW_HEIGHT_HDC_Y_DIM - self.YAW_HEIGHT_HDC_PACKET_SIZE, self.YAW_HEIGHT_HDC_Y_DIM)) + \
                                list(range(0, self.YAW_HEIGHT_HDC_Y_DIM)) + list(range(0, self.YAW_HEIGHT_HDC_PACKET_SIZE))
        self.YAW_HEIGHT_HDC_MAX_H_WRAP = list(range(self.YAW_HEIGHT_HDC_H_DIM - self.YAW_HEIGHT_HDC_PACKET_SIZE + 1, self.YAW_HEIGHT_HDC_H_DIM)) + \
                                list(range(0, self.YAW_HEIGHT_HDC_H_DIM)) + list(range(0, self.YAW_HEIGHT_HDC_PACKET_SIZE))

        # 兴奋矩阵权重和抑制矩阵权重
        self.YAW_HEIGHT_HDC_EXCIT_WEIGHT = self.create_yaw_height_hdc_weights(
            self.YAW_HEIGHT_HDC_EXCIT_Y_DIM, self.YAW_HEIGHT_HDC_EXCIT_H_DIM,
            self.YAW_HEIGHT_HDC_EXCIT_Y_VAR, self.YAW_HEIGHT_HDC_EXCIT_H_VAR)

        self.YAW_HEIGHT_HDC_INHIB_WEIGHT = self.create_yaw_height_hdc_weights(
            self.YAW_HEIGHT_HDC_INHIB_Y_DIM, self.YAW_HEIGHT_HDC_INHIB_H_DIM,
            self.YAW_HEIGHT_HDC_INHIB_Y_VAR, self.YAW_HEIGHT_HDC_INHIB_Y_VAR)

        self.YAW_HEIGHT_HDC = np.zeros(
            (self.YAW_HEIGHT_HDC_Y_DIM, self.YAW_HEIGHT_HDC_H_DIM))
        curYawTheta, curHeight = self.get_hdc_initial_pos()
        self.YAW_HEIGHT_HDC[curYawTheta, curHeight] = 1  # 设置初始值

        self.MAX_ACTIVE_YAW_HEIGHT_HIS_PATH = [curYawTheta, curHeight]

    # ***********************************************************
    # set the initial position in the hdcell network
    def get_hdc_initial_pos(self):
        curYawTheta = 1
        curHeight = 1
        return curYawTheta, curHeight

    # ***********************************************************
    # 创建权重矩阵
    def create_yaw_height_hdc_weights(self, yawDim, heightDim, yawVar,
                                      heightVar):
        """
        创建方向-高度权重矩阵.
        Args:
            yawDim (int): 方向维度。
            heightDim (int): 高度维度。
            yawVar (float): 方向分布的方差。
            heightVar (float): 高度分布的方差。
        
        Returns:
            weight (numpy.ndarray): 权重矩阵。
        """
        # 计算中心位置
        yawDimCentre = math.floor(yawDim / 2)
        heightDimCentre = math.floor(heightDim / 2)

        # 创建网格
        y, h = np.meshgrid(np.arange(yawDim),
                           np.arange(heightDim),
                           indexing='ij')

        # 计算高斯权重
        weight = (1.0 / (yawVar * np.sqrt(2 * np.pi)) * np.exp(-((y - yawDimCentre) ** 2) / (2 * yawVar ** 2))) * \
                (1.0 / (heightVar * np.sqrt(2 * np.pi)) * np.exp(-((h - heightDimCentre) ** 2) / (2 * heightVar ** 2)))

        # 归一化
        weight /= np.sum(weight)

        return weight

    # ***********************************************************
    #
    def get_current_yaw_height_value(self):
        # Find the max activated cell
        (y, h) = np.unravel_index(self.YAW_HEIGHT_HDC.argmax(),
                                  self.YAW_HEIGHT_HDC.shape)

        # Take the max activated cell +- AVG_CELL in 2D space
        y_range = self.YAW_HEIGHT_HDC_MAX_Y_WRAP[
            y:y + self.YAW_HEIGHT_HDC_PACKET_SIZE * 2 + 1]
        h_range = self.YAW_HEIGHT_HDC_MAX_H_WRAP[
            h:h + self.YAW_HEIGHT_HDC_PACKET_SIZE * 2 + 1]

        # Extract relevant portion of the HDC in 2D space
        tempYawHeightHdc = self.YAW_HEIGHT_HDC[np.ix_(y_range, h_range)]

        # Precompute the row sums of tempYawHeightHdc (shape: (36,))
        row_sums = np.sum(tempYawHeightHdc,
                          axis=1)  # Sum along rows (dimension 1)

        # Reshape row_sums to (36, 1) for broadcasting
        row_sums_reshaped = row_sums[:, np.newaxis]  # Shape becomes (36, 1)

        # Perform element-wise multiplication using broadcasting
        yawSumSin = np.sum(self.YAW_HEIGHT_HDC_Y_SUM_SIN_LOOKUP *
                           row_sums_reshaped)
        yawSumCos = np.sum(self.YAW_HEIGHT_HDC_Y_SUM_COS_LOOKUP *
                           row_sums_reshaped)

        heightSumSin = np.sum(self.YAW_HEIGHT_HDC_H_SUM_SIN_LOOKUP *
                              row_sums_reshaped)
        heightSumCos = np.sum(self.YAW_HEIGHT_HDC_H_SUM_COS_LOOKUP *
                              row_sums_reshaped)

        # Calculate the final yaw and height values using arctan2 and modulo
        outYawTheta = np.mod(
            np.arctan2(yawSumSin, yawSumCos) / self.YAW_HEIGHT_HDC_Y_TH_SIZE,
            self.YAW_HEIGHT_HDC_Y_DIM)
        outHeightValue = np.mod(
            np.arctan2(heightSumSin, heightSumCos) /
            self.YAW_HEIGHT_HDC_H_SIZE, self.YAW_HEIGHT_HDC_H_DIM)

        return outYawTheta, outHeightValue

    # ***********************************************************
    def yaw_height_hdc_iteration(self, ododelta, v_temp):
        transV = ododelta[0]
        yawRotV = ododelta[1]
        heightV = ododelta[2]

        # 根据路径积分计算目标位置
        if v_temp.first != True:
            act_yaw = min(max(round(v_temp.hdc_yaw), 1),
                          self.YAW_HEIGHT_HDC_Y_DIM)
            act_height = min(max(round(v_temp.hdc_height), 1),
                             self.YAW_HEIGHT_HDC_H_DIM)
            print(act_yaw)

            # 注入能量
            energy = self.YAW_HEIGHT_HDC_VT_INJECT_ENERGY * 1.0 / 30.0 * (
                30.0 - np.exp(1.2 * 1.0))
            if energy > 0:
                self.YAW_HEIGHT_HDC[act_yaw, act_height] += energy

        # 局部激励：使用卷积优化
        kernel_excit = self.YAW_HEIGHT_HDC_EXCIT_WEIGHT  # 这个是加权矩阵或卷积核
        yaw_height_hdc_local_excit_new = convolve2d(self.YAW_HEIGHT_HDC,
                                                    kernel_excit,
                                                    mode='same',
                                                    boundary='wrap')

        self.YAW_HEIGHT_HDC = yaw_height_hdc_local_excit_new

        # 局部抑制：使用卷积优化
        kernel_inhib = self.YAW_HEIGHT_HDC_INHIB_WEIGHT  # 这个是加权矩阵或卷积核
        yaw_height_hdc_local_inhib_new = convolve2d(self.YAW_HEIGHT_HDC,
                                                    kernel_inhib,
                                                    mode='same',
                                                    boundary='wrap')

        self.YAW_HEIGHT_HDC -= yaw_height_hdc_local_inhib_new

        # 全局抑制
        self.YAW_HEIGHT_HDC[self.YAW_HEIGHT_HDC <
                            self.YAW_HEIGHT_HDC_GLOBAL_INHIB] = 0
        self.YAW_HEIGHT_HDC[
            self.YAW_HEIGHT_HDC >= self.
            YAW_HEIGHT_HDC_GLOBAL_INHIB] -= self.YAW_HEIGHT_HDC_GLOBAL_INHIB

        # 归一化
        total = np.sum(self.YAW_HEIGHT_HDC)
        self.YAW_HEIGHT_HDC /= total

        if yawRotV != 0:
            # 计算旋转角度，确保其为度数
            angle = np.mod(abs(yawRotV) / self.YAW_HEIGHT_HDC_Y_TH_SIZE,
                           1) * 360  # 将比例转换为角度

            # 计算旋转权重
            weight = 1.0 if angle == 0 else np.mod(
                abs(yawRotV) / self.YAW_HEIGHT_HDC_Y_TH_SIZE, 1)

            # 旋转数组，设置 reshape=True
            rotated_array = rotate(self.YAW_HEIGHT_HDC,
                                   angle,
                                   axes=(0, 1),
                                   reshape=True,
                                   mode='nearest')

            # 裁剪旋转后的数组以匹配原始形状
            crop_start_y = (rotated_array.shape[0] -
                            self.YAW_HEIGHT_HDC.shape[0]) // 2
            crop_start_h = (rotated_array.shape[1] -
                            self.YAW_HEIGHT_HDC.shape[1]) // 2

            rotated_array_cropped = rotated_array[crop_start_y:crop_start_y +
                                                  self.YAW_HEIGHT_HDC.shape[0],
                                                  crop_start_h:crop_start_h +
                                                  self.YAW_HEIGHT_HDC.shape[1]]

            # 对旋转结果进行加权平滑
            self.YAW_HEIGHT_HDC = rotated_array_cropped * (
                1.0 - weight) + self.YAW_HEIGHT_HDC * weight

        # 高度调整
        if heightV != 0:
            weight = np.mod(abs(heightV) / self.YAW_HEIGHT_HDC_H_SIZE, 1)
            if weight == 0:
                weight = 1.0

            shift1 = int(
                np.sign(heightV) * np.floor(
                    np.mod(
                        abs(heightV) / self.YAW_HEIGHT_HDC_H_SIZE,
                        self.YAW_HEIGHT_HDC_H_DIM)))
            shift2 = int(
                np.sign(heightV) * np.ceil(
                    np.mod(
                        abs(heightV) / self.YAW_HEIGHT_HDC_H_SIZE,
                        self.YAW_HEIGHT_HDC_H_DIM)))
            self.YAW_HEIGHT_HDC = np.roll(
                self.YAW_HEIGHT_HDC, shift1,
                axis=1) * (1.0 - weight) + np.roll(
                    self.YAW_HEIGHT_HDC, shift2, axis=1) * weight

        # 更新历史路径
        self.MAX_ACTIVE_YAW_HEIGHT_HIS_PATH = self.get_current_yaw_height_value(
        )

        return self.MAX_ACTIVE_YAW_HEIGHT_HIS_PATH
