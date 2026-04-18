import numpy as np
import math
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from scipy.signal import convolve
from scipy.signal import fftconvolve

global VT


class GridCellsNetwork:
    """模拟网格细胞的活动"""

    # ***********************************************************
    # 定义基本参数
    def __init__(self, **kwargs):

        # 网格细胞维度
        self.GC_X_DIM = kwargs.pop("GC_X_DIM", 36)
        self.GC_Y_DIM = kwargs.pop("GC_Y_DIM", 36)
        self.GC_Z_DIM = kwargs.pop("GC_Z_DIM", 36)

        # 局部兴奋权重矩阵的维度
        self.GC_EXCIT_X_DIM = kwargs.pop("GC_EXCIT_X_DIM", 7)
        self.GC_EXCIT_Y_DIM = kwargs.pop("GC_EXCIT_Y_DIM", 7)
        self.GC_EXCIT_Z_DIM = kwargs.pop("GC_EXCIT_Z_DIM", 7)

        # 局部抑制权重矩阵的维度
        self.GC_INHIB_X_DIM = kwargs.pop("GC_INHIB_X_DIM", 5)
        self.GC_INHIB_Y_DIM = kwargs.pop("GC_INHIB_Y_DIM", 5)
        self.GC_INHIB_Z_DIM = kwargs.pop("GC_INHIB_Z_DIM", 5)

        # 全局抑制的值
        self.GC_GLOBAL_INHIB = kwargs.pop("GC_GLOBAL_INHIB", 0.0002)

        # 当模板匹配时，注入的能量
        self.GC_VT_INJECT_ENERGY = kwargs.pop("GC_VT_INJECT_ENERGY", 0.1)

        # 方差
        self.GC_EXCIT_X_VAR = kwargs.pop("GC_EXCIT_X_VAR", 1.5)
        self.GC_EXCIT_Y_VAR = kwargs.pop("GC_EXCIT_Y_VAR", 1.5)
        self.GC_EXCIT_Z_VAR = kwargs.pop("GC_EXCIT_Z_VAR", 1.5)

        self.GC_INHIB_X_VAR = kwargs.pop("GC_INHIB_X_VAR", 2)
        self.GC_INHIB_Y_VAR = kwargs.pop("GC_INHIB_Y_VAR", 2)
        self.GC_INHIB_Z_VAR = kwargs.pop("GC_INHIB_Z_VAR", 2)

        self.GC_HORI_TRANS_V_SCALE = kwargs.pop("GC_HORI_TRANS_V_SCALE", 1)
        """scale of horizontal translational velocity"""

        self.GC_VERT_TRANS_V_SCALE = kwargs.pop("GC_VERT_TRANS_V_SCALE", 1)
        """The scale of vertical translational velocity"""

        # 活动包大小
        self.GC_PACKET_SIZE = kwargs.pop("GC_PACKET_SIZE", 4)
        """描述激活区域的大小"""

        self.GC_EXCIT_X_DIM_HALF = math.floor(self.GC_EXCIT_X_DIM / 2)
        #floor向下取整，将数据除以二是为了计算影响，这样就会影响以自身为中心点左右各一半的细胞
        self.GC_EXCIT_Y_DIM_HALF = math.floor(self.GC_EXCIT_Y_DIM / 2)
        self.GC_EXCIT_Z_DIM_HALF = math.floor(self.GC_EXCIT_Z_DIM / 2)
        #计算 局部兴奋权重矩阵

        self.GC_INHIB_X_DIM_HALF = math.floor(self.GC_INHIB_X_DIM / 2)
        self.GC_INHIB_Y_DIM_HALF = math.floor(self.GC_INHIB_Y_DIM / 2)
        self.GC_INHIB_Z_DIM_HALF = math.floor(self.GC_INHIB_Z_DIM / 2)

        self.GC_EXCIT_X_WRAP = list(range(self.GC_X_DIM - self.GC_EXCIT_X_DIM_HALF, self.GC_X_DIM)) + \
                               list(range(0, self.GC_X_DIM)) + list(range(0, self.GC_EXCIT_X_DIM_HALF))
        """定义环状包裹，保证兴奋可以循环"""
        self.GC_EXCIT_Y_WRAP = list(range(self.GC_Y_DIM - self.GC_EXCIT_Y_DIM_HALF, self.GC_Y_DIM)) + \
                               list(range(0, self.GC_Y_DIM)) + list(range(0, self.GC_EXCIT_Y_DIM_HALF))
        self.GC_EXCIT_Z_WRAP = list(range(self.GC_Z_DIM - self.GC_EXCIT_Z_DIM_HALF, self.GC_Z_DIM)) + \
                               list(range(0, self.GC_Z_DIM)) + list(range(0, self.GC_EXCIT_Z_DIM_HALF))
        """兴奋的环绕边界"""

        self.GC_INHIB_X_WRAP = list(range(self.GC_X_DIM - self.GC_INHIB_X_DIM_HALF, self.GC_X_DIM)) + \
                               list(range(0, self.GC_X_DIM)) + list(range(0, self.GC_INHIB_X_DIM_HALF))
        self.GC_INHIB_Y_WRAP = list(range(self.GC_Y_DIM - self.GC_INHIB_Y_DIM_HALF, self.GC_Y_DIM)) + \
                               list(range(0, self.GC_Y_DIM)) + list(range(0, self.GC_INHIB_Y_DIM_HALF))
        self.GC_INHIB_Z_WRAP = list(range(self.GC_Z_DIM - self.GC_INHIB_Z_DIM_HALF, self.GC_Z_DIM)) + \
                               list(range(0, self.GC_Z_DIM)) + list(range(0, self.GC_INHIB_Z_DIM_HALF))
        """抑制的环绕边界"""

        # 每个细胞表示的角度
        self.GC_X_TH_SIZE = 2 * np.pi / self.GC_X_DIM
        self.GC_Y_TH_SIZE = 2 * np.pi / self.GC_Y_DIM
        self.GC_Z_TH_SIZE = 2 * np.pi / self.GC_Y_DIM
        """细胞表示的角度"""

        self.GC_X_SUM_SIN_LOOKUP = np.sin(
            np.arange(1, self.GC_X_DIM + 1) * self.GC_X_TH_SIZE)
        #查找表（lookup table），可以非常高效地在后续计算中快速查询对应位置的正弦值，而不需要在每次计算时都重新进行三角函数计算
        self.GC_X_SUM_COS_LOOKUP = np.cos(
            np.arange(1, self.GC_X_DIM + 1) * self.GC_X_TH_SIZE)

        self.GC_Y_SUM_SIN_LOOKUP = np.sin(
            np.arange(1, self.GC_Y_DIM + 1) * self.GC_Y_TH_SIZE)
        self.GC_Y_SUM_COS_LOOKUP = np.cos(
            np.arange(1, self.GC_Y_DIM + 1) * self.GC_Y_TH_SIZE)

        self.GC_Z_SUM_SIN_LOOKUP = np.sin(
            np.arange(1, self.GC_Z_DIM + 1) * self.GC_Z_TH_SIZE)
        self.GC_Z_SUM_COS_LOOKUP = np.cos(
            np.arange(1, self.GC_Z_DIM + 1) * self.GC_Z_TH_SIZE)

        # The wrap for finding maximum activity packet
        self.GC_MAX_X_WRAP = list(range(self.GC_X_DIM - self.GC_PACKET_SIZE, self.GC_X_DIM)) + \
                             list(range(0, self.GC_X_DIM)) + list(range(0, self.GC_PACKET_SIZE))
        self.GC_MAX_Y_WRAP = list(range(self.GC_Y_DIM - self.GC_PACKET_SIZE, self.GC_Y_DIM)) + \
                             list(range(0, self.GC_Y_DIM)) + list(range(0, self.GC_PACKET_SIZE))
        self.GC_MAX_Z_WRAP = list(range(self.GC_Y_DIM - self.GC_PACKET_SIZE, self.GC_Y_DIM)) + \
                             list(range(0, self.GC_Y_DIM)) + list(range(0, self.GC_PACKET_SIZE))
        """最大活动包的环绕索引 """

        # 兴奋矩阵权重和抑制矩阵权重
        self.GC_EXCIT_WEIGHT = self.create_gc_weights(
            self.GC_EXCIT_X_DIM, self.GC_EXCIT_Y_DIM, self.GC_EXCIT_Z_DIM,
            self.GC_EXCIT_X_VAR, self.GC_EXCIT_Y_VAR, self.GC_EXCIT_Z_VAR)
        self.GC_INHIB_WEIGHT = self.create_gc_weights(
            self.GC_INHIB_X_DIM, self.GC_INHIB_Y_DIM, self.GC_INHIB_Z_DIM,
            self.GC_INHIB_X_VAR, self.GC_INHIB_X_VAR, self.GC_INHIB_Z_VAR)

        self.GRIDCELLS = np.zeros(
            (self.GC_X_DIM, self.GC_Y_DIM, self.GC_Z_DIM))
        gcX, gcY, gcZ = self.get_gc_initial_pos()  # 设置初始值
        self.GRIDCELLS[gcX, gcY, gcZ] = 1

        self.MAX_ACTIVE_XYZ_PATH = [gcX, gcY, gcZ]

        # 预计算常用值
        self.yaw_rads = np.linspace(0,
                                    2 * np.pi,
                                    self.GC_Z_DIM,
                                    dtype=np.float32)
        self.cos_cache = np.cos(self.yaw_rads)
        self.sin_cache = np.sin(self.yaw_rads)

    # ***********************************************************

    def get_gc_initial_pos(self):
        """set the initial position in the grid cell network"""

        gcX = math.floor(self.GC_X_DIM / 2)
        gcY = math.floor(self.GC_Y_DIM / 2)
        gcZ = math.floor(self.GC_Z_DIM / 2)

        return gcX, gcY, gcZ

    # **********************************************************

    def create_gc_weights(self, xDim, yDim, zDim, xVar, yVar, zVar):
        """创建权重矩阵"""
        x = np.arange(xDim) - math.floor(xDim / 2)
        y = np.arange(yDim) - math.floor(yDim / 2)
        z = np.arange(zDim) - math.floor(zDim / 2)

        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        weight = (1.0 / (xVar * np.sqrt(2 * np.pi)) *
                  np.exp(-X**2 / (2 * xVar**2)) * 1.0 /
                  (yVar * np.sqrt(2 * np.pi)) * np.exp(-Y**2 / (2 * yVar**2)) *
                  1.0 / (zVar * np.sqrt(2 * np.pi)) * np.exp(-Z**2 /
                                                             (2 * zVar**2)))

        return weight / np.sum(weight)

    # ***********************************************************

    def get_gc_xyz(self):
        """得到网格细胞位置"""

        # Find the max activated cell
        (x, y, z) = np.unravel_index(self.GRIDCELLS.argmax(),
                                     self.GRIDCELLS.shape)  # 返回最大值所在的下标

        # Take the max activated cell +- AVG_CELL in 3D space
        x_range = self.GC_MAX_X_WRAP[x:x + self.GC_PACKET_SIZE * 2 + 1]
        y_range = self.GC_MAX_Y_WRAP[y:y + self.GC_PACKET_SIZE * 2 + 1]
        z_range = self.GC_MAX_Z_WRAP[z:z + self.GC_PACKET_SIZE * 2 + 1]

        # Create a temporary grid of the same size as the original grid (subgrid of GC)
        tempGridcells = self.GRIDCELLS[np.ix_(x_range, y_range, z_range)]

        # Sum along each axis, reducing the grid to 1D
        x_sum = np.sum(
            tempGridcells,
            axis=(1, 2))  # Sum over y and z axes (shape will be (x_dim,))
        y_sum = np.sum(
            tempGridcells,
            axis=(0, 2))  # Sum over x and z axes (shape will be (y_dim,))
        z_sum = np.sum(
            tempGridcells,
            axis=(0, 1))  # Sum over x and y axes (shape will be (z_dim,))

        # Ensure proper broadcasting by adding a new axis to the summed array
        x_sum = x_sum[:, np.newaxis]  # Shape (x_dim, 1)
        y_sum = y_sum[:, np.newaxis]  # Shape (y_dim, 1)
        z_sum = z_sum[:, np.newaxis]  # Shape (z_dim, 1)

        # Calculate the weighted sum using lookup tables
        xSumSin = np.sum(self.GC_X_SUM_SIN_LOOKUP * x_sum)
        xSumCos = np.sum(self.GC_X_SUM_COS_LOOKUP * x_sum)

        ySumSin = np.sum(self.GC_Y_SUM_SIN_LOOKUP * y_sum)
        ySumCos = np.sum(self.GC_Y_SUM_COS_LOOKUP * y_sum)

        zSumSin = np.sum(self.GC_Z_SUM_SIN_LOOKUP * z_sum)
        zSumCos = np.sum(self.GC_Z_SUM_COS_LOOKUP * z_sum)

        # Calculate the final grid cell positions
        gcX = np.mod(
            np.arctan2(xSumSin, xSumCos) / self.GC_X_TH_SIZE, self.GC_X_DIM)
        gcY = np.mod(
            np.arctan2(ySumSin, ySumCos) / self.GC_Y_TH_SIZE, self.GC_Y_DIM)
        gcZ = np.mod(
            np.arctan2(zSumSin, zSumCos) / self.GC_Z_TH_SIZE, self.GC_Z_DIM)

        return gcX, gcY, gcZ

    # ***********************************************************
    # 更新迭代
    def gc_iteration(self, ododelta, v_temp):
        transV, yawRotV, heightV = ododelta

        # 可视化初始状态
        self.visualize_3d_activity(self.GRIDCELLS, '初始网格细胞活动')

        # 注入能量部分
        if not v_temp.first:
            actX = np.clip(round(v_temp.x_pc), 1, self.GC_X_DIM)
            actY = np.clip(round(v_temp.y_pc), 1, self.GC_Y_DIM)
            actZ = np.clip(round(v_temp.z_pc), 1, self.GC_Z_DIM)

            energy = self.GC_VT_INJECT_ENERGY * (
                1.0 - np.exp(1.2 * v_temp.decay) / 30.0)
            if energy > 0:
                self.GRIDCELLS[actX, actY, actZ] += energy
                self.visualize_3d_activity(self.GRIDCELLS, '注入能量后的活动')

        # 局部兴奋
        gridcell_local_excit_new = fftconvolve(self.GRIDCELLS,
                                               self.GC_EXCIT_WEIGHT,
                                               mode='same')
        self.visualize_3d_activity(gridcell_local_excit_new, '局部兴奋后的活动')

        # 局部抑制
        gridcell_local_inhib_new = fftconvolve(gridcell_local_excit_new,
                                               self.GC_INHIB_WEIGHT,
                                               mode='same')
        self.visualize_3d_activity(gridcell_local_inhib_new, '局部抑制后的活动')

        # 更新网格细胞活动
        self.GRIDCELLS = np.maximum(
            gridcell_local_excit_new - gridcell_local_inhib_new, 0)

        # 全局抑制
        mask = self.GRIDCELLS >= self.GC_GLOBAL_INHIB
        self.GRIDCELLS[mask] -= self.GC_GLOBAL_INHIB
        self.GRIDCELLS[~mask] = 0
        self.visualize_3d_activity(self.GRIDCELLS, '全局抑制后的活动')

        # 路径积分
        if transV != 0:
            dx = transV * self.cos_cache
            dy = transV * self.sin_cache

            shifts_x = np.sign(dx).astype(int)
            weights_x = np.abs(dx)
            shifts_y = np.sign(dy).astype(int)
            weights_y = np.abs(dy)

            for z in range(self.GC_Z_DIM):
                if dx[z] != 0:
                    self.GRIDCELLS[:, :, z] = (
                        self.GRIDCELLS[:, :, z] * (1.0 - weights_x[z]) +
                        np.roll(self.GRIDCELLS[:, :, z], shifts_x[z], axis=0) *
                        weights_x[z])
                if dy[z] != 0:
                    self.GRIDCELLS[:, :, z] = (
                        self.GRIDCELLS[:, :, z] * (1.0 - weights_y[z]) +
                        np.roll(self.GRIDCELLS[:, :, z], shifts_y[z], axis=1) *
                        weights_y[z])

            self.visualize_3d_activity(self.GRIDCELLS, '平移更新后的活动')

        # 偏航角更新
        if yawRotV != 0:
            rot_shift = int(np.sign(yawRotV))
            rot_weight = abs(yawRotV)
            self.GRIDCELLS = (
                self.GRIDCELLS * (1.0 - rot_weight) +
                np.roll(self.GRIDCELLS, rot_shift, axis=2) * rot_weight)
            self.visualize_3d_activity(self.GRIDCELLS, '偏航角更新后的活动')

        np.clip(self.GRIDCELLS, 1e-6, None, out=self.GRIDCELLS)

        self.MAX_ACTIVE_XYZ_PATH = self.get_gc_xyz()
        return self.MAX_ACTIVE_XYZ_PATH

    def visualize_3d_activity(self, data, title):
        """
        可视化3D网格细胞活动
        """
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        x, y, z = np.where(data > 0)
        values = data[x, y, z]

        scatter = ax.scatter(x, y, z, c=values, cmap='hot', alpha=0.6)
        plt.colorbar(scatter)

        ax.set_xlabel('X轴')
        ax.set_ylabel('Y轴')
        ax.set_zlabel('Z轴')
        ax.set_title(title)
        plt.show()

    def visualize_weights(self):
        """
        可视化权重矩阵
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        # 显示兴奋权重
        im1 = ax1.imshow(np.sum(self.GC_EXCIT_WEIGHT, axis=2), cmap='hot')
        ax1.set_title('兴奋权重矩阵 (XY平面投影)')
        plt.colorbar(im1, ax=ax1)

        # 显示抑制权重
        im2 = ax2.imshow(np.sum(self.GC_INHIB_WEIGHT, axis=2), cmap='hot')
        ax2.set_title('抑制权重矩阵 (XY平面投影)')
        plt.colorbar(im2, ax=ax2)

        plt.show()
