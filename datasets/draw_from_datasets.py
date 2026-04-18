# -*- coding: utf-8 -*-
# @Time : 2023/3/14 16:42
# @Author : xiao cong
# @Description :

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

exps = np.loadtxt(r"D:\Python\NeuroSLAM\NeuroSLAM_python\datasets\exp_map.txt")
odos = np.loadtxt(r"D:\Python\NeuroSLAM\NeuroSLAM_python\datasets\odo_map.txt")

fig = plt.figure(figsize=(14, 14), dpi=100)


# 创建颜色映射
def create_colormap(points):
    # 根据点的数量创建归一化的颜色值
    colors = cm.viridis(np.linspace(0, 1, len(points)))
    return colors


ax1 = fig.add_subplot(121, projection='3d')
x1 = np.round(odos[:, 0], 2)
y1 = np.round(odos[:, 1], 2)
z1 = np.round(odos[:, 2], 2)

# 使用颜色映射绘制路径
colors1 = create_colormap(x1)
for i in range(len(x1) - 1):
    ax1.plot(x1[i:i + 2], y1[i:i + 2], z1[i:i + 2], color=colors1[i])

# 绘制起始点（红色）并添加标注
ax1.scatter(x1[0], y1[0], z1[0], c='red', marker='o', s=100)
ax1.text(x1[0], y1[0], z1[0], 'Start', fontsize=10)
# 绘制结束点（蓝色）并添加标注
ax1.scatter(x1[-1], y1[-1], z1[-1], c='blue', marker='o', s=100)
ax1.text(x1[-1], y1[-1], z1[-1], 'Final', fontsize=10)
# 添加坐标轴标签
ax1.set_xlabel('X')
ax1.set_ylabel('Y')
ax1.set_zlabel('Z')
ax1.view_init(elev=30, azim=45)
plt.title('Odometry')

ax2 = fig.add_subplot(122, projection='3d')
x2 = np.round(exps[:, 0], 2)
y2 = np.round(exps[:, 1], 2)
z2 = np.round(exps[:, 2], 2)

# 使用颜色映射绘制路径
colors2 = create_colormap(x2)
for i in range(len(x2) - 1):
    ax2.plot(x2[i:i + 2], y2[i:i + 2], z2[i:i + 2], color=colors2[i])

# 绘制起始点（红色）并添加标注
ax2.scatter(x2[0], y2[0], z2[0], c='red', marker='o', s=100)
ax2.text(x2[0], y2[0], z2[0], 'Start', fontsize=10)
# 绘制结束点（蓝色）并添加标注
ax2.scatter(x2[-1], y2[-1], z2[-1], c='blue', marker='o', s=100)
ax2.text(x2[-1], y2[-1], z2[-1], 'Final', fontsize=10)
# 添加坐标轴标签
ax2.set_xlabel('X')
ax2.set_ylabel('Y')
ax2.set_zlabel('Z')
ax2.view_init(elev=30, azim=45)
plt.title('Experience Map')

# 添加颜色条
norm = plt.Normalize(0, len(x1))
sm = plt.cm.ScalarMappable(cmap=cm.viridis, norm=norm)
sm.set_array([])
plt.colorbar(sm, ax=ax1, label='Trajectory Progress')
plt.colorbar(sm, ax=ax2, label='Trajectory Progress')

plt.show()
