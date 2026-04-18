import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def detect_delimiter(file_path):
    """检测文件的分隔符"""
    with open(file_path, 'r') as f:
        first_line = f.readline().strip()
        if ',' in first_line:
            return ','
        return None  # 使用默认的空格分隔符


def plot_multiple_trajectories(file_paths, labels):
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    colors = ['b', 'r', 'g', 'c', 'm', 'y']

    for file_path, label, color in zip(file_paths, labels, colors):
        # 自动检测分隔符
        delimiter = detect_delimiter(file_path)
        # 读取数据
        try:
            data = np.loadtxt(file_path, delimiter=delimiter)
            x, y, z = data[:, 0], data[:, 1], data[:, 2]

            # 绘制轨迹
            ax.plot(x, y, z, color=color, label=label)
            # 标记起点和终点
            ax.scatter(x[0], y[0], z[0], c=color, marker='o', s=100)
            ax.scatter(x[-1], y[-1], z[-1], c=color, marker='s', s=100)

        except Exception as e:
            print(f"读取文件 {file_path} 时出错: {str(e)}")
            continue

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('3D Trajectories Comparison')
    ax.legend()
    ax.view_init(elev=30, azim=45)

    plt.show()


if __name__ == "__main__":
    # 文件路径列表
    file_paths = [
        r"D:\Python\NeuroSLAM_python\datasets\exp_map.txt",
        r"D:\Python\NeuroSLAM_python\datasets\exp_map_coords.txt",
        
    ]

    # 对应的标签
    labels = ['Experience Map', 'Experience Map Coords']

    # 绘制对比图
    plot_multiple_trajectories(file_paths, labels)
