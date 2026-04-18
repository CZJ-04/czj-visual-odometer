
import neuroSLAM_ch1 as neuroSLAM
import matplotlib.pyplot as plt
import os
import numpy as np
import re


# 自然排序函数，用于按文件名中的数字排序
def natural_key(filename):
    return [
        int(text) if text.isdigit() else text
        for text in re.split(r'(\d+)', filename)
    ]


# 加载图片
def load_image(image_path):
    img_list = []
    # 按自然排序加载文件夹中的图片
    image_files = sorted([
        f for f in os.listdir(image_path)
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
    ],
                         key=natural_key)
    for img_name in image_files:
        img_list.append(os.path.join(image_path, img_name))
    return img_list


def main():
    # 图片文件夹路径（确保路径无中文）
    image_path = r"D:\Python\NeuroSLAM\NeuroSLAM_python\mydata_mov5"
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image path does not exist: {image_path}")

    # 加载图片
    image_source_list = load_image(image_path)
    print(f"Loaded {len(image_source_list)} images from {image_path}")

    # 初始化 NeuroSLAM
    driver = neuroSLAM.neuroSLAM(image_source_list)
    odos = []
    exps = []

    n_steps = 400
    ########################################################################
    for i in range(n_steps):
        print("正在处理第" + str(i + 1) + "帧图像......")
        # do a time step of the simulation
        driver.evolve()

        # query some values for plotting
        im = driver.current_image
        emap = driver.experience_map
        gc_max = driver.current_grid_cell
        hdc_max = driver.current_hdc_cell

        odo = driver.current_odo
        odos.append([odo[0], odo[1], odo[2]])

    for i in range(len(emap.exps)):
        exp = [emap.exps[i].x_exp, emap.exps[i].y_exp, emap.exps[i].z_exp]
        exps.append(exp)

    # 绘制Odometry轨迹
    fig = plt.figure(figsize=(14, 14), dpi=100)
    ax1 = fig.add_subplot(121, projection='3d')
    odos = np.array(odos)
    np.savetxt("./datasets/odo_map.txt", odos)
    x1 = odos[:, 0]
    y1 = odos[:, 1]
    z1 = odos[:, 2]
    ax1.scatter(x1, y1, z1, label='Trajectory')
    # 标记起始点（红色）
    ax1.scatter(x1[0], y1[0], z1[0], color='red', s=100, label='Start')
    # 标记结束点（蓝色）
    ax1.scatter(x1[-1], y1[-1], z1[-1], color='blue', s=100, label='End')
    ax1.set_title('Odometry')
    ax1.legend()

    # 绘制Experience Map轨迹
    ax2 = fig.add_subplot(122, projection='3d')
    exps = np.array(exps)
    np.savetxt("./datasets/exp_map.txt", exps)
    x2 = exps[:, 0]
    y2 = exps[:, 1]
    z2 = exps[:, 2]
    ax2.scatter(x2, y2, z2, label='Trajectory')
    # 标记起始点（红色）
    ax2.scatter(x2[0], y2[0], z2[0], color='red', s=100, label='Start')
    # 标记结束点（蓝色）
    ax2.scatter(x2[-1], y2[-1], z2[-1], color='blue', s=100, label='End')
    ax2.set_title('Experience Map')
    ax2.legend()
    plt.show()


if __name__ == "__main__":
    main()
