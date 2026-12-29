# Inverse Render RL: 可验证的视觉物理推理最小原型

这个项目是一个最小概念验证：从合成光影图反演矩形环状遮挡体参数，重新渲染并自动计算误差。用来验证“像素 → 物理假设 → 重渲染 → 奖励”的闭环，不是完整 3D 逆渲染系统。

![demo](results/demo.png)

## 运行

pip install numpy scipy pillow matplotlib
python run_demo.py
python run_demo.py --n 20

## 输出

- results/demo.png：输入、重渲染、误差热力图
- results/metrics.csv：benchmark 明细
- results/summary.json：平均指标
- data/synth/：合成场景与真值（本地运行生成）

## 当前 benchmark（5 scenes）

- MSE ≈ 0.00043
- 几何尺寸误差 < 1 px
- 角度代理误差 ≈ 0.2°

## 真实图片示意

![real fit](results/real_fit.png)

python run_demo.py --image your_photo.jpg

真实图属于 OOD，建议先裁剪亮环区域。

## 限制

- 简化 2.5D 投影模型，不是完整物理渲染；
- 单图反演病态，参数可能不唯一；
- 下一步：可微渲染、3DGS、物理引擎、多奖励交叉验证。

## 真实案例与物理溯源

最初的光影图来自阳光斜射在一块挂在花岗岩墙面上的“事业兴”书法画框（红木色立体倒角漆框 + 玻璃面板）。

- **墙面现象**：中空圆角矩形亮环，下方两条亮带延伸到地面。
- **真实物理机制**：画框四周凸起的亮面倒角相当于环形镜面，将斜射阳光反射到阴影墙面形成亮边；中间玻璃/画芯反射方向不同，保持暗区；左右竖边框反射光继续向下投到地面，形成两条平行亮带。
- **逆渲染启示**：单张2D图具有病态歧义（环状漏光遮挡 vs 倒角框反射），仅靠2D拟合无法唯一判定，需要多视角、时序或实物溯源消歧。本仓库的2.5D环状模型是简化代理；真实v1需建模3D倒角法线、漆面镜面反射、玻璃与花岗岩粗糙漫反射。

![source frame](results/source_frame_shiyexing.jpg)

## 一句话

把视觉变成可验证的物理反演环境：让模型在“像素 → 物理假设 → 重渲染 → 奖励”的闭环里学会理解世界。
