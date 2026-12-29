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

## 一句话

把视觉变成可验证的物理反演环境：让模型在“像素 → 物理假设 → 重渲染 → 奖励”的闭环里学会理解世界。
