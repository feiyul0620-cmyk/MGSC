<p align="center">
  <img src="assets/MGSC.png" width="144" height="144" alt="MGSC 图标">
</p>

<h1 align="center">MGSC</h1>

[English](README.md) · [模型结构](docs/model.md) · [数据格式](docs/data.md) · [默认配置](config.json)

MGSC 使用过去 30 天的观测，预测次日每个 1.5 km 网格中各类案件的数量。模型在 1.5、3、6 km 三个尺度上分别建图，融合地理位置、兴趣点、社会经济和历史计数四类信息。各尺度双向传递特征，再由共享的 Transformer 编码时间序列，输出计数分布及其期望。

仓库包含 PyTorch 实现、消融模型、训练和评测脚本，以及合成数据生成器。真实城市数据、权重和实验结果均未随仓库发布。

## 快速运行

参考环境为 Python 3.8.10、NumPy 1.20.3、PyTorch 2.4.1。在终端执行以下命令即可校验完整模型及全部消融。

```sh
git clone https://github.com/feiyul0620-cmyk/MGSC.git
cd MGSC
python3 -m pip install -r requirements.txt
python3 verify.py --ablations
```

校验默认在临时目录生成两套合成数据，使用 CPU 检查分批、学习率、层级映射、概率分布、损失、梯度和指标。可加 `--device cuda` 使用 GPU。

### 用合成数据完成一次训练和测试

```sh
python3 demo.py --out demo_data
python3 train.py train --city CHI --data-root demo_data --seed 42 --epochs 1 --device cpu --out smoke
python3 train.py test  --city CHI --data-root demo_data --seed 42 --device cpu --out smoke
```

打开 `smoke/MGSC/CHI/42/test.json` 查看评测输出。示例中的城市代号对应随机生成的输入，指标仅供检查流程。

## 使用自己的数据

按[输入格式](docs/data.md)将数据放入 `data/`。也可在训练和测试时用 `--data-root` 指向同一数据目录。下面的命令分别对两个城市、每城三个种子独立训练，再评测验证集选出的检查点。

```sh
python3 train.py train --city both --seed all
python3 train.py test  --city both --seed all
```

| 城市 | 代号 | `--seed all` 对应的种子 |
| --- | --- | --- |
| 芝加哥 | `CHI` | 5980、32271、35579 |
| 纽约 | `NYC` | 456、2024、10475 |

这两组种子来自探索性分析。开展新的配对比较时，可通过 `--seed` 指定事先确定的整数种子，让同城各模型使用相同的种子。

- 参考时间划分从 2022 年 1 月 1 日起预热 30 天。训练目标日为 2022 年 1 月 31 日至 2023 年 8 月 31 日，验证期为 2023 年 9 月，测试期为当年第四季度。每次预测都使用目标日之前 30 天的观测。
- 默认用 Adam 训练 60 轮。每轮将 578 个训练目标日乱序后均分成 19 批。前 20 轮学习率为 0.001，之后按余弦调度降至 0.00005。
- 默认优先使用 CUDA，支持 BF16 的 GPU 在训练时自动开启混合精度。可用 `--precision fp32` 或 `--device cpu` 调整。完整参数见 `python3 train.py --help`。

## 评测与输出

按验证集 MAE₊ + √MSE₊ 最低的轮次保留权重，同分取最早轮。各项[指标](mgsc/metrics.py)使用最细层的预测期望。

| `test.json` 字段 | 含义 |
| --- | --- |
| `pooled.mae_pos`、`pooled.mse_pos` | 全城真实计数大于零的样本上的平均绝对误差和均方误差 |
| `pooled.mape_pos_pct` | 同一批有案样本上的平均绝对百分比误差，单位为百分数 |
| `macro.f1` | 在全部样本上逐类计算 F1 并取算术平均。真实计数大于零为正，预测期望不低于 0.5 判正 |
| `pooled.mae_all`、`pooled.mse_all` | 包含零计数的全样本误差 |

完整模型写入 `runs/MGSC/<城市>/<种子>/`，消融模型写入 `runs/MGSC/ablations/<消融标识>/<城市>/<种子>/`。训练保存参数、逐轮日志、最佳验证记录和 `best.pt`。测试生成 `test.json` 和 `test.npz`，其中后者含预测值、真实标签、日期索引和类别名，请保存在本地。重复训练时请更换 `--out`，测试时使用对应目录。

## 消融

训练和测试传入相同的 `--variant`，默认为 `full`。详见[模型构建](mgsc/ablations.py)和[结构消融](mgsc/variants.py)。

| 标识 | 相对完整模型的变化 |
| --- | --- |
| `neighbor` | 对同类四邻域特征求均值 |
| `matrix` | 每层学习一张跨日共享的稠密图 |
| `single` | 仅使用最细网格 |
| `no_exchange` | 关闭跨层特征传递，保留一致性监督 |
| `scalar` | 改用标量回归 |
| `equal` | 四个图专家等权 |
| `no_graph` | 跳过层内图传播 |
| `dynamic_matrix` | 每层每天使用一张随输入变化的图 |
| `crime_mlp` | 仅编码计数，保留图先验 |
| `time_mean` | 用历史日均值替换时间编码和目标日读出 |
| `k1` | 保留零膨胀，使用单个泊松分量 |
