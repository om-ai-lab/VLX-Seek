# ODinW13 评估

[English](README.md) | 中文

`eval_odinw13.py` 调用 VLX-Seek 1.5 的检测接口，在 ODinW13 上计算 COCO bbox AP。运行环境需要 Python 3.10 或更高版本，以及 `pycocotools` 和 `tqdm`。

## 数据准备

`--data-root` 指向包含 `AerialMaritimeDrone`、`Aquarium`、`PascalVOC` 等子集目录的根目录。脚本读取 COCO JSON 标注和 `images[].file_name` 指向的图片，图片路径相对于标注文件所在目录。

评估使用 12 个子集的 `test` 和 PascalVOC 的 `valid`。其中 `pistols` 的测试标注位于 `pistols/export/test_annotations_without_background.json`。Aquarium 和 NorthAmericaMushrooms 的目录名支持空格和下划线。完整目录列表见 [脚本中的 `ODINW13`](eval_odinw13.py#L20)。[GLIP 数据下载](https://github.com/microsoft/GLIP)

## 运行评估

在仓库根目录执行以下命令，将接口地址和数据路径替换为实际值。

```bash
python -m pip install pycocotools tqdm
python scripts/eval/eval_odinw13.py \
  --endpoint https://your-server.example/v1/chat/completions \
  --data-root /path/to/odinw
```

| 参数                 | 用途                                                                                                      |
| -------------------- | --------------------------------------------------------------------------------------------------------- |
| `--endpoint`       | 必填，检测接口的完整 HTTP(S) 地址。                                                                       |
| `--model`          | 可选，接口的模型名称，默认使用脚本中的 `MODEL`（`vlx-seek-1.5-3b`）。                                 |
| `--prompt`         | 可选，检测提示词，默认为 `Detect all the instances of: {}.`。 |
| `--data-root`      | 必填，ODinW13 数据根目录。                                                                                |
| `--workers`        | 当前子集内的最大请求并发数，默认 `1`。                                                                  |
| `--timeout`        | HTTP 请求超时，默认 `120` 秒。                                                                          |
| `--image-base-url` | 可选，由接口访问的图片根 URL。脚本在其后拼接相对于 `--data-root` 的图片路径。默认使用 Base64 data URL。 |

接口需要 Bearer Token 时，设置 `VLX_SEEK_API_KEY` 环境变量。

## 请求与计分

- 每张图发送一次请求，`model` 使用 `--model` 的值，`temperature` 为 `0`，`bbox_list` 为 `[]`，由服务端生成候选框。
- 提示词中的每个 `{}` 都会替换为以 `; ` 拼接的子集类别名。例如 `--prompt '识别图中的这些类别：{}。'` 会在对应位置填入 `boat; car`。没有 `{}` 的提示词会原样发送。
- 脚本读取 `choices[0].result_bbox_list`，用 `label` 匹配类别，将原图像素坐标 `xmin`、`ymin`、`xmax`、`ymax` 转为 COCO 的 `[x, y, width, height]`。有 `score` 时使用该值排序，缺少 `score` 时使用 `1.0`。
- 每个子集单独计算 COCO bbox AP@[0.50:0.95]。总 mAP 是 13 个子集 AP 的等权平均，取值范围为 0 到 1。

终端的 `stderr` 显示各子集的进度条、首张图的请求体和响应体，以及最终分数汇总。日志中超过 32 个字符的 Base64 图片数据只显示前 32 个字符和总长度。最终 JSON 写入 `stdout`，其中 `model` 是请求使用的模型名，`mAP` 是总分，`per_subset_mAP` 是各子集的分数。
