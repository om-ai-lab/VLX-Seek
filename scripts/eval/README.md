# ODinW13 evaluation

English | [中文](README_zh.md)

`eval_odinw13.py` runs the VLX-Seek 1.5 detection API on ODinW13 and reports COCO bounding box AP. It requires Python 3.10 or later, `pycocotools`, and `tqdm`.

## Dataset layout

Set `--data-root` to the directory containing the subset folders, including `AerialMaritimeDrone`, `Aquarium`, and `PascalVOC`. The script reads COCO JSON annotations and resolves each `images[].file_name` relative to its annotation file's directory.

The evaluation uses the `test` split for 12 subsets and `valid` for PascalVOC. The `pistols` test annotations are at `pistols/export/test_annotations_without_background.json`. The script accepts either spaces or underscores in the Aquarium and NorthAmericaMushrooms directory names. [All annotation paths](eval_odinw13.py#L20) · [GLIP dataset downloads](https://github.com/microsoft/GLIP)

## Run the evaluation

From the repository root, replace the example endpoint and dataset path with yours.

```bash
python -m pip install pycocotools tqdm
python scripts/eval/eval_odinw13.py \
  --endpoint https://your-server.example/v1/chat/completions \
  --data-root /path/to/odinw
```

| Argument | Description |
| --- | --- |
| `--endpoint` | Required. Full HTTP(S) URL of the detection API. |
| `--model` | API model name. Defaults to the script's `MODEL` constant (`vlx-seek-1.5-3b`). |
| `--prompt` | Detection prompt. Defaults to `Detect all the instances of: {}.` |
| `--data-root` | Required. Root directory of the ODinW13 data. |
| `--workers` | Maximum number of concurrent requests within a subset. Defaults to `1`. |
| `--timeout` | HTTP request timeout in seconds. Defaults to `120`. |
| `--image-base-url` | Optional HTTP(S) base URL for images. The API must be able to reach it. The script appends the image path relative to `--data-root`. By default it sends images as Base64 data URLs. |

Set the `VLX_SEEK_API_KEY` environment variable if the endpoint requires a bearer token.

## Requests and metrics

- Each image gets one request with the selected model, `temperature` set to `0`, and `bbox_list` set to `[]` so the server generates proposals.
- Each `{}` in the prompt is replaced with the subset's category names joined by `; `. For example, `--prompt 'Find all objects in these categories: {}.'` inserts `boat; car` for a subset with those two categories. A prompt without `{}` is sent as written.
- It reads `choices[0].result_bbox_list`, matches each `label` to a dataset category, and converts original-image pixel coordinates to COCO `[x, y, width, height]`. It ranks detections by the returned `score` and uses `1.0` when the score is missing.
- It computes COCO bbox AP@[0.50:0.95] separately for each subset. Overall mAP is the unweighted mean of the 13 subset AP scores, on a 0–1 scale.

The progress bars, request and response bodies for the first image of each subset, and final score summary go to `stderr`. For Base64 image data longer than 32 characters, the log shows the first 32 characters and the total length. The JSON report goes to `stdout` and includes the requested `model`, overall `mAP`, and `per_subset_mAP` scores.
