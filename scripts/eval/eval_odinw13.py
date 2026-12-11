"""Evaluate the VLX-Seek 1.5 detection API on the 13 ODinW subsets."""

import argparse
import base64
import json
import math
import mimetypes
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stdout
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

from tqdm import tqdm

ODINW13 = {
    "AerialMaritimeDrone_large": "AerialMaritimeDrone/large/test/annotations_without_background.json",
    "Aquarium": "Aquarium/Aquarium Combined.v2-raw-1024.coco/test/annotations_without_background.json",
    "CottontailRabbits": "CottontailRabbits/test/annotations_without_background.json",
    "EgoHands_generic": "EgoHands/generic/test/annotations_without_background.json",
    "NorthAmericaMushrooms": (
        "NorthAmericaMushrooms/North American Mushrooms.v1-416x416.coco/"
        "test/annotations_without_background.json"
    ),
    "Packages": "Packages/Raw/test/annotations_without_background.json",
    "PascalVOC": "PascalVOC/valid/annotations_without_background.json",
    "Raccoon": "Raccoon/Raccoon.v2-raw.coco/test/annotations_without_background.json",
    "ShellfishOpenImages": "ShellfishOpenImages/raw/test/annotations_without_background.json",
    "VehiclesOpenImages": "VehiclesOpenImages/416x416/test/annotations_without_background.json",
    "pistols": "pistols/export/test_annotations_without_background.json",
    "pothole": "pothole/test/annotations_without_background.json",
    "thermalDogsAndPeople": "thermalDogsAndPeople/test/annotations_without_background.json",
}
MODEL = "vlx-seek-1.5-3b"
DEFAULT_PROMPT = "Detect all the instances of: {}."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="Full URL of the chat completion API.")
    parser.add_argument("--model", default=MODEL, help="API model name (default: %(default)s).")
    parser.add_argument(
        "--prompt", default=DEFAULT_PROMPT,
        help="Detection prompt. Each {} inserts the subset's class names (default: %(default)s).",
    )
    parser.add_argument(
        "--data-root", required=True, type=Path, help="Directory containing the ODinW13 subsets."
    )
    parser.add_argument(
        "--image-base-url",
        help="HTTP(S) URL serving --data-root. Defaults to sending images as data URLs.",
    )
    parser.add_argument("--timeout", type=float, default=120, help="HTTP timeout in seconds (default: 120).")
    parser.add_argument(
        "--workers", type=int, default=1, help="Maximum concurrent API requests (default: 1)."
    )
    args = parser.parse_args()
    for flag, value in (("--endpoint", args.endpoint), ("--image-base-url", args.image_base_url)):
        if value is not None:
            url = urlsplit(value)
            if url.scheme not in ("http", "https") or not url.netloc:
                parser.error(f"{flag} must be an absolute HTTP(S) URL.")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive number.")
    if args.workers < 1:
        parser.error("--workers must be a positive integer.")
    return args


def load_json(path: Path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def resolve_annotation_paths(data_root: Path) -> dict[str, Path]:
    paths = {}
    for name, relative_path in ODINW13.items():
        path = data_root / relative_path
        if " " in relative_path:
            copied_path = data_root / relative_path.replace(" ", "_")
            if copied_path.is_file():
                path = copied_path
        paths[name] = path
    return paths


def image_url(path: Path, data_root: Path, base_url: str | None) -> str:
    if base_url:
        relative_path = path.relative_to(data_root).as_posix()
        return f"{base_url.rstrip('/')}/{quote(relative_path)}"

    media_type, _ = mimetypes.guess_type(path.name)
    if media_type is None or not media_type.startswith("image/"):
        raise ValueError(f"Unsupported image file: {path}")
    image_data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{media_type};base64,{image_data}"


def detect(
    endpoint: str, url: str, prompt: str, timeout: float, *, first_image: bool, model: str = MODEL
) -> list[dict]:
    image_source = {"url": url}
    payload = {
        "model": model,
        "bbox_list": [],  # The API generates proposals for an empty list.
        "temperature": 0,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": image_source},
                {"type": "text", "text": prompt},
            ],
        }],
    }
    request_body = json.dumps(payload, ensure_ascii=False)
    request = Request(
        endpoint,
        data=request_body.encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    api_key = os.environ.get("VLX_SEEK_API_KEY")
    if api_key:
        request.add_unredirected_header("Authorization", f"Bearer {api_key}")

    if first_image:
        log_body = request_body
        if url.startswith("data:image/"):
            prefix, separator, image_data = url.partition(";base64,")
            if separator and len(image_data) > 32:
                image_source["url"] = f"{prefix}{separator}{image_data[:32]}... ({len(image_data)} chars)"
                log_body = json.dumps(payload, ensure_ascii=False)
        tqdm.write(f"Request body\n{log_body}", file=sys.stderr)
    try:
        with urlopen(request, timeout=timeout) as response:
            response_body = response.read()
    except HTTPError as exc:
        with exc:
            if first_image:
                error_body = exc.read().decode("utf-8", errors="replace")
                tqdm.write(f"Response body (HTTP {exc.code})\n{error_body}", file=sys.stderr)
        raise

    if first_image:
        tqdm.write(f"Response body\n{response_body.decode('utf-8', errors='replace')}", file=sys.stderr)
    result = json.loads(response_body)

    try:
        code = result.get("code", 200)
        if code != 200:
            raise ValueError(f"Detection API returned code {code}.")
        detections = result["choices"][0]["result_bbox_list"]
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        raise ValueError("Detection API response has no choices[0].result_bbox_list.") from exc
    if not isinstance(detections, list) or any(not isinstance(item, dict) for item in detections):
        raise ValueError("Detection API result_bbox_list must be an array of objects.")
    return detections


def normalize_label(label: str) -> str:
    return re.sub(r"[\s_-]+", " ", label.strip().casefold()).strip()


def coco_predictions(
    detections: list[dict], image_id: int, category_ids: dict[str, int]
) -> list[dict]:
    predictions = []
    for detection in detections:
        category_id = category_ids.get(normalize_label(detection["label"]))
        if category_id is None:
            continue
        xmin, ymin, xmax, ymax = (float(detection[key]) for key in ("xmin", "ymin", "xmax", "ymax"))
        width, height = xmax - xmin, ymax - ymin
        if not all(map(math.isfinite, (xmin, ymin, width, height))) or width <= 0 or height <= 0:
            continue

        score = detection.get("score")
        score = 1.0 if score is None else float(score)
        if not math.isfinite(score):
            raise ValueError(f"Invalid detection score: {score}")
        predictions.append({
            "image_id": image_id,
            "category_id": category_id,
            "bbox": [xmin, ymin, width, height],
            "score": score,
        })
    return predictions


def evaluate_subset(
    name: str, annotation_path: Path, args: argparse.Namespace, *, progress_label: str | None = None
) -> float:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    ground_truth = COCO()
    ground_truth.dataset = load_json(annotation_path)
    ground_truth.dataset.setdefault("info", {})
    # COCOeval uses annotation ID zero to represent an unmatched detection.
    for index, annotation in enumerate(ground_truth.dataset["annotations"], start=1):
        annotation["id"] = index
        annotation.setdefault("iscrowd", 0)
    ground_truth.createIndex()

    categories = ground_truth.dataset["categories"]
    category_ids = {normalize_label(category["name"]): category["id"] for category in categories}
    names = "; ".join(category["name"] for category in categories)
    prompt = getattr(args, "prompt", DEFAULT_PROMPT).replace("{}", names)
    images = sorted(ground_truth.dataset["images"], key=lambda image: image["id"])
    model = getattr(args, "model", MODEL)

    def evaluate_image(index: int, image: dict) -> list[dict]:
        filename = Path(image["file_name"])
        if filename.is_absolute() or ".." in filename.parts:
            raise ValueError(f"{name}, image {image['id']} has an invalid file_name: {filename}")
        path = annotation_path.parent / filename
        try:
            url = image_url(path, args.data_root, args.image_base_url)
            detections = detect(
                args.endpoint, url, prompt, args.timeout, first_image=index == 0, model=model
            )
            return coco_predictions(detections, image["id"], category_ids)
        except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
            raise RuntimeError(f"{name}, image {image['id']} ({path}): {exc}") from exc

    predictions = []
    with tqdm(
        total=len(images), desc=progress_label or name, unit="img", file=sys.stderr, dynamic_ncols=True
    ) as progress:
        if args.workers == 1:
            for index, image in enumerate(images):
                predictions.extend(evaluate_image(index, image))
                progress.update()
        else:
            predictions_by_index = {}
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = {
                    executor.submit(evaluate_image, index, image): index
                    for index, image in enumerate(images)
                }
                try:
                    for future in as_completed(futures):
                        predictions_by_index[futures[future]] = future.result()
                        progress.update()
                finally:
                    for future in futures:
                        future.cancel()

            # Preserve prediction order for repeatable scoring when confidences are equal.
            for index in range(len(images)):
                predictions.extend(predictions_by_index[index])

    if predictions:
        results = ground_truth.loadRes(predictions)
    else:
        # COCO.loadRes expects at least one prediction.
        results = COCO()
        results.dataset = {"images": images, "categories": categories, "annotations": []}
        results.createIndex()
    evaluator = COCOeval(ground_truth, results, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    mean_ap = float(evaluator.stats[0])
    if mean_ap < 0:
        raise ValueError(f"{name} has no evaluable ground-truth boxes.")
    return mean_ap


def main() -> None:
    args = parse_args()
    annotation_paths = resolve_annotation_paths(args.data_root)
    missing = [str(path) for path in annotation_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing ODinW13 annotations:\n" + "\n".join(missing))

    per_subset = {}
    subset_count = len(annotation_paths)
    with redirect_stdout(sys.stderr):
        for index, (name, path) in enumerate(annotation_paths.items(), start=1):
            per_subset[name] = evaluate_subset(
                name, path, args, progress_label=f"[{index}/{subset_count}] {name}"
            )

    metric = "COCO bbox AP@[0.50:0.95]"
    mean_ap = math.fsum(per_subset.values()) / subset_count
    name_width = max(map(len, per_subset))
    print(f"\nODinW13 results ({metric})", file=sys.stderr)
    for name, ap in per_subset.items():
        print(f"{name:<{name_width}}  {ap:.4f}", file=sys.stderr)
    print(f"{'Overall mAP':<{name_width}}  {mean_ap:.4f}", file=sys.stderr)

    print(json.dumps({
        "model": args.model,
        "dataset": "ODinW13",
        "metric": metric,
        "mAP": mean_ap,
        "per_subset_mAP": per_subset,
    }, indent=2))


if __name__ == "__main__":
    try:
        main()
    except ImportError as exc:
        sys.exit(f"Evaluation dependency missing: {exc}. Install pycocotools.")
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"Evaluation failed: {exc}")
