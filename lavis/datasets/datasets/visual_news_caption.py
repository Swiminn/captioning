"""
Visual News caption evaluation dataset.

This dataset reads a large JSON file (data.json) containing a flat list of
objects. Each object (sample) has at least the following fields observed in
`/home/user/suyoung/cap-pe-de/datasets/origin/data.json` (truncated preview):

  {
    "id": 97778,
    "caption": "Officers Lesley Zerebny and Jose Vega were killed",
    "topic": "law_crime",
    "source": "washington_post",
    "image_path": "./washington_post/images/0406/877.jpg",
    "article_path": "./washington_post/articles/97778.txt"
  }

We normalize these entries so that downstream captioning code (which expects
keys `image` and `image_id`, and optionally `caption`) can work seamlessly.

Design choices:
* We inherit from `CaptionEvalDataset` (evaluation-only) because current use
  case is evaluating a finetuned BLIP2 model on this dataset.
* We convert each sample in-place after `super().__init__` populates
  `self.annotation` via the generic loader in `BaseDataset`.
* `image` field becomes the relative path used by the base class for opening
  images (joined with `vis_root`). We strip any leading "./".
* We copy `id` -> `image_id` (string) for consistency with metric code.
* If a sample is missing a `caption` field we insert an empty string so that
  optional ground-truth export logic does not fail.

To use this dataset without creating a separate default config YAML you can
embed a `build_info` block directly inside a project YAML under the
`visual_news_caption` key, e.g.:

datasets:
  visual_news_caption:
    vis_processor:
      eval:
        name: blip_image_eval
        image_size: 364
    text_processor:
      eval:
        name: blip_caption
    build_info:
      annotations:
        test:
          storage: /home/user/suyoung/cap-pe-de/datasets/origin/data.json
      images:
        storage: /home/user/suyoung/cap-pe-de/datasets/origin

Leave `run.annotation_file` unset so that the evaluation task will auto-build
COCO-format ground truth from the dataset's annotation entries.
"""

import os
from typing import List, Dict, Any
from PIL import Image

from lavis.datasets.datasets.caption_datasets import CaptionEvalDataset


class VisualNewsCaptionEvalDataset(CaptionEvalDataset):
    """Evaluation dataset for Visual News captions."""

    def __init__(self, vis_processor, text_processor, vis_root, ann_paths: List[str]):
        super().__init__(vis_processor, text_processor, vis_root, ann_paths)
        # Normalize field names expected by downstream code.
        normalized: List[Dict[str, Any]] = []
        for ann in self.annotation:
            # Original keys: id, caption, image_path, topic, source, article_path
            img_rel = ann.get("image_path") or ann.get("image") or ""
            if img_rel.startswith("./"):
                img_rel = img_rel[2:]
            # Store back under key "image" (relative to vis_root)
            ann["image"] = img_rel

            # Standard image id key
            image_id = ann.get("image_id", ann.get("id"))
            if image_id is None:
                # Fallback to filename stem if id missing
                image_id = os.path.splitext(os.path.basename(img_rel))[0]
            ann["image_id"] = str(image_id)

            # Ensure caption key exists (some evaluation flows rely on it to
            # auto-generate GT file). If absent, insert empty string.
            if "caption" not in ann:
                ann["caption"] = ""

            normalized.append(ann)
        self.annotation = normalized

    def __getitem__(self, index):  # override only to adapt path usage cleanly
        ann = self.annotation[index]

        image_path = os.path.join(self.vis_root, ann["image"])  # already normalized
        image = Image.open(image_path).convert("RGB")
        image = self.vis_processor(image)

        return {
            "image": image,
            "image_id": ann["image_id"],
            "instance_id": ann["instance_id"],  # added automatically in BaseDataset
        }


# Optional: lightweight builder registration so this dataset can be referenced
# by name "visual_news_caption" without adding a dedicated defaults YAML file.
from lavis.common.registry import registry  # noqa: E402
from lavis.datasets.builders.base_dataset_builder import BaseDatasetBuilder  # noqa: E402


@registry.register_builder("visual_news_caption")
class VisualNewsCaptionBuilder(BaseDatasetBuilder):
  eval_dataset_cls = VisualNewsCaptionEvalDataset

  # Provide a dummy config dict pointing to a (non-existent) defaults YAML.
  # When using inline build_info inside a project YAML, the builder will be
  # constructed with that config instead, so this path is only a fallback.
  DATASET_CONFIG_DICT = {
    "default": "configs/datasets/visual_news/defaults_cap.yaml"
  }

  def _download_ann(self):  # override to allow configs without 'url'
    """Skip download logic when only local annotation storage paths are given.

    Base class asserts url list length == storage list length. Our config only
    specifies local storage paths, so we just check their existence.
    """
    import logging, os
    from lavis.common.registry import registry

    anns = self.config.build_info.annotations
    cache_root = registry.get_path("cache_root")
    for split, info in anns.items():
      storage = info.get("storage")
      if isinstance(storage, str):
        storage_paths = [storage]
      else:
        storage_paths = storage
      for p in storage_paths:
        full_path = p if os.path.isabs(p) else os.path.join(cache_root, p)
        if not os.path.exists(full_path):
          logging.warning(
            f"VisualNewsCaptionBuilder: expected annotation file '{full_path}' not found."
          )
    # No download attempt performed.

