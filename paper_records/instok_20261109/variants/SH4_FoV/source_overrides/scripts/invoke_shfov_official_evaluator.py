#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Invoke the unmodified pinned SIU3R official evaluator on adapter output."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SIU3R_REPO = "/space/mawb/SIU3R"
SIU3R_COMMIT = "8ea80166be76854f938e90521f1a5b688b755c87"
SIU3R_PYTHON = "/space/mawb/SIU3R/.venv_gpu_v4/bin/python"


def evaluate(eval_path,*,device="cuda",segmentation=True,semantic_only=False,image_quality=True,depth_quality=True):
    # Official metric definitions unchanged; bounded per-window CPU RLE accumulation.
    sys.path.insert(0,SIU3R_REPO)
    import torch
    from src.config import EvaluatorCfg
    from src.evaluator import Evaluator
    from src.utils.scannet_constant import PANOPTIC_SEMANTIC2NAME,STUFF_CLASSES,THING_CLASSES
    from scripts.shfov_official_metrics import segmentation as stream_segmentation
    assert not semantic_only
    cfg=EvaluatorCfg(dataset_name='scannet',eval_context_miou=False,eval_context_pq=False,eval_context_map=False,eval_target_miou=False,eval_target_pq=False,eval_target_map=False,eval_image_quality=image_quality,eval_depth_quality=depth_quality,id2label=PANOPTIC_SEMANTIC2NAME,stuffs=STUFF_CLASSES,things=THING_CLASSES,device=device,eval_path=str(eval_path))
    e=Evaluator(cfg);e.setup();result=e.evaluate(Path(eval_path));del e
    if torch.cuda.is_available():torch.cuda.empty_cache()
    if segmentation:
        root=Path(eval_path);names=[p.name for p in root.iterdir() if p.is_dir() and (p/'target_seg_pred').is_dir()]
        result.update(stream_segmentation(root,names))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--recon-only",
        action="store_true",
        help="Image/depth quality metrics only (reconstruction-only predictions).",
    )
    parser.add_argument(
        "--semantic-only",
        action="store_true",
        help="Semantic mIoU only: disable panoptic and mAP so a semantic-only "
             "prediction directory cannot fabricate instance metrics.",
    )
    parser.add_argument("--no-image-depth", action="store_true",
                        help="Skip PSNR/SSIM/LPIPS and depth metrics (the semantic-only "
                             "prediction tree has no rgb/depth directories).")
    args = parser.parse_args()
    result = evaluate(
        args.eval_path, device=args.device, segmentation=not args.recon_only,
        semantic_only=args.semantic_only,
        image_quality=not args.no_image_depth,
        depth_quality=not args.no_image_depth,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(
            {
                "official_evaluator_used": True,
                "siu3r_repo": SIU3R_REPO,
                "siu3r_commit": SIU3R_COMMIT,
                "eval_path": str(args.eval_path),
                "result": result,
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
