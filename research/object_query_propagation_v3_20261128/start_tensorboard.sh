#!/bin/bash
set -euo pipefail
cd /space/mawb/object_query_propagation_v3_20261128
exec /space/mawb/object_guided_streaming_b2_20261126/shared_environment/bin/python -m tensorboard.main --logdir /space/mawb/object_query_propagation_v3_20261128/tensorboard --host 0.0.0.0 --port 6009 --load_fast=false --reload_interval 15
