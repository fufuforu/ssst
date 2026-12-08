# RIA 实验结果

状态：COMPLETED；1860 窗口；训练与评测全部完成收据通过。

B0 原权重；B0c 同预算语义继续训练；B1 重建隐空间；B2 局部 Child GS；B3 几何 NEW。

| 版本 | Online All6 PSNR | SSIM | mIoU | T-mIoU | T-SR | 固定状态 Existing | NEW P | NEW R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 25.28698 | 0.79668 | 0.48155 | 0.45400 | 0.84468 | 0.94544 | 0.49109 | 0.60692 |
| B0c | 25.28721 | 0.79669 | 0.48096 | 0.45668 | 0.84468 | 0.96337 | 0.56134 | 0.94969 |
| B1 | 25.28644 | 0.79668 | 0.48134 | 0.45665 | 0.84455 | 0.95994 | 0.55331 | 0.94654 |
| B2 | 25.28708 | 0.79668 | 0.48125 | 0.45681 | 0.84428 | 0.96185 | 0.55433 | 0.94654 |
| B3 | 25.27849 | 0.79653 | 0.47961 | 0.45251 | 0.83470 | 0.91454 | 0.44848 | 0.97170 |

## 三个研究问题

以下先依据固定候选/历史的配对差值，再结合闭环指标。95% 区间跨零时证据不足；单 seed 不构成最终方法有效性证明。

### 1. Spatial Token 隐空间是否改善关联

```json
{
  "fixed": {
    "existing_ID_accuracy": {
      "delta": -0.0034338038916443825,
      "scene_cluster_CI95": [
        -0.007329298062207645,
        0.00040123294128679976
      ],
      "scenes": 312
    },
    "NEW_precision": {
      "delta": -0.008029466433413512,
      "scene_cluster_CI95": [
        -0.023117624515756392,
        0.006394954111198927
      ],
      "scenes": 312
    },
    "NEW_recall": {
      "delta": -0.0031446540880503138,
      "scene_cluster_CI95": [
        -0.021823041738135998,
        0.015023075222461714
      ],
      "scenes": 312
    }
  },
  "closed": {
    "existing_ID_accuracy": {
      "delta": -0.0034338038916443825,
      "scene_cluster_CI95": [
        -0.007329298062207645,
        0.00040123294128679976
      ],
      "scenes": 312
    },
    "NEW_precision": {
      "delta": -0.008029466433413512,
      "scene_cluster_CI95": [
        -0.023117624515756392,
        0.006394954111198927
      ],
      "scenes": 312
    },
    "NEW_recall": {
      "delta": -0.0031446540880503138,
      "scene_cluster_CI95": [
        -0.021823041738135998,
        0.015023075222461714
      ],
      "scenes": 312
    }
  },
  "online_all6_delta": {
    "psnr": -0.0007762004824947155,
    "ssim": -7.963340769578942e-06,
    "mIoU": 0.00038782268511328155,
    "T_mIoU": -2.692464309067555e-05,
    "T_SR": -0.00013482540110554275
  },
  "performance_delta": {
    "context_step_seconds": 0.0019018169642697202,
    "peak_allocated_bytes": 0.0,
    "identity_parameter_bytes": 4491264.0,
    "deployment_peak_allocated_estimate_bytes": 4491264.0
  }
}
```

### 2. Child GS 是否进一步改善匹配

```json
{
  "fixed": {
    "existing_ID_accuracy": {
      "delta": 0.0019076688286913113,
      "scene_cluster_CI95": [
        -0.0007627910632871576,
        0.004731163262096832
      ],
      "scenes": 312
    },
    "NEW_precision": {
      "delta": 0.0010189849420431107,
      "scene_cluster_CI95": [
        -0.00810799155485527,
        0.010078103085553899
      ],
      "scenes": 312
    },
    "NEW_recall": {
      "delta": 0.0,
      "scene_cluster_CI95": [
        0.0,
        0.0
      ],
      "scenes": 312
    }
  },
  "closed": {
    "existing_ID_accuracy": {
      "delta": 0.0019076688286913113,
      "scene_cluster_CI95": [
        -0.0007627910632871576,
        0.004731163262096832
      ],
      "scenes": 312
    },
    "NEW_precision": {
      "delta": 0.0010189849420431107,
      "scene_cluster_CI95": [
        -0.00810799155485527,
        0.010078103085553899
      ],
      "scenes": 312
    },
    "NEW_recall": {
      "delta": 0.0,
      "scene_cluster_CI95": [
        0.0,
        0.0
      ],
      "scenes": 312
    }
  },
  "online_all6_delta": {
    "psnr": 0.0006389073573558335,
    "ssim": 5.972454838465424e-06,
    "mIoU": -9.14415044589445e-05,
    "T_mIoU": 0.00015464826314348645,
    "T_SR": -0.00026965080221119653
  },
  "performance_delta": {
    "context_step_seconds": 0.026042308842121997,
    "peak_allocated_bytes": 0.0,
    "identity_parameter_bytes": 1156.0,
    "deployment_peak_allocated_estimate_bytes": 1156.0
  }
}
```

### 3. 几何是否改善 NEW 判定

```json
{
  "fixed": {
    "existing_ID_accuracy": {
      "delta": -0.04731018695154521,
      "scene_cluster_CI95": [
        -0.05913558177810983,
        -0.03565765412748163
      ],
      "scenes": 312
    },
    "NEW_precision": {
      "delta": -0.10585175622181775,
      "scene_cluster_CI95": [
        -0.13757284702174985,
        -0.07653218440623727
      ],
      "scenes": 312
    },
    "NEW_recall": {
      "delta": 0.02515723270440251,
      "scene_cluster_CI95": [
        -0.00303218520609827,
        0.05671641791044779
      ],
      "scenes": 312
    }
  },
  "closed": {
    "existing_ID_accuracy": {
      "delta": -0.04731018695154521,
      "scene_cluster_CI95": [
        -0.05913558177810983,
        -0.03565765412748163
      ],
      "scenes": 312
    },
    "NEW_precision": {
      "delta": -0.10585175622181775,
      "scene_cluster_CI95": [
        -0.13757284702174985,
        -0.07653218440623727
      ],
      "scenes": 312
    },
    "NEW_recall": {
      "delta": 0.02515723270440251,
      "scene_cluster_CI95": [
        -0.00303218520609827,
        0.05671641791044779
      ],
      "scenes": 312
    }
  },
  "online_all6_delta": {
    "psnr": -0.008588448989350184,
    "ssim": -0.00015379042234475726,
    "mIoU": -0.001643410638042242,
    "T_mIoU": -0.004298767701184147,
    "T_SR": -0.009572603478495312
  },
  "performance_delta": {
    "context_step_seconds": -0.00036664345096326656,
    "peak_allocated_bytes": 0.0,
    "identity_parameter_bytes": 1284.0,
    "deployment_peak_allocated_estimate_bytes": 1284.0
  }
}
```

## 解释边界

- Two-context only: no long-term occlusion conclusions
- Exploratory single-seed continuation; capacity differs between arms
- Fixed-state history is predicted B0, not oracle history
- Reliable labels require correct class and IoU>=.5; unknowns explicitly excluded from identity truth
- Novel2 losses constant under freezing; original ID loss and coefficients retained
- Instrumented metrics and observer-free performance measured separately
- Geometry absence backs off; cannot claim all geometrically disjoint objects can be identified as NEW

所有阈值、正负结果与分母完整保留于 SUMMARY.json；没有基于正式集调参。T-SR 不等于正确跟踪率。
