# Profiling summary

## Environment

```
{
  "python": "3.14.4",
  "torch": "2.15.0+cu132",
  "cuda_available": true,
  "gpu": "NVIDIA GeForce RTX 3080 Ti",
  "cuda": "13.2",
  "gpu_mem_gib": 11.6,
  "nvidia_smi": "NVIDIA GeForce RTX 3080 Ti, 595.112.07, 12288 MiB"
}
```

## A. Throughput

| Size | Params | Batch | Method | Compile | ms/step | Samples/s | Peak MiB | Candidates/step | Error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xs | 403,456 | 1024 | standard | False | 4.67 | 219,287 | 224 | - |  |
| xs | 403,456 | 4096 | standard | False | 15.35 | 266,856 | 820 | - |  |
| xs | 403,456 | 16384 | standard | False | 58.36 | 280,725 | 3,203 | - |  |
| xs | 403,456 | 4096 | losshf | False | 29.01 | 141,200 | 820 | 13,107 |  |
| xs | 403,456 | 4096 | standard | True | 13.00 | 315,045 | 889 | - |  |
| s | 797,696 | 1024 | standard | False | 8.57 | 119,478 | 384 | - |  |
| s | 797,696 | 4096 | standard | False | 29.61 | 138,334 | 1,447 | - |  |
| s | 797,696 | 16384 | standard | False | 113.26 | 144,663 | 5,674 | - |  |
| s | 797,696 | 4096 | losshf | False | 55.64 | 73,619 | 1,447 | 13,107 |  |
| s | 797,696 | 4096 | standard | True | 25.49 | 160,671 | 1,514 | - |  |
| m | 3,168,256 | 1024 | standard | False | 17.85 | 57,365 | 773 | - |  |
| m | 3,168,256 | 4096 | standard | False | 64.73 | 63,283 | 2,878 | - |  |
| m | 3,168,256 | 16384 | standard | False | - | - | - | - | OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a total capacity of 11.63 GiB of which 1.53 GiB is free. Process 6813 has 44.66 MiB memory in use. Including non-PyTorch memory, this process  |
| m | 3,168,256 | 4096 | losshf | False | 119.00 | 34,421 | 2,878 | 13,107 |  |
| m | 3,168,256 | 4096 | standard | True | 57.27 | 71,521 | 3,015 | - |  |
| l | 10,653,696 | 1024 | standard | False | 38.44 | 26,642 | 1,696 | - |  |
| l | 10,653,696 | 4096 | standard | False | 143.58 | 28,527 | 6,224 | - |  |
| l | 10,653,696 | 16384 | standard | False | - | - | - | - | OutOfMemoryError: CUDA out of memory. Tried to allocate 204.00 MiB. GPU 0 has a total capacity of 11.63 GiB of which 219.94 MiB is free. Process 6813 has 44.66 MiB memory in use. Including non-PyTorch memory, this proc |
| l | 10,653,696 | 4096 | losshf | False | 307.18 | 13,334 | 6,224 | 14,609 |  |
| l | 10,653,696 | 4096 | standard | True | 128.05 | 31,988 | 6,446 | - |  |

## B. Learning check

| Run | Facts | beta | lr | Steps | Wall s | Accurate facts | Exact match | Bits/param | 2-bit limit (facts) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| uniform_lr0.0003 | 24,013 | 0.0 | 0.0003 | 3000 | 89.9 | 396 | 2,148 | 0.373 | 48,026 |
| uniform_lr0.001 | 24,013 | 0.0 | 0.001 | 3000 | 90.5 | 2,913 | 5,851 | 0.755 | 48,026 |
| uniform_lr0.003 | 24,013 | 0.0 | 0.003 | 3000 | 90.5 | 7,292 | 10,404 | 0.765 | 48,026 |
| zipf1_over_standard | 96,052 | 1.0 | 0.001 | 3000 | 91.5 | 2,853 | 3,862 | 0.219 | 48,026 |
| zipf1_over_losshf | 96,052 | 1.0 | 0.001 | 3000 | 1,524.1 | 1,176 | 1,226 | 0.000 | 48,026 |
| zipf1_over_soft_losshf | 96,052 | 1.0 | 0.001 | 3000 | 93.4 | 317 | 320 | 0.000 | 48,026 |
| zipf1_over_focal | 96,052 | 1.0 | 0.001 | 3000 | 93.2 | 2,418 | 4,587 | 0.278 | 48,026 |
| zipf1_over_invfreq | 96,052 | 1.0 | 0.001 | 3000 | 93.2 | 0 | 0 | 0.000 | 48,026 |

Learning curves (step, accurate facts, bits/param):

- uniform_lr0.0003: [(500, 0.0, 0.006), (1000, 0.0, 0.077), (1500, 2.9, 0.189), (2000, 58.7, 0.28), (2500, 200.6, 0.337), (3000, 396.2, 0.373)]
- uniform_lr0.001: [(500, 0.0, 0.01), (1000, 0.1, 0.183), (1500, 66.4, 0.412), (2000, 570.2, 0.579), (2500, 1756.1, 0.692), (3000, 2912.9, 0.755)]
- uniform_lr0.003: [(500, 0.0, 0.001), (1000, 0.0, 0.048), (1500, 233.8, 0.349), (2000, 1969.0, 0.569), (2500, 4937.8, 0.697), (3000, 7292.0, 0.765)]
- zipf1_over_standard: [(500, 68.5, 0.0), (1000, 378.0, 0.0), (1500, 961.9, 0.0), (2000, 1670.0, 0.061), (2500, 2371.6, 0.151), (3000, 2853.0, 0.219)]
- zipf1_over_losshf: [(500, 205.4, 0.0), (1000, 959.6, 0.0), (1500, 1051.4, 0.0), (2000, 1101.7, 0.0), (2500, 1165.1, 0.0), (3000, 1176.2, 0.0)]
- zipf1_over_soft_losshf: [(500, 168.3, 0.0), (1000, 234.2, 0.0), (1500, 257.4, 0.0), (2000, 284.3, 0.0), (2500, 309.1, 0.0), (3000, 317.0, 0.0)]
- zipf1_over_focal: [(500, 66.7, 0.0), (1000, 350.8, 0.0), (1500, 876.1, 0.027), (2000, 1428.2, 0.128), (2500, 2129.0, 0.206), (3000, 2418.2, 0.278)]
- zipf1_over_invfreq: [(500, 0.0, 0.0), (1000, 0.0, 0.0), (1500, 0.0, 0.0), (2000, 0.0, 0.0), (2500, 0.0, 0.0), (3000, 0.0, 0.0)]

## C. Concurrency

| Processes | Aggregate steps/s | Speedup vs 1 | Error |
| --- | --- | --- | --- |
| 1 | 31.8 | 1.00 |  |
| 2 | 29.5 | 0.93 |  |
| 4 | 29.7 | 0.93 |  |

Total profiling time: 39.6 min
