### Correctness

| Run | Verdict and job | Digest of ids and exact scores | Same on both |
|---|---|---|---|
| all small checks | aarch64: PASS, check-aarch64-cortex-a76<br>aarch64: PASS, check-aarch64-cortex-x925-a725<br>x86_64: PASS, check-x86_64-epyc-7b12-first<br>x86_64: PASS, check-x86_64-epyc-7b12-second | 52dc959f4f18d7f2 | yes |
| MiniLM, 384, 677,305 vectors, 1000 queries | aarch64: PASS, exactness-aarch64-minilm384<br>x86_64: PASS, exactness-x86_64-minilm384 | f8b925d831e45f89 | yes |
| MiniLM, 384, 100,000 vectors, 1000 queries | aarch64: PASS, exactness-aarch64-minilm384<br>x86_64: PASS, exactness-x86_64-minilm384 | 39f1eb1ce9d7014b | yes |
| nomic, 768, 1,344,643 vectors, 1000 queries | aarch64: PASS, exactness-aarch64-nomic768 | 62676c2bf48e461b |  |
| nomic, 768, 400,000 vectors, 1000 queries | aarch64: PASS, exactness-aarch64-nomic768<br>x86_64: PASS, exactness-x86_64-nomic768 | e2ae1c90b578a215 | yes |
| nomic, 768, 100,000 vectors, 1000 queries | aarch64: PASS, exactness-aarch64-nomic768<br>x86_64: PASS, exactness-x86_64-nomic768 | ddf35748e3a64d72 | yes |
| mxbai, 1024, 769,382 vectors, 1000 queries | aarch64: PASS, exactness-aarch64-mxbai1024 | 5cf0d7bf7b581026 |  |
| mxbai, 1024, 300,000 vectors, 1000 queries | aarch64: PASS, exactness-aarch64-mxbai1024<br>x86_64: PASS, exactness-x86_64-mxbai1024 | cda83d9853195d4d | yes |
| mxbai, 1024, 100,000 vectors, 1000 queries | aarch64: PASS, exactness-aarch64-mxbai1024<br>x86_64: PASS, exactness-x86_64-mxbai1024 | 377b3248c883ca54 | yes |
| ada-002, 1536, 999,000 vectors, 1000 queries | aarch64: PASS, exactness-aarch64-ada1536 | 78f7b58abdb10126 |  |
| ada-002, 1536, 200,000 vectors, 1000 queries | aarch64: PASS, exactness-aarch64-ada1536<br>x86_64: PASS, exactness-x86_64-ada1536 | 2ea76262845338ac | yes |
| ada-002, 1536, 100,000 vectors, 1000 queries | aarch64: PASS, exactness-aarch64-ada1536<br>x86_64: PASS, exactness-x86_64-ada1536 | 49f37c09b04041f7 | yes |
| 64 clusters, 384, 200,000 vectors, 1000 queries | aarch64: PASS, exactness-aarch64-mxbai1024<br>x86_64: PASS, exactness-x86_64-mxbai1024 | ba0715ee11936907 | yes |
| isotropic, 384, 200,000 vectors, 1000 queries | aarch64: PASS, exactness-aarch64-minilm384<br>x86_64: PASS, exactness-x86_64-minilm384 | e01a1adf1b5728d6 | yes |
| isotropic, 1536, 100,000 vectors, 1000 queries | aarch64: PASS, exactness-aarch64-nomic768<br>x86_64: PASS, exactness-x86_64-nomic768 | 8af093fc726bd6c0 | yes |

### AMD EPYC 7B12, AVX2: many queries at once

Milliseconds per query.

| Data | Vectors | k | Threads | certvec | FP32 product | FP32 product, BLAS | INT8 product | Fastest | Job |
|---|---|---|---|---|---|---|---|---|---|
| MiniLM, 384 | 677,305 | 1 | 1 | 1.37 | 6.44 (4.70x, 4.46 to 4.83) | 8.12 (5.88x, 5.68 to 6.07) | 2.45 (1.78x, 1.70 to 1.83) | certvec | timing-minilm384-many-queries |
| MiniLM, 384 | 677,305 | 10 | 1 | 1.54 | 6.49 (4.14x, 3.89 to 4.27) | 8.24 (5.31x, 5.00 to 5.40) | 2.49 (1.61x, 1.53 to 1.65) | certvec | timing-minilm384-many-queries |
| MiniLM, 384 | 677,305 | 100 | 1 | 2.28 | 6.65 (2.92x, 2.89 to 3.00) | 8.47 (3.69x, 3.58 to 3.77) | 2.86 (1.26x, 1.23 to 1.29) | certvec | timing-minilm384-many-queries |
| MiniLM, 384 | 677,305 | 10 | 16 | 0.26 | 1.05 (4.01x, 3.78 to 4.22) | 1.31 (4.85x, 4.67 to 5.33) | 0.43 (1.64x, 1.50 to 1.78) | certvec | timing-minilm384-many-queries |
| MiniLM, 384 | 100,000 | 10 | 1 | 0.33 | 0.95 (2.88x, 2.79 to 2.90) | 1.20 (3.64x, 3.50 to 3.73) | 0.39 (1.20x, 1.16 to 1.23) | certvec | timing-minilm384-one-query |
| MiniLM, 384 | 100,000 | 10 | 16 | 0.044 | 0.14 (3.09x, 2.68 to 3.23) | 0.16 (3.73x, 3.02 to 4.24) | 0.056 (1.27x, 1.08 to 1.30) | certvec | timing-minilm384-one-query |
| nomic, 768 | 400,000 | 1 | 1 | 1.01 | 7.13 (7.02x, 6.94 to 7.20) | 8.82 (8.70x, 8.55 to 9.00) | 2.89 (2.84x, 2.80 to 2.90) | certvec | timing-nomic768-many-queries |
| nomic, 768 | 400,000 | 10 | 1 | 1.18 | 7.16 (6.10x, 5.99 to 6.23) | 8.78 (7.47x, 7.28 to 7.53) | 3.01 (2.54x, 2.50 to 2.60) | certvec | timing-nomic768-many-queries |
| nomic, 768 | 400,000 | 100 | 1 | 1.88 | 7.31 (3.92x, 3.84 to 3.95) | 8.98 (4.78x, 4.69 to 4.86) | 3.53 (1.90x, 1.85 to 1.90) | certvec | timing-nomic768-many-queries |
| nomic, 768 | 400,000 | 10 | 16 | 0.15 | 1.17 (7.66x, 6.97 to 8.12) | 1.26 (8.20x, 7.76 to 8.53) | 0.38 (2.54x, 2.31 to 2.68) | certvec | timing-nomic768-many-queries |
| nomic, 768 | 100,000 | 10 | 1 | 0.41 | 1.81 (4.44x, 4.26 to 4.46) | 2.24 (5.43x, 5.20 to 5.72) | 0.82 (2.01x, 1.99 to 2.05) | certvec | timing-nomic768-one-query |
| nomic, 768 | 100,000 | 10 | 16 | 0.054 | 0.30 (5.78x, 4.78 to 6.10) | 0.33 (5.92x, 5.03 to 6.41) | 0.11 (2.07x, 1.84 to 2.25) | certvec | timing-nomic768-one-query |
| mxbai, 1024 | 300,000 | 1 | 1 | 0.91 | 8.06 (8.84x, 8.61 to 9.05) | 8.70 (9.52x, 9.29 to 9.78) | 2.85 (3.13x, 3.06 to 3.24) | certvec | timing-mxbai1024-many-queries |
| mxbai, 1024 | 300,000 | 10 | 1 | 1.01 | 8.05 (7.97x, 7.78 to 8.13) | 8.74 (8.67x, 8.43 to 8.81) | 2.93 (2.92x, 2.86 to 2.98) | certvec | timing-mxbai1024-many-queries |
| mxbai, 1024 | 300,000 | 100 | 1 | 1.85 | 8.43 (4.58x, 4.38 to 4.67) | 9.08 (4.95x, 4.77 to 5.04) | 3.69 (1.99x, 1.93 to 2.06) | certvec | timing-mxbai1024-many-queries |
| mxbai, 1024 | 300,000 | 10 | 16 | 0.14 | 1.50 (11.05x, 10.62 to 11.66) | 1.28 (9.62x, 9.01 to 10.27) | 0.40 (2.94x, 2.77 to 3.22) | certvec | timing-mxbai1024-many-queries |
| mxbai, 1024 | 100,000 | 10 | 1 | 0.44 | 2.70 (6.19x, 5.89 to 6.31) | 2.95 (6.69x, 6.55 to 6.93) | 1.05 (2.44x, 2.38 to 2.51) | certvec | timing-mxbai1024-one-query |
| mxbai, 1024 | 100,000 | 10 | 16 | 0.075 | 0.53 (7.36x, 6.11 to 7.96) | 0.47 (6.38x, 5.92 to 7.83) | 0.15 (2.17x, 1.88 to 2.32) | certvec | timing-mxbai1024-one-query |
| ada-002, 1536 | 200,000 | 1 | 1 | 0.78 | 8.19 (10.37x, 10.25 to 10.73) | 8.79 (11.22x, 10.99 to 11.46) | 3.55 (4.56x, 4.46 to 4.64) | certvec | timing-ada1536-many-queries |
| ada-002, 1536 | 200,000 | 10 | 1 | 1.03 | 8.17 (7.87x, 7.44 to 8.01) | 8.76 (8.38x, 7.94 to 8.54) | 5.33 (5.14x, 4.76 to 5.28) | certvec | timing-ada1536-many-queries |
| ada-002, 1536 | 200,000 | 100 | 1 | 1.94 | 8.34 (4.30x, 4.24 to 4.39) | 8.83 (4.59x, 4.44 to 4.74) | 10.0 (5.17x, 5.04 to 5.27) | certvec | timing-ada1536-many-queries |
| ada-002, 1536 | 200,000 | 10 | 16 | 0.17 | 1.16 (6.93x, 6.50 to 7.27) | 1.27 (7.38x, 6.61 to 8.07) | 0.89 (5.20x, 4.87 to 5.54) | certvec | timing-ada1536-many-queries |
| ada-002, 1536 | 100,000 | 10 | 1 | 0.62 | 4.13 (6.59x, 6.48 to 6.69) | 4.35 (7.05x, 6.87 to 7.10) | 3.28 (5.27x, 5.14 to 5.44) | certvec | timing-ada1536-one-query |
| ada-002, 1536 | 100,000 | 10 | 16 | 0.11 | 0.59 (5.59x, 5.34 to 5.91) | 0.62 (5.78x, 5.18 to 6.55) | 0.53 (4.94x, 4.30 to 5.17) | certvec | timing-ada1536-one-query |
| isotropic, 384 | 200,000 | 10 | 1 | 0.90 | 1.89 (2.09x, 2.06 to 2.13) | 2.36 (2.63x, 2.58 to 2.70) | 0.78 (0.87x, 0.86 to 0.89) | INT8 product | timing-minilm384-one-query |
| 64 clusters, 384 | 200,000 | 10 | 1 | 0.56 | 3.35 (5.92x, 5.45 to 6.30) | 4.25 (7.53x, 6.53 to 7.80) | 1.52 (2.73x, 2.51 to 2.97) | certvec | timing-mxbai1024-one-query |
| isotropic, 384 | 200,000 | 10 | 16 | 0.12 | 0.27 (2.25x, 2.16 to 2.40) | 0.33 (2.76x, 2.63 to 2.87) | 0.11 (0.90x, 0.86 to 1.04) | undecided | timing-minilm384-one-query |
| 64 clusters, 384 | 200,000 | 10 | 16 | 0.058 | 0.39 (6.75x, 5.39 to 7.26) | 0.48 (8.35x, 6.90 to 9.26) | 0.18 (3.02x, 2.69 to 3.46) | certvec | timing-mxbai1024-one-query |
| isotropic, 1536 | 100,000 | 10 | 1 | 3.56 | 4.13 (1.17x, 1.13 to 1.19) | 4.42 (1.22x, 1.22 to 1.28) | 1.83 (0.52x, 0.51 to 0.54) | INT8 product | timing-nomic768-one-query |
| isotropic, 1536 | 100,000 | 10 | 16 | 0.54 | 0.65 (1.17x, 1.09 to 1.30) | 0.70 (1.30x, 1.22 to 1.40) | 0.30 (0.55x, 0.50 to 0.58) | INT8 product | timing-nomic768-one-query |

### AMD EPYC 7B12, AVX2: one query at a time, one thread

Milliseconds per query.

| Data | Vectors | k | certvec | FP32 scan | INT8 screen | FP16 scan | IVF, triangle inequality | Cauchy-Schwarz | Fastest | Job |
|---|---|---|---|---|---|---|---|---|---|---|
| MiniLM, 384 | 677,305 | 10 | 4.94 | 89.9 (18.40x, 17.28 to 18.81) | 24.2 (4.95x, 4.62 to 5.26) |  |  |  | certvec | timing-minilm384-one-query |
| MiniLM, 384 | 677,305 | 10 | 4.85 |  |  | 32.3 (6.65x, 6.42 to 6.83) |  |  | certvec | timing-minilm384-one-query |
| MiniLM, 384 | 677,305 | 10 | 5.00 |  |  |  | 59.1 (11.70x, 11.12 to 12.29) |  | certvec | timing-minilm384-one-query |
| MiniLM, 384 | 677,305 | 10 | 5.00 |  |  |  |  | 89.3 (17.81x, 16.87 to 18.60) | certvec | timing-minilm384-one-query |
| MiniLM, 384 | 100,000 | 10 | 0.81 | 13.6 (16.89x, 15.15 to 19.13) | 3.32 (4.11x, 3.75 to 4.67) | 5.03 (5.99x, 5.54 to 7.26) | 8.47 (10.65x, 9.94 to 11.91) | 13.1 (15.96x, 14.56 to 18.20) | certvec | timing-minilm384-one-query |
| nomic, 768 | 400,000 | 10 | 4.04 | 83.5 (20.66x, 19.48 to 21.77) | 22.9 (5.60x, 5.26 to 5.91) |  |  |  | certvec | timing-nomic768-one-query |
| nomic, 768 | 400,000 | 10 | 3.98 |  |  | 46.6 (11.62x, 11.14 to 12.43) |  |  | certvec | timing-nomic768-one-query |
| nomic, 768 | 400,000 | 10 | 4.21 |  |  |  | 67.5 (16.02x, 14.41 to 16.69) |  | certvec | timing-nomic768-one-query |
| nomic, 768 | 400,000 | 10 | 4.05 |  |  |  |  | 36.6 (8.95x, 8.60 to 9.26) | certvec | timing-nomic768-one-query |
| nomic, 768 | 100,000 | 10 | 1.55 | 21.1 (13.88x, 13.12 to 15.08) | 6.57 (4.15x, 3.98 to 4.61) | 11.5 (7.35x, 6.88 to 8.27) | 17.0 (11.39x, 10.48 to 12.37) | 10.7 (6.98x, 6.63 to 7.69) | certvec | timing-nomic768-one-query |
| mxbai, 1024 | 300,000 | 10 | 3.41 | 73.5 (21.55x, 20.55 to 22.70) | 26.0 (7.62x, 7.14 to 7.98) |  |  |  | certvec | timing-mxbai1024-one-query |
| mxbai, 1024 | 300,000 | 10 | 3.42 |  |  | 41.8 (12.03x, 10.52 to 13.20) |  |  | certvec | timing-mxbai1024-one-query |
| mxbai, 1024 | 300,000 | 10 | 3.44 |  |  |  | 67.7 (19.93x, 18.95 to 20.43) |  | certvec | timing-mxbai1024-one-query |
| mxbai, 1024 | 300,000 | 10 | 3.31 |  |  |  |  | 38.8 (11.70x, 11.51 to 12.20) | certvec | timing-mxbai1024-one-query |
| mxbai, 1024 | 100,000 | 10 | 2.22 | 38.6 (18.21x, 16.76 to 20.05) | 14.2 (6.57x, 6.14 to 7.50) | 20.2 (9.31x, 8.91 to 10.36) | 33.6 (15.88x, 14.80 to 17.28) | 20.7 (9.89x, 8.90 to 10.80) | certvec | timing-mxbai1024-one-query |
| ada-002, 1536 | 200,000 | 10 | 4.42 | 72.2 (16.47x, 16.00 to 17.25) | 21.8 (5.04x, 4.79 to 5.20) |  |  |  | certvec | timing-ada1536-one-query |
| ada-002, 1536 | 200,000 | 10 | 4.19 |  |  | 48.2 (11.53x, 11.28 to 11.85) |  |  | certvec | timing-ada1536-one-query |
| ada-002, 1536 | 200,000 | 10 | 4.48 |  |  |  | 67.6 (15.16x, 14.67 to 15.87) |  | certvec | timing-ada1536-one-query |
| ada-002, 1536 | 200,000 | 10 | 4.25 |  |  |  |  | 33.0 (7.75x, 7.29 to 8.05) | certvec | timing-ada1536-one-query |
| ada-002, 1536 | 100,000 | 10 | 5.04 | 36.4 (7.35x, 6.90 to 7.64) | 11.0 (2.16x, 2.00 to 2.37) | 22.4 (4.51x, 4.21 to 4.71) | 33.7 (6.71x, 6.26 to 6.94) | 17.1 (3.40x, 3.13 to 3.54) | certvec | timing-ada1536-one-query |
| isotropic, 384 | 200,000 | 10 | 10.2 | 27.3 (2.67x, 2.61 to 2.70) | 6.77 (0.67x, 0.64 to 0.70) | 10.3 (1.01x, 0.95 to 1.07) | 17.2 (1.70x, 1.61 to 1.75) | 22.1 (2.17x, 2.10 to 2.23) | INT8 screen | timing-minilm384-one-query |
| 64 clusters, 384 | 200,000 | 10 | 0.85 | 26.4 (30.48x, 29.30 to 33.46) | 7.07 (8.40x, 7.79 to 8.82) | 10.2 (11.87x, 11.50 to 13.23) | 0.57 (0.67x, 0.63 to 0.72) | 28.9 (34.69x, 32.72 to 38.03) | IVF, triangle inequality | timing-mxbai1024-one-query |
| isotropic, 1536 | 100,000 | 10 | 16.0 | 38.7 (2.41x, 2.36 to 2.50) | 12.6 (0.79x, 0.74 to 0.84) | 22.1 (1.37x, 1.33 to 1.44) | 34.8 (2.20x, 2.11 to 2.27) | 43.4 (2.71x, 2.62 to 2.80) | INT8 screen | timing-nomic768-one-query |

### Every case in which another exact method is faster

| Machine | Mode | Threads | Data | Vectors | k | Faster method | Time / certvec |
|---|---|---|---|---|---|---|---|
| AMD EPYC 7B12, AVX2 | batch | 1 | isotropic, 384 | 200,000 | 10 | INT8 product | 0.87, 0.86 to 0.89 |
| AMD EPYC 7B12, AVX2 | single | 1 | isotropic, 384 | 200,000 | 10 | INT8 screen | 0.67, 0.64 to 0.70 |
| AMD EPYC 7B12, AVX2 | single | 1 | 64 clusters, 384 | 200,000 | 10 | IVF, triangle inequality | 0.67, 0.63 to 0.72 |
| AMD EPYC 7B12, AVX2 | batch | 1 | isotropic, 1536 | 100,000 | 10 | INT8 product | 0.52, 0.51 to 0.54 |
| AMD EPYC 7B12, AVX2 | batch | 16 | isotropic, 1536 | 100,000 | 10 | INT8 product | 0.55, 0.50 to 0.58 |
| AMD EPYC 7B12, AVX2 | single | 1 | isotropic, 1536 | 100,000 | 10 | INT8 screen | 0.79, 0.74 to 0.84 |

### Cells won

| Machine | Mode | certvec | other exact method | undecided |
|---|---|---|---|---|
| AMD EPYC 7B12, AVX2 | batch | 26 | 3 | 1 |
| AMD EPYC 7B12, AVX2 | single | 20 | 3 | 0 |

### AMD EPYC 7B12, AVX2: approximate search on MiniLM, 384, 677,305 vectors, k = 10

One thread, 100 queries, job approximate-search-timing. Only certvec is certified. The other methods rank in FP32 and guarantee nothing, even where they found every result of these queries.

| Method | Setting | Recall | Queries answered completely | ms per query | Time / certvec |
|---|---|---|---|---|---|
| certvec | exact | 100.00 % | 100 % | 4.30 | 1.00 |
| inverted file | probes 1 | 48.40 % | 11 % | 0.12 | 0.03 |
| inverted file | probes 2 | 65.50 % | 25 % | 0.21 | 0.05 |
| inverted file | probes 4 | 77.20 % | 36 % | 0.37 | 0.08 |
| inverted file | probes 8 | 87.50 % | 51 % | 0.70 | 0.16 |
| inverted file | probes 16 | 92.40 % | 64 % | 1.35 | 0.31 |
| inverted file | probes 32 | 95.90 % | 76 % | 2.60 | 0.60 |
| inverted file | probes 64 | 98.10 % | 86 % | 4.96 | 1.16 |
| inverted file | probes 128 | 99.10 % | 91 % | 9.55 | 2.23 |
| inverted file | probes 256 | 99.60 % | 96 % | 19.1 | 4.45 |
| inverted file | probes 512 | 100.00 % | 100 % | 38.2 | 8.88 |
| certvec | exact | 100.00 % | 100 % | 4.47 | 1.00 |
| HNSW | ef 10 | 73.40 % | 23 % | 0.13 | 0.03 |
| HNSW | ef 20 | 87.70 % | 47 % | 0.18 | 0.04 |
| HNSW | ef 40 | 93.60 % | 75 % | 0.28 | 0.06 |
| HNSW | ef 80 | 95.90 % | 85 % | 0.49 | 0.11 |
| HNSW | ef 160 | 99.20 % | 94 % | 0.87 | 0.18 |
| HNSW | ef 320 | 99.90 % | 99 % | 1.54 | 0.35 |
| HNSW | ef 640 | 100.00 % | 100 % | 2.83 | 0.62 |
| HNSW | ef 1280 | 100.00 % | 100 % | 5.19 | 1.14 |
| HNSW | ef 2560 | 100.00 % | 100 % | 9.47 | 2.12 |

### Arm: one measurement without paired rounds

k = 10, 96 queries at once on one thread, median of several runs one after the other. No winner is named, because the methods did not take turns.

| Machine | Data | Vectors | First part (automatic choice) | certvec, ms | FP32 product, ms | INT8 product, ms | Exact scores per query | Wrong answers | Job |
|---|---|---|---|---|---|---|---|---|---|
| Cortex-A725 + Cortex-X925, NEON with i8mm | MiniLM, 384 | 200,000 | 192 (192) | 0.20 | 1.32 (6.6x) | 0.23 (1.15x) | 42 | 0 | arm-sweep-cortex-x925 |
| Cortex-A725 + Cortex-X925, NEON with i8mm | mxbai, 1024 | 200,000 | 224 (224) | 0.29 | 3.61 (12.2x) | 0.55 (1.86x) | 49 | 0 | arm-sweep-cortex-x925 |
| Cortex-A725 + Cortex-X925, NEON with i8mm | nomic, 768 | 200,000 | 224 (224) | 0.27 | 2.93 (10.7x) | 0.47 (1.74x) | 63 | 0 | arm-sweep-cortex-x925 |
| Cortex-A725 + Cortex-X925, NEON with i8mm | ada-002, 1536 | 100,000 | 288 (320) | 0.31 | 2.98 (9.5x) | 0.81 (2.60x) | 68 | 0 | arm-sweep-cortex-x925 |

### How undisturbed the timed jobs were

CPU cores that all other processes of the machine kept busy meanwhile, sampled once a second, and the load average before the first and after the last program.

| Job | Machine | Mode | Others, median | Others, most | Load average |
|---|---|---|---|---|---|
| approximate-search-timing | AMD EPYC 7B12, AVX2 | frontier | 1.0, 1.0 | 2.0 | 5.44 to 2.64 |
| timing-ada1536-many-queries | AMD EPYC 7B12, AVX2 | bench | 0.1 | 2.0 | 4.85 to 9.13 |
| timing-ada1536-one-query | AMD EPYC 7B12, AVX2 | bench | 1.0, 0.1 | 1.4 | 8.45 to 5.83 |
| timing-minilm384-many-queries | AMD EPYC 7B12, AVX2 | bench | 2.1 | 3.3 | 12.55 to 10.41 |
| timing-minilm384-one-query | AMD EPYC 7B12, AVX2 | bench | 1.0, 0.0, 0.0 | 1.7 | 16.35 to 8.13 |
| timing-mxbai1024-many-queries | AMD EPYC 7B12, AVX2 | bench | 0.0 | 1.2 | 8.77 to 9.22 |
| timing-mxbai1024-one-query | AMD EPYC 7B12, AVX2 | bench | 0.0, 0.2, 0.2 | 1.2 | 8.25 to 7.12 |
| timing-nomic768-many-queries | AMD EPYC 7B12, AVX2 | bench | 0.0 | 1.3 | 6.86 to 8.03 |
| timing-nomic768-one-query | AMD EPYC 7B12, AVX2 | bench | 1.0, 1.1, 1.0 | 2.6 | 7.54 to 9.25 |

### Index size and build time

| Data | Vectors | Vectors, MB | Index, MB | First part of | Build | Machine | Job |
|---|---|---|---|---|---|---|---|
| MiniLM, 384 | 677,305 | 1,040 | 343 (33 %) | 192 of 384 | 254 s on 8 threads | aarch64 | exactness-aarch64-minilm384 |
| MiniLM, 384 | 677,305 | 1,040 | 343 (33 %) | 160 of 384 | 39 s on 4 threads | x86_64 | exactness-x86_64-minilm384 |
| MiniLM, 384 | 100,000 | 154 | 51 (33 %) | 192 of 384 | 78 s on 8 threads | aarch64 | exactness-aarch64-minilm384 |
| MiniLM, 384 | 100,000 | 154 | 51 (33 %) | 160 of 384 | 16 s on 4 threads | x86_64 | exactness-x86_64-minilm384 |
| nomic, 768 | 1,344,643 | 4,131 | 925 (22 %) | 192 of 768 | 1718 s on 8 threads | aarch64 | exactness-aarch64-nomic768 |
| nomic, 768 | 400,000 | 1,229 | 275 (22 %) | 224 of 768 | 49 s on 8 threads | aarch64 | exactness-aarch64-nomic768 |
| nomic, 768 | 400,000 | 1,229 | 275 (22 %) | 192 of 768 | 56 s on 4 threads | x86_64 | exactness-x86_64-nomic768 |
| nomic, 768 | 100,000 | 307 | 70 (23 %) | 224 of 768 | 11 s on 8 threads | aarch64 | exactness-aarch64-nomic768 |
| nomic, 768 | 100,000 | 307 | 70 (23 %) | 192 of 768 | 26 s on 4 threads | x86_64 | exactness-x86_64-nomic768 |
| mxbai, 1024 | 769,382 | 3,151 | 630 (20 %) | 224 of 1024 | 1700 s on 8 threads | aarch64 | exactness-aarch64-mxbai1024 |
| mxbai, 1024 | 300,000 | 1,229 | 249 (20 %) | 224 of 1024 | 43 s on 8 threads | aarch64 | exactness-aarch64-mxbai1024 |
| mxbai, 1024 | 300,000 | 1,229 | 249 (20 %) | 224 of 1024 | 40 s on 4 threads | x86_64 | exactness-x86_64-mxbai1024 |
| mxbai, 1024 | 100,000 | 410 | 84 (20 %) | 256 of 1024 | 16 s on 8 threads | aarch64 | exactness-aarch64-mxbai1024 |
| mxbai, 1024 | 100,000 | 410 | 84 (21 %) | 224 of 1024 | 22 s on 4 threads | x86_64 | exactness-x86_64-mxbai1024 |
| ada-002, 1536 | 999,000 | 6,138 | 1,207 (20 %) | 288 of 1536 | 963 s on 8 threads | aarch64 | exactness-aarch64-ada1536 |
| ada-002, 1536 | 200,000 | 1,229 | 234 (19 %) | 288 of 1536 | 31 s on 8 threads | aarch64 | exactness-aarch64-ada1536 |
| ada-002, 1536 | 200,000 | 1,229 | 234 (19 %) | 256 of 1536 | 66 s on 4 threads | x86_64 | exactness-x86_64-ada1536 |
| ada-002, 1536 | 100,000 | 614 | 120 (20 %) | 320 of 1536 | 23 s on 8 threads | aarch64 | exactness-aarch64-ada1536 |
| ada-002, 1536 | 100,000 | 614 | 120 (20 %) | 288 of 1536 | 38 s on 4 threads | x86_64 | exactness-x86_64-ada1536 |
| isotropic, 384 | 200,000 | 307 | 114 (37 %) | 384 of 384 | 17 s on 8 threads | aarch64 | exactness-aarch64-minilm384 |
| 64 clusters, 384 | 200,000 | 307 | 114 (37 %) | 32 of 384 | 8 s on 8 threads | aarch64 | exactness-aarch64-mxbai1024 |
| isotropic, 384 | 200,000 | 307 | 114 (37 %) | 384 of 384 | 20 s on 4 threads | x86_64 | exactness-x86_64-minilm384 |
| 64 clusters, 384 | 200,000 | 307 | 114 (37 %) | 32 of 384 | 17 s on 4 threads | x86_64 | exactness-x86_64-mxbai1024 |
| isotropic, 1536 | 100,000 | 614 | 182 (30 %) | 1504 of 1536 | 91 s on 8 threads | aarch64 | exactness-aarch64-nomic768 |
| isotropic, 1536 | 100,000 | 614 | 182 (30 %) | 1504 of 1536 | 276 s on 4 threads | x86_64 | exactness-x86_64-nomic768 |

