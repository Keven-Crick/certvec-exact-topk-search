# The recorded runs

`runs/` has one file for each of 23 runs of 28 December 2026 (UTC). They are the results as the programs wrote them, without host names, folders of the host, job numbers and digests of files that are not published. `tables.md` and the CSV files are made from them:

```
python3 ../tools/report.py runs > tables.md
python3 ../tools/summary_csv.py runs .
```

**How to read the timing tables**
- Times are medians over all rounds, in milliseconds per query.
- In every round each method ran once, in rotating order. The factor is the time of the other method divided by the time of certvec, taken within a round: first the median of the 11 factors, then the interval. The median factor is not the quotient of the two median times.
- The interval goes from the second smallest to the second largest of 11 rounds. It covers the median ratio with at least 98 %.
- A method counts as faster only if the interval excludes 1. Otherwise the comparison is undecided.
- Every answer of every round was compared with the certified dense result. None was wrong.

**What was compared**
- **FP32 product:** our own matrix product in cache-sized blocks. Scores close to the threshold are computed again, so its answers are exact too. **BLAS** is the same with `sgemm` from OpenBLAS, AVX2 kernels, one thread per call inside the threads of the program.
- **INT8 product:** all coordinates of every vector in 8 bits, without a rotation, with a proven error bound and with certvec's own kernel. **INT8 screen** is the same for one query at a time.
- **FP32 scan, FP16 scan:** one query against all vectors, in full or half precision.
- **IVF, triangle inequality:** an inverted file that skips vectors by the triangle inequality. It is exact.
- **Cauchy-Schwarz:** rotated FP32 coordinates in steps, with a Cauchy-Schwarz bound for the rest, as in FEXIPRO and Panorama. It is exact.
- **Inverted file, HNSW** (`approximate.csv`): an inverted file that visits only the lists with the best centres, and the graph of hnswlib. Both rank in FP32 and are not certified, even at the settings where they reached 100 % observed recall on the 100 queries.

**What is missing**
- Paired timing exists for x86-64 only. For Arm there is one measurement in which the methods did not take turns.
- The timed runs on x86-64 use at most 677,305 vectors, because the machine has 32 GB of memory. Exactness was checked with larger corpora as well, on Arm only.
- The times of the single rounds were not kept; the runs hold the medians and intervals.
