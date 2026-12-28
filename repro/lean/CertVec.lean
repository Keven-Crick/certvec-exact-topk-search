-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import CertVec.Arith
import CertVec.Rotation
import CertVec.Levels
import CertVec.Scan
import CertVec.Row
import CertVec.TopK
import CertVec.Exact
import CertVec.Engine
import CertVec.Main
import CertVec.Controls
import CertVec.Example

/-!
# CertVec

The CertVec search engine never loses a true result: from the stored numbers to the returned list, in exact arithmetic.

| Statements of `CONTRACT.md` | Module |
|---|---|
| 1 to 5, rotation | `CertVec.Rotation` |
| 6 to 8, levels | `CertVec.Levels` |
| 9 to 15, scan integers | `CertVec.Scan` |
| 16, 17 and 23, INT8 row | `CertVec.Row` |
| 18 to 20, answer and threshold | `CertVec.TopK` |
| 21, exact scan | `CertVec.Exact` |
| 24 and 25, tests of the matrix product | `CertVec.Engine` |
| 22 and 26, the whole chain | `CertVec.Engine`, `CertVec.Main` |
| the eleven counterexamples | `CertVec.Controls` |
| the hypotheses of 26 can all be met | `CertVec.Example` |
-/
