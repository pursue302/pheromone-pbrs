Delivery verification
=====================

DELIVERY_CHECKS.json records the checks run in the reference Windows and Python
environment before packaging. The 5,180 formal training records were frozen.
Temporary check runs and statistics were kept separately.

Three recomputed statistical summaries matched the frozen results. The model
arrays matched exactly for all ten methods on the full-budget check seed and
for the author trace-reset check. The checks included 11 tests, a 6,000-step
smoke run across six methods, a quick author replication cohort of 24 student
and four teacher runs, and regeneration of four figures.

Run python run.py verify to check the file sizes and SHA-256 digests in
MANIFEST.json. These checks establish that the release works in the reference
environment. They provide no additional performance evidence or guarantee of
bitwise reproducibility across hardware.
