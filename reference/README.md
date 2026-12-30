# Research code index

Use the Python files at the repository root for the portable training and evaluation workflow. This directory preserves the implementation of specific analyses, including procedures that used intermediate archives too large to distribute. It is for inspection. Some scripts execute at import time, require the original experiment directory layout, or write derived tables. Do not run this folder as a batch.

| Question | Archived source |
|---|---|
| How was the validation checkpoint selected? | [worker](CrackCells/newseeds/worker.py) and [parameters](CrackCells/newseeds/protocol.json) |
| How did the paired fixed-budget grid runs change LPR alone? | [half-cell training](CrackCells/halfcell/code/train.py) |
| How were nearest-background errors and skeletons counted? | [spatial metrics](CrackCells/review17/metrics17.py), [opposite neighbors](CrackCells/review17/symmetric.py) |
| How were origin and distance controls computed? | [phase scoring](recheck/code/phases.py), [grid training](recheck/code/queue_grid.py), [alternate decoders](recheck/code/backbones.py) |
| How were reference weights averaged? | [all-origin maps](recheck/code/orbit_weights.py), [decomposition](recheck/code/measure.py) |
| How were matched and crossed translations compared? | [measurements](icme_cross/measure_cross.py), [interaction](icme_cross/analyze.py) |
| How was the identity in Equation 7 checked? | [integrated objective](icme_cross/objective.py) |
| What changed under a longer schedule or on other surfaces? | [long schedule](CrackCells/review17/long17r1.py), [transfer](CrackCells/review17/cross17.py), [asphalt](new_domain/review/analyze_external.py) |

The archived newseeds worker has its machine-specific GPU check removed. Its protocol is reduced to numerical settings. No SSH helpers, cluster launchers, credentials, data, weights or cluster environment are required by the portable interface. The historical training and analysis scripts have additional dependencies and assume their own cached inputs. Legacy identifiers and older table numbers in those files refer to the original runs.

The root model.py is byte-identical to the archived newseeds, replicate, halfcell and grid model implementation. Its unused alternative input channels are disabled by evidence(x, 0). The root objectives.py keeps the original two implementations of the training masks. phase_metrics.py extracts the NumPy scoring functions from phases.py. shiftstats.py is the original structural scorer. The root CLIs, cache format, checkpoint container, orchestration and verification are release tooling.
