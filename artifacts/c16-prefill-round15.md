# GLM-5.2 A5 C16 post-pack Gather and mixed prefill

## Decode time accounting against the default path

The post-pack prototype retains side-stream Gather for LI Share and the 17 owner groups measured in Round 14. The full device-time ledger reconciled all 56 rank windows with the existing graph partition. Other main-stream occupancy outside the Leader LI-to-QSFA and follower QSFA intervals rose from 21.357 to 22.905 ms/rank step. Removing HCCL intervals made no difference to either value in this region. Fully summed operator durations are a separate measurement.

| Operator | Change in other main-stream occupancy (ms/rank step) |
| --- | ---: |
| `AddRmsNormBias` | +1.653 |
| `DynamicMxQuant` | −1.078 |
| `MlaPrologV3` | +0.348 |
| `ConcatD` | +0.339 |
| `MoeDistributeDispatchV3` | +0.158 |
| All other operators | +0.128 |
| Total | +1.548 |

`ConcatD` task duration fell by 1.852 ms/rank step. More Q packing is charged outside the Leader LI-to-QSFA interval after the ordering change. The 17 selected F1 groups' complete Q preparation was nearly equal to default (0.581 → 0.580 ms/rank step). The two owners left on the prior tail schedule increased from 0.070 to 0.756 ms/rank step in that phase.

The first of the two same-signature Norms following F1 QSFA contributed 1.671 ms/rank step of additional work. Its mean task duration rose from 4.794 to 103.064 µs. All 952 candidate calls intersected that group's G3, with zero intersection with G1 or G2. The second Norm held at 4.558 → 4.567 µs. The first Norm's mean AIV MTE2 counter rose from 1.725 to 15.926 µs. The paired intervals locate the displaced overlap. On-device schedule intervention is required to identify causality and any recovered wall time.

## Eager mixed prefill and isolated paging ablation

The fresh default and post-pack-flat profiles produced 12 common large-Q shapes across all eight ranks, each with 78 independently matched decode/staging/prefill chains. Prefill Q was 4,087–4,090, with eight local heads and TopK 2,048. The rank-step mean sum for high-Q flat QSFA was 603.055 → 603.806 ms. The post-Host-staging interval to the prefill launch was 56.448 → 56.538 ms. Resident and Host staging costs were nearly equal. The decode prefix QSFA sum increased from 5.920 to 11.028 ms/rank step. The large prefill work therefore persists when the decode schedule changes.

The paging arm uses the staged page table and logical TopK through CANN PA_BSND QSFA. The flat and paged arms use the same source overlay, keep the same LI mask and mixed decode prefix, and retain the verified 17-owner schedule in pure Q16 decode. Only the paged-prefill switch changes. The staged paging path builds on [#24049](https://github.com/vllm-project/vllm-ascend/pull/24049).

The three profiled waves matched all 16,384 output IDs, 588,319,752 Host misses, 1,384,343,312,640 resolver-accounted H2D bytes and one preemption. Twelve exact mixed shapes matched across all arms and ranks, covering 7,488 layer-chain samples per arm. The paged arm dispatched PA_BSND on all of them. Its per-shape large-Q kernel P50 fell 16.82–20.83% against the post-pack-flat control.

| Mean task sum or interval (ms/rank mixed step) | Default | Tail + flat | Tail + paging |
| --- | ---: | ---: | ---: |
| Large-Q prefill QSFA | 603.055 | 603.806 | 494.331 |
| Host staging end to prefill QSFA start | 56.448 | 56.538 | 2.908 |
| Resident staging Gather | 18.263 | 18.264 | 18.260 |
| Host staging Gather | 4.595 | 4.597 | 4.592 |
| Resident staging start to prefill QSFA end | 684.457 | 685.343 | 522.268 |
| Mixed low-Q decode prefix QSFA | 5.920 | 11.028 | 12.948 |

The summed per-layer staging-to-prefill completion intervals fell by 163.075 ms/rank step, concentrated in large-Q attention and the interval formerly used for remapping. The decode prefix retained identical source and decode flags in the tail-flat and paged arms.

## Unprofiled alternating service trials

The nine waves used one Ascend overlay on eight 950DT devices with TP8/EP, GLM-5.2 W4A4C8 MXFP4, FP8 latent KV and indexer, native `FULL_DECODE_ONLY` graphs, 9,100 device blocks, 2,048 Hot rows, and a 16 GiB Host pool per rank. MTP was disabled. Each wave used the same 16 fixed 16,384-token prompts, paced at 150 ms, and generated exactly 1,024 tokens per request. The effective service configuration matched apart from the route flags and engine ID.

| Service order | A default TPOT | B tail + flat TPOT | C tail + paging TPOT | C vs A | C vs B |
| --- | ---: | ---: | ---: | ---: | ---: |
| ABC | 71.295 | 68.528 | 63.945 | +10.31% | +6.69% |
| BCA | 72.101 | 70.208 | 65.564 | +9.07% | +6.61% |
| CAB | 73.336 | 68.681 | 67.461 | +8.01% | +1.78% |

TPOT is in ms/token. The combined path reduced the paired median by 9.07% and the pooled mean from 72.244 to 65.657 ms/token (9.12%). All three pairs exceeded 5%. The post-pack-flat comparison alone gave a 3.88% paired median reduction. Paging's incremental median reduction was 6.61%, with a pooled mean reduction of 5.04% (69.139 → 65.657 ms/token). The three profiled waves and all nine timed waves matched every emitted sequence and offload counter listed above.

The client receipt ledger assigns 4.413 ms/token of the C vs B pooled savings to intervals before the shared 16-request receipt window, with −0.866 ms/token inside and −0.065 ms/token after. The pooled savings total 3.482 ms/token. A vs C produces 4.849, 1.590, and 0.149 ms/token of savings in those phases respectively. These are matched adjacent-output intervals with the first and last 64 tokens trimmed to define the shared window. The client boundary approximates concurrency. The separate eager device profiles quantify the mixed-prefill work.

![The decode occupancy decomposition, the mixed prefill ablation, and the three independent timing orders.](https://raw.githubusercontent.com/LZZhang-HW/vllm-ascend/f45be7bc5ea5bfe7ced2b1fd33d97648291c8d59/artifacts/glm52-a5-c16-prefill-round15.png)

## Isolated G3 fence after the first F1 Norm

An independent pure-decode profile pair retained the original Q-pack fence for G2 and moved G3 behind the first F1 residual Norm on the same copy stream. The selected 17 owner groups provided 952 matched observations in 56 rank windows. Every G3 started after that Norm, at least 0.579 µs later, and completed at least 575.729 µs before its own Q pack. G2 retained its prior post-pack placement. The two waves matched all 16,384 output IDs and offload counters. The trace exported no exact F3 ready-event edges, so the reported slack uses the consumer's Q pack.

The first Norm averaged 117.394 → 4.743 µs per task and AIV MTE2 17.150 → 1.703 µs. The second Norm and the 57 follower QSFA tasks held steady. Gather/HCCL intersection fell from 2.352 to 1.671 ms/rank step, while the HCCL union measured 7.893 → 7.950 ms. The total graph moved from 42.496 to 42.402 ms/rank step (0.22%). These device results qualify the separate G3 schedule. The unprofiled TPOT table uses the original 17-owner tail schedule and adds only paging.

The overlap moved to `MoeGatingTopK` in the same F1-to-F2 corridor. G3 intersected all 952 matched gating calls in the candidate versus zero in the control. Gating time averaged 3.072 → 113.613 µs and added 1.879 ms/rank step, almost offsetting the 1.915 ms/rank-step saving in the first Norm. The other-main time ledger increased by 0.064 ms/rank step in this intervention.
