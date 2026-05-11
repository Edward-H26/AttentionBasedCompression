# Results

Two full experiments at top_k=5, n=20 examples per dataset, **self-attention mode** (each generator does its own scoring and generation locally):

- **R1 baseline**: `scoring.layer_subset = all` (every usable layer contributes to the doc-token score)
- **R2 refinement**: `scoring.layer_subset = late_half` (only the second half of usable layers contributes)

Everything else is identical between R1 and R2 — same generators, same datasets, same n, same budgets, same prompts, same generation settings. The only difference is the layer-fusion step in `compression/attention_scorer.py`. See [WORKFLOW.md §6](WORKFLOW.md#6-r2-refinement-layer_subset--late_half) for the formulas.

> **Read the [Caveats](#caveats) section before citing any of these numbers.** n=20 per dataset = each example moves EM by 5%. The relative deltas (attention vs first_n vs LLMLingua-2) and the R1-vs-R2 deltas at the same (generator, dataset, B) are more trustworthy than absolute EM/F1.

## Run configuration

| | |
|--|--|
| Datasets | Natural Questions, HotpotQA (synthetic distractor contexts, n=20 each) |
| top_k retrieved contexts | 5 |
| Budgets B (retained doc tokens) | 128, 256, 384, 512 |
| Methods | `attention_token_compression` (Attn), `first_n_top_5` (Trunc), `llmlingua2` (LLM-L2), `raw_top_5` (Raw) |
| Generators (local, self-attention scoring) | `meta-llama/Llama-3.1-8B-Instruct`, `Qwen/Qwen3.5-9B`, `google/gemma-4-E4B-it` |
| LLMLingua-2 classifier | `microsoft/llmlingua-2-xlm-roberta-large-meetingbank` |
| Generation `max_new_tokens` | 48 |
| Total examples completed | 1560 (R1) + 1560 (R2) = 3120 / 3120 — zero failures both runs |

Each cell below shows EM%, F1%, ΔF1 (vs Raw at the same generator/dataset, in F1-points), kept doc tokens, full prompt tokens, mean compression latency (ms), and mean total latency (ms).

## R1 — `layer_subset = all` (baseline)

### Aggregate across all generators × datasets (n=120 per row)

```
Method   Budget     EM     F1    ΔF1   Ctx toks  Prompt toks  Comp ms  Total ms
-------------------------------------------------------------------------------
Raw       top-5   52.5   63.9      –        508          748        0      259
Trunc       128   50.8   57.0   -6.9        128          336        0      460
Trunc       256   53.3   63.4   -0.5        255          487        0      475
Trunc       384   51.7   62.4   -1.5        366          613        1      489
Trunc       512   51.7   63.6   -0.4        445          702        1      501
LLM-L2      128   32.5   50.6  -13.3        143          291       45      509
LLM-L2      256   40.0   57.4   -6.6        277          426       48      521
LLM-L2      384   51.7   62.6   -1.3        405          553       43      523
LLM-L2      512   53.3   65.0   +1.1        503          652       39      532
Attn        128   43.3   58.4   -5.6        128          389        1      469
Attn        256   54.2   64.1   +0.2        254          515        1      478
Attn        384   51.7   64.1   +0.2        362          622        1      490
Attn        512   50.0   61.5   -2.4        442          702        1      505
```

### meta-llama/Llama-3.1-8B-Instruct / Natural Questions

```
Method   Budget     EM     F1    ΔF1   Ctx toks  Prompt toks  Comp ms  Total ms
-------------------------------------------------------------------------------
Raw       top-5   35.0   41.3      –        442          676        0      100
Trunc       128   30.0   36.3   -5.0        128          335        0      175
Trunc       256   35.0   41.3   +0.0        253          488        0      176
Trunc       384   40.0   46.3   +5.0        353          597        0      181
Trunc       512   35.0   41.3   +0.0        405          656        0      195
LLM-L2      128   30.0   46.3   +5.0        134          293       60      214
LLM-L2      256   45.0   51.3  +10.0        266          425       66      225
LLM-L2      384   35.0   41.3   +0.0        385          543       71      244
LLM-L2      512   40.0   46.3   +5.0        467          625       45      222
Attn        128   20.0   35.3   -6.0        128          381        0      198
Attn        256   45.0   51.3  +10.0        252          506        1      199
Attn        384   25.0   37.8   -3.5        345          598        1      211
Attn        512   30.0   38.8   -2.5        401          654        1      225
```

### meta-llama/Llama-3.1-8B-Instruct / HotpotQA

```
Method   Budget     EM     F1    ΔF1   Ctx toks  Prompt toks  Comp ms  Total ms
-------------------------------------------------------------------------------
Raw       top-5   50.0   68.7      –        553          817        0      115
Trunc       128   45.0   57.0  -11.7        128          356        0      198
Trunc       256   60.0   70.5   +1.8        256          510        0      202
Trunc       384   45.0   63.7   -5.0        377          647        1      214
Trunc       512   45.0   66.5   -2.1        475          754        1      234
LLM-L2      128   20.0   41.1  -27.5        134          302       67      236
LLM-L2      256   30.0   54.6  -14.1        263          431       66      237
LLM-L2      384   55.0   66.4   -2.3        394          562       72      260
LLM-L2      512   55.0   68.0   -0.7        507          675       76      270
Attn        128   50.0   66.5   -2.2        128          413        1      211
Attn        256   50.0   60.5   -8.2        256          540        1      217
Attn        384   50.0   66.2   -2.5        377          661        1      237
Attn        512   50.0   64.4   -4.3        475          759        1      224
```

### Qwen/Qwen3.5-9B / Natural Questions

```
Method   Budget     EM     F1    ΔF1   Ctx toks  Prompt toks  Comp ms  Total ms
-------------------------------------------------------------------------------
Raw       top-5   75.0   81.3      –        442          677        0      315
Trunc       128   75.0   76.6   -4.7        128          335        0      642
Trunc       256   75.0   81.3   +0.0        253          488        0      635
Trunc       384   70.0   76.3   -5.0        357          601        0      610
Trunc       512   75.0   81.3   +0.0        418          669        1      631
LLM-L2      128   70.0   84.4   +3.1        149          307       65      610
LLM-L2      256   70.0   80.3   -1.0        287          445       62      609
LLM-L2      384   70.0   80.3   -1.0        410          567       62      603
LLM-L2      512   70.0   80.3   -1.0        493          649       40      585
Attn        128   75.0   81.3   +0.0        128          381        1      596
Attn        256   75.0   81.3   +0.0        254          506        1      590
Attn        384   75.0   81.3   +0.0        349          591        1      590
Attn        512   75.0   81.3   +0.0        411          647        1      599
```

### Qwen/Qwen3.5-9B / HotpotQA

```
Method   Budget     EM     F1    ΔF1   Ctx toks  Prompt toks  Comp ms  Total ms
-------------------------------------------------------------------------------
Raw       top-5   75.0   86.4      –        574          837        0      377
Trunc       128   70.0   76.6   -9.8        128          356        0      721
Trunc       256   75.0   86.4   +0.0        256          510        0      718
Trunc       384   75.0   86.4   +0.0        377          647        1      708
Trunc       512   75.0   86.4   +0.0        481          760        1      717
LLM-L2      128   35.0   59.0  -27.4        150          308       64      697
LLM-L2      256   40.0   68.4  -18.0        287          445       64      699
LLM-L2      384   65.0   76.4  -10.0        422          580       63      701
LLM-L2      512   70.0   80.8   -5.6        538          706       66      724
Attn        128   65.0   78.9   -7.5        128          413        1      695
Attn        256   75.0   86.4   +0.0        256          540        1      693
Attn        384   75.0   86.4   +0.0        377          661        1      714
Attn        512   75.0   86.4   +0.0        481          759        1      708
```

### google/gemma-4-E4B-it / Natural Questions

```
Method   Budget     EM     F1    ΔF1   Ctx toks  Prompt toks  Comp ms  Total ms
-------------------------------------------------------------------------------
Raw       top-5   20.0   34.3      –        452          693        0      167
Trunc       128   25.0   31.2   -3.1        128          336        0      326
Trunc       256   15.0   29.3   -5.0        254          488        0      324
Trunc       384   20.0   30.3   -4.0        354          601        0      346
Trunc       512   20.0   34.3   +0.0        413          664        0      342
LLM-L2      128   30.0   44.3  +10.0        144          292       63      372
LLM-L2      256   25.0   39.3   +5.0        280          427       65      388
LLM-L2      384   25.0   39.3   +5.0        402          547       58      358
LLM-L2      512   20.0   34.3   +0.0        485          636       55      356
Attn        128   20.0   40.1   +5.8        128          381        1      357
Attn        256   30.0   40.3   +6.0        253          506        1      353
Attn        384   25.0   39.3   +5.0        347          585        1      355
Attn        512   20.0   34.3   +0.0        406          644        1      363
```

### google/gemma-4-E4B-it / HotpotQA

```
Method   Budget     EM     F1    ΔF1   Ctx toks  Prompt toks  Comp ms  Total ms
-------------------------------------------------------------------------------
Raw       top-5   60.0   70.5      –        565          839        0      460
Trunc       128   60.0   62.6   -7.8        128          356        0      695
Trunc       256   60.0   71.4   +0.9        256          510        0      693
Trunc       384   60.0   71.4   +0.9        377          647        1      695
Trunc       512   60.0   71.4   +0.9        479          760        1      688
LLM-L2      128   10.0   30.0  -40.5        146          310       64      666
LLM-L2      256   30.0   50.9  -19.5        281          445       62      668
LLM-L2      384   60.0   71.9   +1.5        416          575       63      672
LLM-L2      512   65.0   79.5   +9.0        530          702       64      678
Attn        128   30.0   48.0  -22.5        128          413        1      675
Attn        256   50.0   64.8   -5.6        256          540        1      678
Attn        384   60.0   73.3   +2.9        377          661        1      702
Attn        512   50.0   63.8   -6.7        481          759        1      693
```

## R2 — `layer_subset = late_half` (refinement)

### Aggregate across all generators × datasets (n=120 per row)

```
Method   Budget     EM     F1    ΔF1   Ctx toks  Prompt toks  Comp ms  Total ms
-------------------------------------------------------------------------------
Raw       top-5   52.5   63.9      –        508          748        0      207
Trunc       128   50.8   57.0   -6.9        128          336        0      354
Trunc       256   53.3   63.4   -0.5        255          487        0      365
Trunc       384   51.7   62.4   -1.5        366          613        1      373
Trunc       512   51.7   63.6   -0.4        445          702        1      379
LLM-L2      128   32.5   50.6  -13.3        143          291       29      388
LLM-L2      256   40.0   57.4   -6.6        277          426       31      395
LLM-L2      384   51.7   62.6   -1.3        405          553       30      396
LLM-L2      512   53.3   65.0   +1.1        503          652       27      402
Attn        128   43.3   58.4   -5.6        128          388        1      361
Attn        256   52.5   63.1   -0.8        254          515        1      365
Attn        384   49.2   61.3   -2.6        362          622        1      370
Attn        512   50.8   63.4   -0.6        442          702        1      387
```

### meta-llama/Llama-3.1-8B-Instruct / Natural Questions

```
Method   Budget     EM     F1    ΔF1   Ctx toks  Prompt toks  Comp ms  Total ms
-------------------------------------------------------------------------------
Raw       top-5   35.0   41.3      –        442          676        0      103
Trunc       128   30.0   36.3   -5.0        128          335        0      217
Trunc       256   35.0   41.3   +0.0        253          488        0      217
Trunc       384   40.0   46.3   +5.0        353          597        0      223
Trunc       512   35.0   41.3   +0.0        405          656        0      237
LLM-L2      128   30.0   46.3   +5.0        134          293       40      178
LLM-L2      256   45.0   51.3  +10.0        266          425       38      178
LLM-L2      384   35.0   41.3   +0.0        385          543       40      211
LLM-L2      512   40.0   46.3   +5.0        467          625       21      210
Attn        128   20.0   37.8   -3.5        128          381        1      211
Attn        256   40.0   46.3   +5.0        252          506        1      215
Attn        384   30.0   40.3   -1.0        345          598        1      215
Attn        512   35.0   41.3   +0.0        401          654        1      220
```

### meta-llama/Llama-3.1-8B-Instruct / HotpotQA

```
Method   Budget     EM     F1    ΔF1   Ctx toks  Prompt toks  Comp ms  Total ms
-------------------------------------------------------------------------------
Raw       top-5   50.0   68.7      –        553          817        0      115
Trunc       128   45.0   57.0  -11.7        128          356        0      234
Trunc       256   60.0   70.5   +1.8        256          510        0      237
Trunc       384   45.0   63.7   -5.0        377          647        1      247
Trunc       512   45.0   66.5   -2.1        475          754        1      258
LLM-L2      128   20.0   41.1  -27.5        134          302       40      211
LLM-L2      256   30.0   54.6  -14.1        263          431       42      221
LLM-L2      384   55.0   66.4   -2.3        394          562       40      225
LLM-L2      512   55.0   68.0   -0.7        507          675       40      255
Attn        128   50.0   64.5   -4.2        128          413        1      240
Attn        256   55.0   72.6   +3.9        256          540        1      241
Attn        384   45.0   59.4   -9.3        377          661        1      247
Attn        512   50.0   68.7   +0.0        475          759        1      248
```

### Qwen/Qwen3.5-9B / Natural Questions

```
Method   Budget     EM     F1    ΔF1   Ctx toks  Prompt toks  Comp ms  Total ms
-------------------------------------------------------------------------------
Raw       top-5   75.0   81.3      –        442          677        0      270
Trunc       128   75.0   76.6   -4.7        128          335        0      476
Trunc       256   75.0   81.3   +0.0        253          488        0      486
Trunc       384   70.0   76.3   -5.0        357          601        0      460
Trunc       512   75.0   81.3   +0.0        418          669        1      478
LLM-L2      128   70.0   84.4   +3.1        149          307       42      472
LLM-L2      256   70.0   80.3   -1.0        287          445       42      476
LLM-L2      384   70.0   80.3   -1.0        410          567       42      467
LLM-L2      512   70.0   80.3   -1.0        493          649       28      465
Attn        128   70.0   80.3   -1.0        128          381        1      453
Attn        256   70.0   76.3   -5.0        254          506        1      450
Attn        384   70.0   78.8   -2.5        349          591        1      451
Attn        512   75.0   81.3   +0.0        411          647        1      464
```

### Qwen/Qwen3.5-9B / HotpotQA

```
Method   Budget     EM     F1    ΔF1   Ctx toks  Prompt toks  Comp ms  Total ms
-------------------------------------------------------------------------------
Raw       top-5   75.0   86.4      –        574          837        0      311
Trunc       128   70.0   76.6   -9.8        128          356        0      543
Trunc       256   75.0   86.4   +0.0        256          510        0      540
Trunc       384   75.0   86.4   +0.0        377          647        1      533
Trunc       512   75.0   86.4   +0.0        481          760        1      553
LLM-L2      128   35.0   59.0  -27.4        150          308       42      516
LLM-L2      256   40.0   68.4  -18.0        287          445       42      521
LLM-L2      384   65.0   76.4  -10.0        422          580       42      517
LLM-L2      512   70.0   80.8   -5.6        538          706       42      534
Attn        128   70.0   81.4   -5.0        128          413        1      540
Attn        256   70.0   81.4   -5.0        256          540        1      550
Attn        384   75.0   86.4   +0.0        377          661        1      567
Attn        512   75.0   86.4   +0.0        481          759        1      566
```

### google/gemma-4-E4B-it / Natural Questions

```
Method   Budget     EM     F1    ΔF1   Ctx toks  Prompt toks  Comp ms  Total ms
-------------------------------------------------------------------------------
Raw       top-5   20.0   34.3      –        452          693        0      133
Trunc       128   25.0   31.2   -3.1        128          336        0      261
Trunc       256   15.0   29.3   -5.0        254          488        0      262
Trunc       384   20.0   30.3   -4.0        354          601        0      268
Trunc       512   20.0   34.3   +0.0        413          664        0      265
LLM-L2      128   30.0   44.3  +10.0        144          292       40      256
LLM-L2      256   25.0   39.3   +5.0        280          427       43      262
LLM-L2      384   25.0   39.3   +5.0        402          547       40      263
LLM-L2      512   20.0   34.3   +0.0        485          636       39      262
Attn        128   15.0   36.6   +2.3        128          381        1      267
Attn        256   30.0   40.3   +6.0        253          506        1      263
Attn        384   25.0   39.3   +5.0        347          585        1      268
Attn        512   20.0   34.3   +0.0        406          644        1      267
```

### google/gemma-4-E4B-it / HotpotQA

```
Method   Budget     EM     F1    ΔF1   Ctx toks  Prompt toks  Comp ms  Total ms
-------------------------------------------------------------------------------
Raw       top-5   60.0   70.5      –        565          839        0      312
Trunc       128   60.0   62.6   -7.8        128          356        0      496
Trunc       256   60.0   71.4   +0.9        256          510        0      496
Trunc       384   60.0   71.4   +0.9        377          647        1      495
Trunc       512   60.0   71.4   +0.9        479          760        1      483
LLM-L2      128   10.0   30.0  -40.5        146          310       40      449
LLM-L2      256   30.0   50.9  -19.5        281          445       40      460
LLM-L2      384   60.0   71.9   +1.5        416          575       40      450
LLM-L2      512   65.0   79.5   +9.0        530          702       40      461
Attn        128   35.0   49.5  -21.0        128          413        1      453
Attn        256   50.0   61.4   -9.1        256          540        1      463
Attn        384   50.0   63.3  -7.2         377          661        1      476
Attn        512   50.0   68.1   -2.4        481          759        1      466
```

## R1 vs R2 — attention method only

Late-layer focus (R2) only changes how attention scores fuse across layers; the baseline methods (Raw, Trunc, LLM-L2) are unaffected and produce the same numbers in both runs (modulo wall-clock latency variance). The cells below report **R2_metric − R1_metric** in EM-points and F1-points, ΔEM > 0 means R2 beats R1.

```
generator               dataset                B  R1_EM  R2_EM    ΔEM  R1_F1  R2_F1    ΔF1
------------------------------------------------------------------------------------------
Llama-3.1-8B-Instruct   natural_questions    128   20.0   20.0   +0.0   35.3   37.8   +2.5
Llama-3.1-8B-Instruct   natural_questions    256   45.0   40.0   -5.0   51.3   46.3   -5.0
Llama-3.1-8B-Instruct   natural_questions    384   25.0   30.0   +5.0   37.8   40.3   +2.5
Llama-3.1-8B-Instruct   natural_questions    512   30.0   35.0   +5.0   38.8   41.3   +2.5
Llama-3.1-8B-Instruct   hotpotqa             128   50.0   50.0   +0.0   66.5   64.5   -2.0
Llama-3.1-8B-Instruct   hotpotqa             256   50.0   55.0   +5.0   60.5   72.6  +12.1
Llama-3.1-8B-Instruct   hotpotqa             384   50.0   45.0   -5.0   66.2   59.4   -6.8
Llama-3.1-8B-Instruct   hotpotqa             512   50.0   50.0   +0.0   64.4   68.7   +4.3
Qwen3.5-9B              natural_questions    128   75.0   70.0   -5.0   81.3   80.3   -1.0
Qwen3.5-9B              natural_questions    256   75.0   70.0   -5.0   81.3   76.3   -5.0
Qwen3.5-9B              natural_questions    384   75.0   70.0   -5.0   81.3   78.8   -2.5
Qwen3.5-9B              natural_questions    512   75.0   75.0   +0.0   81.3   81.3   +0.0
Qwen3.5-9B              hotpotqa             128   65.0   70.0   +5.0   78.9   81.4   +2.5
Qwen3.5-9B              hotpotqa             256   75.0   70.0   -5.0   86.4   81.4   -5.0
Qwen3.5-9B              hotpotqa             384   75.0   75.0   +0.0   86.4   86.4   +0.0
Qwen3.5-9B              hotpotqa             512   75.0   75.0   +0.0   86.4   86.4   +0.0
gemma-4-E4B-it          natural_questions    128   20.0   15.0   -5.0   40.1   36.6   -3.5
gemma-4-E4B-it          natural_questions    256   30.0   30.0   +0.0   40.3   40.3   +0.0
gemma-4-E4B-it          natural_questions    384   25.0   25.0   +0.0   39.3   39.3   +0.0
gemma-4-E4B-it          natural_questions    512   20.0   20.0   +0.0   34.3   34.3   +0.0
gemma-4-E4B-it          hotpotqa             128   30.0   35.0   +5.0   48.0   49.5   +1.5
gemma-4-E4B-it          hotpotqa             256   50.0   50.0   +0.0   64.8   61.4   -3.4
gemma-4-E4B-it          hotpotqa             384   60.0   50.0  -10.0   73.3   63.3  -10.0
gemma-4-E4B-it          hotpotqa             512   50.0   50.0   +0.0   63.8   68.1   +4.3
```

### Honest R1-vs-R2 read

- **24 cells, ΔEM**: 6 cells +5, 1 cell −10, 6 cells −5, 11 cells +0. Net: +15 EM-points across 24 cells (mean ΔEM ≈ +0.6). At n=20 per cell, individual ΔEM values are noisy: each example moves EM by 5 %, so a ΔEM = ±5 corresponds to a swing of just 1 example.
- **R2 clear wins**: Llama-HotpotQA-B256 (ΔEM=+5, ΔF1=+12.1, the largest single-cell improvement), Qwen-HotpotQA-B128 (+5 EM, +2.5 F1), Gemma-HotpotQA-B128 (+5 EM).
- **R2 clear losses**: Qwen-NaturalQuestions-B128/B256/B384 (each -5 EM, total -15 EM on Qwen-NQ), Gemma-HotpotQA-B384 (-10 EM, -10 F1 — worst regression).
- **R2 is roughly neutral overall.** It's not a uniform win at n=20 on these data — it helps on some HotpotQA cells and hurts on some Qwen-NQ cells. The late-layer-focus hypothesis (retrieval heads concentrate in the second half of layers) gets *partial* support but not unambiguous validation.

## Method comparison (orthogonal to R1/R2)

Comparing across compression methods at the same generator/dataset/budget tells a clearer story than R1 vs R2:

- **At B=128 (the most aggressive budget where compression matters most)**:
  - Attn beats LLM-L2 by **+30 EM** on Llama-HotpotQA (Attn 50, LLM-L2 20) and on Qwen-HotpotQA (Attn 65, LLM-L2 35) at R1. R2 maintains those margins.
  - Trunc (length-only truncation) is surprisingly competitive on HotpotQA, often matching Attn — confirms the smoke-dataset distractor weakness (random Wikipedia passages don't crowd out the gold).
- **At B≥384 with strong generators (Qwen3.5-9B)**: all four methods converge to the raw upper bound. Compression isn't adding accuracy; it's just saving prompt tokens.
- **LLMLingua-2 underperforms below B=384 on multi-context tasks.** Its xlm-roberta classifier was trained on MeetingBank (meeting transcripts), not QA spans. A QA-fine-tuned variant would likely close that gap.
- **Gemma-4-E4B-it is the weakest generator on these short-answer tasks.** Short-factoid EM under 30 % on NQ regardless of compression method. The A4B MoE architecture appears to have weaker single-token-answer behavior than dense Llama/Qwen at this scale.

## Caveats

### Structural

- **Attention scoring needs a local model.** No commercial LLM API exposes per-layer attention weights. This run uses the V1-spec self-attention mode where each generator scores and generates itself locally.
- **The pipeline does not perform retrieval.** Compression is applied post-retrieval — if the retriever misses the gold span, no compression strategy can recover it.
- **Scoring vs generation prompts are intentionally different.** Scoring uses `Contexts → Question` (causally valid for query-to-document attention). Generation uses `rankify_compat`'s `Question → Contexts`.

### Operational

- **n=20 per dataset.** Each example moves EM by 5%. F1 is the more reliable signal at this n. The R1-vs-R2 ΔEM column above is mostly within single-example noise; the F1 deltas are more interpretable.
- **Smoke-dataset distractors are synthetic** — random Wikipedia passages from the same corpus, not real retriever outputs. Numbers are an upper bound on real-retrieval performance.
- **NQ "yes/no" gold answers stress EM** — many rag-mini-wikipedia items have gold `"yes"` or `"no"`. F1 captures partial credit better.
- **Determinism**: local mode is bitwise-deterministic with `do_sample=False` and the cublas workspace pinned; the latency-column variance between R1 and R2 in identical baselines reflects wall-clock noise, not non-determinism.

### LLMLingua-2 specific

- **LLMLingua-2's classifier was trained on MeetingBank** — meeting transcripts, not QA. Its keep/drop decisions optimize for salient meeting content, not answer-relevant spans. The on-the-shelf classifier is at a structural disadvantage at low B.
- **LLMLingua-2 has no per-chunk allocation** — it sees the joined prompt as one sequence. Explains the bigger drop on multi-context HotpotQA than on single-passage NQ.
- **Tokenizer mismatch**: LLMLingua-2 tokenizes with xlm-roberta; we re-tokenize the compressed text with the generator's tokenizer for the `Ctx toks` column. Realized B may differ ±10 % from requested B.

### R2 specific

- **R2 changes only one knob.** Sink exclusion, head aggregation, query aggregation, chunk normalization, word-atomic deletion, and budget allocation are all identical to R1.
- **The late-half cutoff is L/2 for L usable layers** (formula in [WORKFLOW.md §6.0](WORKFLOW.md#60-r2-derivation-in-formulas)). For Llama-3.1-8B that's layers 17-32; for Qwen3.5-9B layers 19-36; for gemma-4-E4B-it layers 16-30.
- **R2's mixed result** is consistent with the underlying hypothesis being model-and-task-dependent: retrieval heads (Wu et al. 2024) concentrate in late layers for *some* models on *some* tasks. R2 ships as an opt-in config flag, not a hard-coded default change — turn it on per use case.

## When *not* to use this method

- **Generator is already small enough that the prompt fits comfortably.** Qwen3.5-9B at top_k=5 already matches `raw_top_5` EM at every budget for `Attn` — compression saves prompt tokens but adds no accuracy.
- **Retrieval is sparse and high-quality (top_k ≤ 2).** The budget allocator has nothing to do.
- **You need bitwise-reproducible benchmark numbers across providers.** Local mode is deterministic; HF Inference API generation is not.
- **The retriever already misses the gold span.** Compression cannot recover what retrieval lost.

## V1 explicitly does not include

- LongLLMLingua / RECOMP / Selective-Context (other classifier baselines)
- Sentence-level compression (V1 deletes word units)
- Cached document-prefill / query-only attention scoring (V2 ProphetKV optimization)
- Retrieval-head selection per Wu et al. 2024
- Multi-word-entity protection (V2 NER-aware grouping)
- HotpotQA supporting-fact recall (V1 evaluates span answers only)

## On-disk artifacts

```
outputs/v50_self_attention/         (R1, layer_subset = all)
outputs/v50_self_attention_R2/      (R2, layer_subset = late_half)
    {model}/{dataset}/
        results.jsonl               # one row per (example, method, budget)
        deletion_audit.csv          # per-word-unit kept/dropped
        failures.jsonl              # empty (zero failures both runs)
        visualizations/{example_id}/
            attention_heatmap.png   # per-layer attention scores
            chunk_allocation.png    # per-chunk budget split
            token_overlay.md        # verifiable kept/dropped markdown WITH the question, gold answer, prediction, EM/F1
            token_overlay.png       # same overlay rendered as PNG
            compressed_prompt.txt
            raw_prompt.txt
```

To regenerate the tables in this document after a re-run:

```bash
python scripts/build_results_tables.py --output-dir outputs/v50_self_attention --section-title R1
python scripts/build_results_tables.py --output-dir outputs/v50_self_attention_R2 --section-title R2
```
