S (largest compiled-HF rel among Colab T4 bundles 52993e4, 8d036d7, 3c43e08): 0.04970099538278359 (mt_bench greedy, 52993e4 vs 3c43e08)

## Rule A

| run | GPU | verdict | humaneval greedy | humaneval T=0.7 | mt_bench greedy | mt_bench T=0.7 |
|---|---|---|---|---|---|---|
| a100 | NVIDIA A100-SXM4-40GB | faster than compiled HF on NVIDIA A100-SXM4-40GB | 1.4269727891684325 | 1.420994015661598 | 1.094508643276276 | 1.0805007343452793 |
| h100 | NVIDIA H100 80GB HBM3 | faster than compiled HF on NVIDIA H100 80GB HBM3 | 1.1806230681162773 | 1.1405830930820766 | 1.035659528260572 | 1.0312960133411684 |
| t4-control-1 | Tesla T4 | faster than compiled HF on Tesla T4 | 1.670729910260442 | 1.5384649202219196 | 1.2177364925793768 | 1.2495723575399933 |
| t4-control-2 | Tesla T4 | faster than compiled HF on Tesla T4 | 1.6925066873273966 | 1.525809260685032 | 1.2836220458174865 | 1.2713101429174265 |

## Rule B (Modal T4 against Colab 3c43e08)

- t4-control-1: consistent = False (S = 0.04970099538278359)
  - humaneval greedy: {"rel_flashspec_compiled": 0.07808552716561146, "rel_hf_greedy_compiled": 0.09568921386961, "rule_a_ratio": [1.670729910260442, 1.6703915213699534], "same_side_of_1": true, "identical_outputs": {"flashspec_ucb": [10, 10], "flashspec_compiled": [10, 10], "hf_greedy": [10, 10], "hf_greedy_compiled": [10, 10], "hf_assisted": [10, 10]}}
  - humaneval T=0.7: {"rel_flashspec_compiled": 0.04466639075709434, "rel_hf_sample_compiled": 0.07521865198555175, "rule_a_ratio": [1.5384649202219196, 1.5026896386679338], "same_side_of_1": true, "identical_outputs": {"flashspec_ucb": [10, 10], "flashspec_compiled": [10, 10], "hf_sample": [0, 10], "hf_sample_compiled": [0, 10], "hf_assisted": [0, 10]}}
  - mt_bench greedy: {"rel_flashspec_compiled": 0.10185690180602207, "rel_hf_greedy_compiled": 0.054604908393477224, "rule_a_ratio": [1.2177364925793768, 1.2745206859837361], "same_side_of_1": true, "identical_outputs": {"flashspec_ucb": [10, 10], "flashspec_compiled": [10, 10], "hf_greedy": [10, 10], "hf_greedy_compiled": [10, 10], "hf_assisted": [10, 10]}}
  - mt_bench T=0.7: {"rel_flashspec_compiled": 0.0855143540804799, "rel_hf_sample_compiled": 0.05590360350397559, "rule_a_ratio": [1.2495723575399933, 1.2630258753083248], "same_side_of_1": true, "identical_outputs": {"flashspec_ucb": [10, 10], "flashspec_compiled": [10, 10], "hf_sample": [0, 10], "hf_sample_compiled": [0, 10], "hf_assisted": [0, 10]}}
- t4-control-2: consistent = False (S = 0.04970099538278359)
  - humaneval greedy: {"rel_flashspec_compiled": 0.06325492751558714, "rel_hf_greedy_compiled": 0.050000809106635256, "rule_a_ratio": [1.6925066873273966, 1.6703915213699534], "same_side_of_1": true, "identical_outputs": {"flashspec_ucb": [10, 10], "flashspec_compiled": [10, 10], "hf_greedy": [10, 10], "hf_greedy_compiled": [10, 10], "hf_assisted": [10, 10]}}
  - humaneval T=0.7: {"rel_flashspec_compiled": 0.05989512005315114, "rel_hf_sample_compiled": 0.047218678735995764, "rule_a_ratio": [1.525809260685032, 1.5026896386679338], "same_side_of_1": true, "identical_outputs": {"flashspec_ucb": [10, 10], "flashspec_compiled": [10, 10], "hf_sample": [0, 10], "hf_sample_compiled": [0, 10], "hf_assisted": [0, 10]}}
  - mt_bench greedy: {"rel_flashspec_compiled": 0.048619846914645035, "rel_hf_greedy_compiled": 0.04033740007267918, "rule_a_ratio": [1.2836220458174865, 1.2745206859837361], "same_side_of_1": true, "identical_outputs": {"flashspec_ucb": [10, 10], "flashspec_compiled": [10, 10], "hf_greedy": [10, 10], "hf_greedy_compiled": [10, 10], "hf_assisted": [10, 10]}}
  - mt_bench T=0.7: {"rel_flashspec_compiled": 0.05131347004791501, "rel_hf_sample_compiled": 0.04786179808654491, "rule_a_ratio": [1.2713101429174265, 1.2630258753083248], "same_side_of_1": true, "identical_outputs": {"flashspec_ucb": [10, 10], "flashspec_compiled": [10, 10], "hf_sample": [0, 10], "hf_sample_compiled": [0, 10], "hf_assisted": [0, 10]}}

## Run-to-run on Modal T4

Largest rel 0.15542901569367593 next to S = 0.04970099538278359
- humaneval greedy: {"rel_flashspec_compiled": 0.14627974904207577, "rel_hf_greedy_compiled": 0.15047456109250362, "rel_rule_a_ratio": 0.013034289344565514}
- humaneval T=0.7: {"rel_flashspec_compiled": 0.10723680964698261, "rel_hf_sample_compiled": 0.12598905608460795, "rel_rule_a_ratio": 0.00829439161432649}
- mt_bench greedy: {"rel_flashspec_compiled": 0.15542901569367593, "rel_hf_greedy_compiled": 0.09714492850195608, "rel_rule_a_ratio": 0.05410493455653343}
- mt_bench T=0.7: {"rel_flashspec_compiled": 0.14121586237517042, "rel_hf_sample_compiled": 0.10644104857373804, "rel_rule_a_ratio": 0.017396179778038565}

## Cross-GPU, tok/s median over t4-control-1

- a100 (NVIDIA A100-SXM4-40GB over Tesla T4):
  - humaneval greedy: {"flashspec_ucb": 1.617895368817397, "flashspec_compiled": 2.552611948650828, "hf_greedy": 1.8490411317223743, "hf_greedy_compiled": 2.9992726113398493, "hf_assisted": 1.8092538757851424}
  - humaneval T=0.7: {"flashspec_ucb": 1.7117510824966873, "flashspec_compiled": 2.6864237556839314, "hf_sample": 1.8556319634985046, "hf_sample_compiled": 2.910229438365528, "hf_assisted": 1.6712647983162376}
  - mt_bench greedy: {"flashspec_ucb": 1.5753856947982643, "flashspec_compiled": 2.612647754450029, "hf_greedy": 1.8363670432516523, "hf_greedy_compiled": 2.8916004320792665, "hf_assisted": 1.6726256008631466}
  - mt_bench T=0.7: {"flashspec_ucb": 1.6185279727984478, "flashspec_compiled": 2.547007566199325, "hf_sample": 1.845537159191743, "hf_sample_compiled": 2.8773673568469595, "hf_assisted": 1.7253727342891858}
- h100 (NVIDIA H100 80GB HBM3 over Tesla T4):
  - humaneval greedy: {"flashspec_ucb": 2.186032151964261, "flashspec_compiled": 3.895705722333504, "hf_greedy": 2.97356642503155, "hf_greedy_compiled": 5.762271793037062, "hf_assisted": 2.3517087250157616}
  - humaneval T=0.7: {"flashspec_ucb": 2.438329900626074, "flashspec_compiled": 4.096539022692816, "hf_sample": 3.0158245295228094, "hf_sample_compiled": 5.555412428779036, "hf_assisted": 2.6552239742508545}
  - mt_bench greedy: {"flashspec_ucb": 1.6599661212120915, "flashspec_compiled": 4.5721437117114085, "hf_greedy": 2.9142742074694263, "hf_greedy_compiled": 5.651529740541598, "hf_assisted": 1.8700932374109658}
  - mt_bench T=0.7: {"flashspec_ucb": 2.110937038317412, "flashspec_compiled": 4.611356334272705, "hf_sample": 2.9476168939307623, "hf_sample_compiled": 5.465881690835216, "hf_assisted": 2.0705581579553063}

## Informational: ratio of medians (not part of Rule A)

Each cell: ratio of median tok/s (compiled FlashSpec over compiled HF); `!` marks a cell where it and Rule A's median of per-prompt ratios fall on different sides of 1.

| run | humaneval greedy | humaneval T=0.7 | mt_bench greedy | mt_bench T=0.7 |
|---|---|---|---|---|
| a100 | 1.4314603191530306 | 1.4270373244192658 | 1.099558795892291 | 1.0815780514427737 |
| h100 | 1.1371110023977378 | 1.139957952691425 | 0.9845317645686805 ! | 1.030840323203324 |
| t4-control-1 | 1.6819398388089155 | 1.5459236549648585 | 1.216958805060194 | 1.221864206609911 |
| t4-control-2 | 1.6758072203725456 | 1.5201778085065807 | 1.2816078147399879 | 1.26026670471884 |

## Informational: cross-GPU over t4-control-2

- a100 (NVIDIA A100-SXM4-40GB over Tesla T4):
  - humaneval greedy: {"flashspec_ucb": 1.2830371746922005, "flashspec_compiled": 2.226866478958559, "hf_greedy": 1.5232991015835247, "hf_greedy_compiled": 2.6069873361577907, "hf_assisted": 1.5054328991170898}
  - humaneval T=0.7: {"flashspec_ucb": 1.417284071839432, "flashspec_compiled": 2.4262413715638993, "hf_sample": 1.5283444182604558, "hf_sample_compiled": 2.5845983339174214, "hf_assisted": 1.376789011716678}
  - mt_bench greedy: {"flashspec_ucb": 1.2909708985610264, "flashspec_compiled": 2.2611927855052993, "hf_greedy": 1.5413992306326325, "hf_greedy_compiled": 2.635568334647879, "hf_assisted": 1.3853868280297241}
  - mt_bench T=0.7: {"flashspec_ucb": 1.2715338298389582, "flashspec_compiled": 2.2318368068406724, "hf_sample": 1.5451620862288185, "hf_sample_compiled": 2.6005609250994803, "hf_assisted": 1.4192937550958653}
- h100 (NVIDIA H100 80GB HBM3 over Tesla T4):
  - humaneval greedy: {"flashspec_ucb": 1.7335858486897584, "flashspec_compiled": 3.3985645524917207, "hf_greedy": 2.449718930551945, "hf_greedy_compiled": 5.008604264630714, "hf_assisted": 1.9567954122762732}
  - humaneval T=0.7: {"flashspec_ucb": 2.0188718823572573, "flashspec_compiled": 3.6997857974021873, "hf_sample": 2.4839077343004954, "hf_sample_compiled": 4.933806770819624, "hf_assisted": 2.187375211323953}
  - mt_bench greedy: {"flashspec_ucb": 1.3602814613322058, "flashspec_compiled": 3.9570961518276104, "hf_greedy": 2.446166760481507, "hf_greedy_compiled": 5.15112415299427, "hf_assisted": 1.548943491573757}
  - mt_bench T=0.7: {"flashspec_ucb": 1.6583759452978553, "flashspec_compiled": 4.040739781407577, "hf_sample": 2.4678700434425496, "hf_sample_compiled": 4.940056858773481, "hf_assisted": 1.7032437135153027}

## Informational: hosts

- a100: {"commit": "ed20144", "bundle_seconds": 903.2079636540001, "cloud": "CLOUD_PROVIDER_OCI", "region": "us-east", "cpu_model": null, "cpu_vendor": "AuthenticAMD", "cpu_family": "25", "cpu_model_number": "1", "cpu_mhz": "3248.591", "cpu_count": 18, "gpu": "NVIDIA A100-SXM4-40GB", "driver": "620.70.06"}
- h100: {"commit": "ed20144", "bundle_seconds": 728.19907295, "cloud": "CLOUD_PROVIDER_UNSPECIFIED", "region": "eu-south", "cpu_model": null, "cpu_vendor": "GenuineIntel", "cpu_family": "6", "cpu_model_number": "143", "cpu_mhz": "2995.174", "cpu_count": 18, "gpu": "NVIDIA H100 80GB HBM3", "driver": "620.70.06"}
- t4-control-1: {"commit": "ed20144", "bundle_seconds": 1582.104713986, "cloud": "CLOUD_PROVIDER_GCP", "region": "ap-southeast", "cpu_model": null, "cpu_vendor": "GenuineIntel", "cpu_family": "6", "cpu_model_number": "85", "cpu_mhz": "2000.174", "cpu_count": 14, "gpu": "Tesla T4", "driver": "620.70.06"}
- t4-control-2: {"commit": "ed20144", "bundle_seconds": 1303.848848357, "cloud": "CLOUD_PROVIDER_AWS", "region": "us-west", "cpu_model": null, "cpu_vendor": "GenuineIntel", "cpu_family": "6", "cpu_model_number": "85", "cpu_mhz": "3126.941", "cpu_count": 18, "gpu": "Tesla T4", "driver": "620.70.06"}

## Summary (rounded to 3 significant figures)

**Rule B failed** for 2 of 2 Modal T4 runs. Rule B asked whether a Modal T4 reproduces the Colab 0.3.0 run (`3c43e08`) within S = 4.97%, the largest compiled-HF difference between earlier Colab T4 sessions. Median throughput differed from `3c43e08` by 4.47–10.2% for compiled FlashSpec and 4.03–9.57% for compiled HF (relative difference, |x − y| / min(x, y)); 11 of 16 values exceed S.

The two Modal T4 runs differed from each other in median throughput by up to 15.5%: t4-control-1 (GCP, ap-southeast; GenuineIntel family 6 model 85, 2000 MHz, 14 CPUs) and t4-control-2 (AWS, us-west; GenuineIntel family 6 model 85, 3127 MHz, 18 CPUs). Their Rule A ratios differed by at most 5.41%, and 200 of 200 prompt outputs were identical between them.

What that means: the Modal T4 numbers are not interchangeable with the Colab T4 tables in the README, and on Modal the host varies more from run to run than the Colab sessions did. GPUs are compared only within Modal, and each comparison is of a container (GPU and host CPU together), not of the GPU alone.

Output identity with `3c43e08` over both Modal T4 runs: greedy 200/200 prompts for every method, FlashSpec at T = 0.7 80/80, HuggingFace at T = 0.7 0/120. The cause of the HuggingFace sampled difference is not identified: the harness code is unchanged between `3c43e08` and the measured commit, and the prompts, generation settings and method order recorded in the JSONs are the same.

Median throughput over the Modal T4, as ranges across the four cells and both T4 runs as baseline (`t4-control-1` is the pre-registered one, `t4-control-2` is shown because the hosts differed). Each ratio compares one container with another, so at batch 1 it is partly a host-CPU comparison.

| run | GPU | compiled FlashSpec | compiled HF | eager HF |
|---|---|---|---|---|
| a100 | NVIDIA A100-SXM4-40GB | 2.23–2.69× | 2.58–3.00× | 1.52–1.86× |
| h100 | NVIDIA H100 80GB HBM3 | 3.40–4.61× | 4.93–5.76× | 2.45–3.02× |

Caveats: 2 runs on Tesla T4, 1 run on NVIDIA A100-SXM4-40GB and 1 run on NVIDIA H100 80GB HBM3; 10 prompts per set; every run on a different host with the CPU model masked; one model pair at batch 1. These rows do not show that FlashSpec is faster than compiled HuggingFace on any of these GPUs in general, and the Llama-3-8B H100 figures elsewhere in the docs remain design targets.
