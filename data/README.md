# Inputs and transformations

**Azure.** The 2021 [Microsoft Azure Functions Invocation Trace](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md) includes two weeks of calls starting January 31, 2021. Microsoft modified invocation timestamps. The original archive is [available from Microsoft](https://github.com/Azure/AzurePublicDataset/raw/master/data/AzureFunctionsInvocationTraceForTwoWeeksJan2021.rar), SHA-256 `8bb5d1c82e89e467062b6582996232df24edfebadbaf3287a8c985ca178ba92d`. Check the digest before extracting the single text file with a RAR5 reader. Run `python3 -m tools.azure PATH_TO_EXTRACTED_TXT` in this directory's parent to rebuild the derived counts.

Credit goes to Yanqi Zhang, Íñigo Goiri, Gohar Irfan Chaudhry, Rodrigo Fonseca, Sameh Elnikety, Christina Delimitrou and Ricardo Bianchini, [Faster and Cheaper Serverless Computing on Harvested Resources](https://www.microsoft.com/en-us/research/publication/faster-and-cheaper-serverless-computing-on-harvested-resources/), SOSP 2021. The original data and Blackout's adapted aggregate are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No endorsement is implied.

`azure-windows.json` aggregates arrivals reconstructed from completion minus duration, rounded down to the microsecond. We assign the first eight hex digits of the app modulo two to an ingress and of the function modulo three to a traffic class. These assignments, links, timing constraints, contention and budgets are hypothetical. Nothing here measures actual missed deadlines at Azure.

**Zurich.** `zurich.json` transcribes 16 numerical counts from the [ETH dissertation, Table 5.5](https://www.research-collection.ethz.ch/server/api/core/bitstreams/006af2cc-e045-4e0d-9e40-ec134158de21/content#page=136). See also [Storz et al., Nature (2023)](https://www.nature.com/articles/s41586-023-05885-0). These are published aggregates from a real experiment, with independent settings at two superconducting devices. There are no chronological records here. No new hardware job or time-dependent inference is implied.

**Code and conversation.** The other workload uses Microsoft's [Azure LLM inference samples](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md). Credit goes to Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki and Ricardo Bianchini, [Splitwise: Efficient generative LLM inference using phase splitting](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/), ISCA 2024. Both the original and the adapted aggregate are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The description says November 11, 2023. The CSV timestamps themselves are dated November 16. The replay uses the recorded timestamp differences and does not rely on the stated calendar day. Dispatcher A receives the code stream and B the conversation stream. The classes are prompt length tertiles fit separately on the training prefix. We use 896 and 2,260 tokens for code and 418 and 1,116 for conversation as upper cutoffs. Output length is ignored. Cluster geography and connectivity are assumptions.

| Raw file | SHA-256 |
|---|---|
| [Code](https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_code.csv) | `54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6` |
| [Conversation](https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_conv.csv) | `2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8` |

Run `python3 -B -m tools.splitwise code.csv conv.csv` to rebuild `llm-windows.json`. Both traces have been reduced to anonymous per-block counts for the published observation contract. No raw user content is present.

## Chronological partners

The [Functions](azure-pairs.json) and [inference](llm-pairs.json) files contain one row per simultaneous launch frame. There are 61,599 and 2,023 rows respectively. They are further adaptations of the Microsoft datasets above under CC BY 4.0, credited above. They use only relative frame index, delayed public code and the two anonymous private types. They include no app identifiers or user text.

To regenerate them from the same verified raw inputs, run `python3 -B -m tools.chronology azure.txt code.csv conversation.csv`. The importer first checks that the corresponding aggregate would be unchanged. Reconstructing every paired count from this ledger verifies consistency with the snapshot splits. The ledger is sufficient for policies that update only on simultaneous launches, with zero incremental loss and no learning on every other frame. Unpaired arrivals still affect the public codes, private busy bits and stream costs. Details are in the [delayed comparison](../docs/online.md).

## Additional processor records

The four source CSVs come from [ramkrip/qubitbellchsh at revision 9a9f0f6](https://github.com/ramkrip/qubitbellchsh/tree/9a9f0f62118006b32767882374d22331c58180e8). Credit goes to Prosanta Pal, Shubhanshu Karoliya, Gargee Sharma and Ramakrishna Podila. See [the associated paper on preparation nonstationarity](https://arxiv.org/abs/2601.08290). [ibm.json](ibm.json) contains derived equal-outcome statistics for each setting and repeat, the immutable upstream file names, blob identifiers and SHA-256 digests. We used the four QPU series at Fez qubits 0/1 and Torino qubits 40/41, excluding simulator and mitigation records. These 98,304 shots are separate from Zurich’s 1,048,576 shots. This package contains no source CSV from that repository. No endorsement or software license from that project is implied.

Place the four original files, preserving CRLF, together in a directory. Run `python3 -B -m tools.ibm DIRECTORY` from the source root, then `python3 -B -m experiments.instruments` and `python3 -B verify_instruments.py`. The [instrument note](../docs/instruments.md) explains what the secondary analysis can establish.
