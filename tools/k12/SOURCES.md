# K12 input provenance

The generated ID order and aggregate counts contain no source text. The local data cache stays in build/.
The generator pins Git blobs and reads the two splits separately. It removes empty records and duplicate
whole records after Unicode NFKC, case and whitespace normalization, with training records taking precedence.
The unit is a review, file or complete response. Portions of files can still share boilerplate.

- [NSMC by Lucy Park](https://github.com/e9t/nsmc/tree/cc0670e872d4ac27bfe36c87456783004b39ef6c), CC0 1.0 per the project README. Use the document column in ratings_train.txt and ratings_test.txt separately. Korean movie reviews are a proxy for informal writing.
- [Kubernetes documentation contributors](https://github.com/kubernetes/website/tree/820d00d529b3e718d1f2b41d724dd238eb6761ff/content/ko/docs/concepts), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Count complete Korean Markdown pages. Train on containers/images, workloads/controllers/deployment, services-networking/service and storage/volumes. Evaluate on overview/components and architecture/nodes.
- [Shifter contributors](https://github.com/Easyno/shifter-780m/tree/cc0c9012f645ee3d9a46eb6f836b8f43d5a69878), Apache-2.0. English ARCHITECTURE.md vs SERVING.md. Python and C++ training files qwen4_ref.py, engine.py, main.cpp and eval_compaction.py. Evaluation files bench_ctx_curve.py, trace_compare.py and vision.cpp.
- answers.json contains new public synthetic assistant, JSON and XML tool examples for this project, Apache-2.0. The small held-out fixtures are smoke checks. No user prompts or production logs are collected.
- Qwen Team, [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920), Apache-2.0. Use the [archived tokenizer-compat vocabulary and special IDs](https://github.com/BroWang1/ai-archive/tree/ad8371d549ff46f4c28f7640a7e9d5d7aab91017/snapshots/Qwen/Qwen4-35B-A3B/849378c8db0d4537b7c6731738147378729d8920/tokenizer-compat) and [merges mirror](https://github.com/johnfink8/sfnx/blob/35835e88476f2d7c6fd20b11678a87fabbea9c2e/data/tokenizer-35b/merges.txt). Restoring CRLF and the final newline reproduces the archived LFS SHA-256. The split regex and ignore_merges follow the repository's Qwen4 BPE path. Pass the local tokenizer for the definitive EXL3 comparison.
