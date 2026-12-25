# Optional personal GPU run

1. Attach only `dataset.jsonl` and `src/score.py` to a personal Kaggle
   notebook. Select a free GPU if available. Enable internet for model and
   package downloads. Never upload the repository, private logs or keys.
2. Run `%pip install "trl>=0.23,<1" "transformers>=4.56,<5" peft datasets accelerate bitsandbytes`.
   Restart the kernel and set `INPUT` in `kaggle_notebook.py` to the folder
   containing both files. Paste the script into a cell and run it.
3. Compare `base` and `qlora` in `eval_finetune.json`. Download `base.jsonl`
   and `qlora.jsonl` to check each with `python -m m14_finetune.src.score PATH`.
   Keep weights and raw predictions out of Git. Record the GPU, versions,
   loss and both exact-match counts. Report ties or regressions as measured.

No API is needed. Optional only: `python -m m14_finetune.src.api_baseline --run-300`
sends 300 synthetic prompts to the configured provider. Skip it unless a
personal free model and sufficient quota are confirmed.
