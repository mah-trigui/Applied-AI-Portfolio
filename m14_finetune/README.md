# Churn summary experiment | prepared, not trained

Can a 4-bit Qwen2.5-1.5B-Instruct model learn a strict reporting format
with LoRA adapters? The input already contains a synthetic churn score;
this tests summary generation, not prediction. A deterministic template
is the simplest solution to this task and defines the reference answers.

`python -m m14_finetune.src.make_dataset` regenerates 1,500 synthetic
records. Risk is a noisy rule based on standardized features. The driver
is the largest adverse deviation above 0.5 standard deviations. The same
seeded 1,200/300 split and exact three-line metric apply to both variants.

See [GPU run instructions](M14_STEPS.md). No training, model improvement,
hosted baseline result or inference cost saving is claimed.
