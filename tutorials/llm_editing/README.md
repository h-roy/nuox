# Edit one fact with NUOX

Open `llm_editing.ipynb` and run the cells in order. Follow the shared
[local and Colab setup instructions](../README.md) first; this tutorial uses the
separate LLM environment because EasyDeL needs a different Flax/Optax profile.

The default `MODE="demo"` loads the pinned original Qwen model and the bundled
edited matrix. Both the comparison table and your own questions are evaluated
live. The first model download is about 1 GB; the model is converted to float32
in memory. CPU execution is supported, with slower loading, compilation, and
generation than a supported GPU.

Set `MODE="train"` and Run All to train the original 500-update edit yourself.
The loss, constraint, NUOX optimizer, and update are visible in the notebook.
Training starts from the original matrix and writes a new checkpoint to
`.runs/llm_editing/`; it does not overwrite the bundled reference.

## The reference edit

The supplied example changes the Eiffel Tower's city answer from Paris to Rome
using Euclidean geometry at layer 20. The checkpoint stores the exact full
edited matrix, subject direction, training history, model identity, original
matrix checksum, package versions, and measured endpoint metrics. Its manifest
and checksum are checked before use.

Changing the subject, target answer, geometry, or layer requires training mode
or a matching checkpoint. Changing a question in the final interactive section
does not require retraining.

The held-out table deliberately includes an implied country, construction
history, and an unrelated landmark. Layer-level preservation does not guarantee
unchanged answers, and all generated answers remain visible in the tutorial.

## Files

- `llm_editing.ipynb`: the mathematical example, demo/training switch, and live questions.
- `qwen.py`: native model loading, forward passes, tokenization, and display helpers.
- `demo.py`: exact checkpoint export and compatibility checks.
- `reference/`: the verified edited weights and recorded training results.

The model itself stays in the Hugging Face cache rather than this repository.

## Verified CPU run

The 500 editing updates took **225.2 seconds**, including compilation, on four
CPU cores. The final answer NLL was **9.346e-5** and the maximum constraint
residual was **1.198e-7**. The default demo completed from a fresh kernel in
**56.1 seconds** with the original model already downloaded; a first download
adds time. All five before/after comparisons matched the training run after
reloading the checkpoint, and a new question was generated live.

The saved notebook has sequential execution counts, an inline history plot, and
no error or stderr outputs. Details are in `reference/validation.json`; GPU and
Colab hardware execution have not been independently measured.
