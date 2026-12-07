# One-step flow matching with NUOX

Open `smile.ipynb` and **Run All**. The default `MODE="demo"` loads the bundled
teacher and student, generates samples live, and compares one-, two-, four-, and
eight-step generation. The final cell lets you change the number of sampling
steps without training again. Follow the [shared setup instructions](../README.md)
for local Jupyter/VS Code or Colab.

Set `MODE="train"` to train the teacher for 8,000 updates and distill the student
for 4,000 updates from the original initialization. This also regenerates the
teacher trajectories. Training outputs go to `.runs/flow_matching/` in the
repository root; the reference files are not overwritten.

The notebook keeps the endpoint loss, vector velocity constraint, NUOX optimizer,
and training update visible in both modes. Its setup and checkpoint helpers use
the same tested checkout as the package.

## Reference data

`reference/weights.npz` contains the exact teacher and student exponential-moving-
average parameters returned by the training helper. `reference/manifest.json`
records their checksum, architecture, data hash, training settings, source and
dependency versions, histories, and independently evaluated scores. Loading checks
that the requested settings match the reference. Changing training settings
requires training mode; changing sampling steps does not.

No optimizer state or training-trajectory cache is needed for demo mode. The
training curves describe the recorded run; generated samples and evaluation
scores are recomputed by the notebook. The comparison includes the additional
distillation training, and does not isolate a causal benefit of the constraint.

The smile dataset is the original 300-point data credited in the notebook.

## Verified CPU run

On four CPU cores in the pinned environment, full training through evaluation
took 122.9 seconds (11.7 seconds for the teacher and 100.9 seconds for the
student). A separate fresh-kernel demo Run All took 15.2 seconds, including
setup, compilation, evaluation, and plots. These are measurements, not runtime
guarantees for other machines. GPU and hosted Colab execution have not been
verified here.

| Independent evaluation | Ordinary flow | NUOX student |
| --- | ---: | ---: |
| One-step sliced Wasserstein-1 | 0.814053 | 0.059484 |
| Eight-step sliced Wasserstein-1 | 0.042158 | 0.042059 |

The student's held-out velocity drift is 8.83%. Both feasibility and generation
quality remain visible. Reloaded weights reproduce the recorded evaluation
scores, and a separate demo check rejects any call to training or trajectory
generation. The published notebook has four freshly generated figures and no
error or stderr outputs.
