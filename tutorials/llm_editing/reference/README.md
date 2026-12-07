# Reference edited weights

`weights.npz` contains the exact full edited layer-20 down-projection matrix
(`theta`) and the subject direction (`u`). It does not contain the full model.
`manifest.json` identifies the original model, the trained edit, the array
checksum, the completed training history, and the measured software environment.

The original weights are from
[Qwen/Qwen2.5-0.5B-Instruct, revision 7ae5576](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775).
The Qwen model is distributed under the Apache License 2.0, reproduced in
[LICENSE](LICENSE). The NUOX tutorial modifies its layer-20
`mlp.down_proj.kernel` with 500 constrained editing updates for the
counterfactual **Eiffel Tower → Rome** example. All other model weights are
loaded unchanged from the pinned original model.

The notebook loads these arrays only in demo mode. Training mode starts from the
original model and writes new artifacts under `.runs/llm_editing/`.
