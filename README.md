# Assignment 4 — Edge LLM Coaching + GAN Experiments

## Edge LLM coaching (VBT)
An on-device session planner that:
1) simulates/ingests per-rep velocity data, 2) runs a rule-based VBT analyzer, and 3) uses a local Ollama model to output coaching decisions.

### Quick demo
1. Start Ollama (ensure `http://localhost:11434` is reachable).
2. (Optional) set the model name:
   - `export OLLAMA_MODEL="llama3.2:1b"` (or another pulled model)
3. Run:
   - `python edge_llm/run_session.py`

## GAN training (ImageNet 64x64)
Wasserstein GAN training code and related experiments live under:
`gangogh_project/improved_wgan_training/`

See that directory’s `README.md` for prerequisites, model configs, and dataset setup:
`gangogh_project/improved_wgan_training/README.md`

