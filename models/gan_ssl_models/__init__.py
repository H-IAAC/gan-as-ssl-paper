"""Model code used in the paper, frozen so the experiments do not depend on a Minerva branch.

- gans.py: TCGAN / TTSGAN (generators, discriminators, encoders) and the GAN LightningModule.
  Copy of minerva/models/nets/time_series/gans.py from Minerva-Dev branch
  205-feature-request-add-tcgan-and-timegan (commit 20f5954).
- lfr.py: LearnFromRandomnessModel. Copy of minerva/models/ssl/lfr.py with the fix used in the
  paper (the input `x` is not flattened before the random projectors).

Everything else (TFC, CNN_PF, LFR HAR architectures, MLP, data modules, pipeline) is imported
from the `minerva` package.
"""
