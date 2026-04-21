import os

import matplotlib.pyplot as plt
import torch

from prot_forge.model.DiT import MNISTDiffusionTransformer
from prot_forge.noise_scheduler import LinearAlpha, LinearBeta
from prot_forge.probability_path import GaussianConditionalProbabilityPath
from prot_forge.sampler import MNISTSampler
from prot_forge.trainer import CFGTrainer
from prot_forge.utils import visualize_output

device = "cuda" if torch.cuda.is_available() else "cpu"


class MNISTCFGTrainer(CFGTrainer):
    """
    CFG Trainer with MNIST-specific callback
    """

    def checkpoint(self, step: int):
        # Save model
        torch.save(self.model.state_dict(), os.path.join(self.output_dir, f"step_{step:6d}_model.pt"))
        torch.save(self.opt.state_dict(), os.path.join(self.output_dir, f"step_{step:6d}_opt.pt"))

        # Save output visualization
        visualize_output(
            self.model, self.path, save_path=os.path.join(self.output_dir, f"step_{step:6d}_output.png"), use_tqdm=False
        )


#################
# Training code #
#################

# Initialize probability path
path = GaussianConditionalProbabilityPath(
    p_data=MNISTSampler(), p_simple_shape=[1, 32, 32], alpha=LinearAlpha(), beta=LinearBeta()
).to(device)

# Initialize model
dit = MNISTDiffusionTransformer(
    patch_size=4,
    num_layers=8,
    dim=256,
    heads=8,
).to(device)

# Initialize trainer
trainer = MNISTCFGTrainer(path=path, eta=0.35, null_label=10)

# Train! You should have reasonable results in ~15 A100 minutes
losses, steps = trainer.train(model=dit, num_steps=20000, lr=0.4e-3, batch_size=256, ckpt_every=1000)

plt.plot(steps, losses)
plt.xlabel("Step")
plt.ylabel("Loss")
plt.title("Loss vs. Step")
plt.show()
