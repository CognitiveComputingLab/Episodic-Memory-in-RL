"""Records what the pre-refactor training code computes, for tests/test_parity.py.

It only runs on the old code (git tag pre-training-refactor), with this file and tests/builders.py copied in:

    python -m tests.golden.generate

Contents of pre_refactor.pt:
    model         initial model weights
    batch         states, actions, returns, timesteps, mask: 4 full episodes of 8 steps (chunks of 3, 3 and 2)
    short_mask    a mask in which the episodes have lengths 8, 5, 3 and 7
    predictions   the full unroll of `batch`
    bptt          loss per batch and final weights of 5 AdamW steps of full BPTT on `batch`
    truncated     detach_every -> model gradients accumulated over one episode batch, masked by short_mask, no SG
    sg            (predictor, detach_every) -> predictor weights, g_scale, rho, and the model's and the predictor's
                  gradients accumulated over one episode batch (nothing steps; g_scale and rho stay fixed)
"""
from pathlib import Path

import torch

import trainers  # noqa: F401  (import order: trainers before configs' lazy imports)
from configs import SyntheticGradientConfig
from tests.builders import ACT_DIM, DTI, ENV, OBS_DIM
from trainers.EpisodeTrainer import EpisodeTrainConfig, EpisodeTrainer, SyntheticGradientExtension
from trainers.TrainingContracts import OptimizationPolicy

B, T = 4, 8
PREDICTORS = {
    "full": SyntheticGradientConfig(predictor="full", full_centre_input=True, output_clamp="element",
                                    train_rows="cuts", inject_balanced=True),
    "probe": SyntheticGradientConfig(predictor="probe", n_probes=4, probe_d_model=8, probe_context=True,
                                     probe_memory_conditioning=True, output_clamp="norm", train_rows="cuts",
                                     inject_balanced=True),
}


def make_trainer(weights, detach_every, extensions=(), lr=0.0):
    model = DTI.get_model(ENV)
    if weights is not None:
        model.load_state_dict(weights)
    config = EpisodeTrainConfig(
        lr=lr, batches=0, batch_size=B, seed=0, eval_seed=0, eval_every=1, eval_eps=1, target_return=0, grad_clip=None,
        device="cpu", do_wandb=False, project_name="", group_name=None, run_name="", checkpoint_every=1,
        checkpoint_path=None, resume_from=None, detach_every=detach_every, synthetic_grads=None)
    trainer = EpisodeTrainer(model, DTI, ENV, None, config, extensions)
    trainer.optim = torch.optim.AdamW(model.parameters(), lr=lr)
    trainer.optimization = OptimizationPolicy(trainer.optim, None)
    return trainer


def grads(module):
    return {n: torch.zeros_like(p) if p.grad is None else p.grad.clone() for n, p in module.named_parameters()}


def weights_of(module):
    return {n: t.clone() for n, t in module.state_dict().items()}


def main() -> None:
    torch.manual_seed(0)
    weights = weights_of(make_trainer(None, None).model)
    batch = (torch.randn(B, T, OBS_DIM), torch.randint(0, ACT_DIM, (B, T, 1), dtype=torch.int32),
             torch.randn(B, T, 1), torch.arange(T).repeat(B, 1), torch.ones(B, T))
    short_mask = (torch.arange(T) < torch.tensor([8, 5, 3, 7])[:, None]).float()
    out = {"model": weights, "batch": batch, "short_mask": short_mask, "truncated": {}, "sg": {}}

    trainer = make_trainer(weights, None, lr=1e-2)
    s, a, r, t, _ = batch
    trainer.model.reset_states(B)
    with torch.no_grad():
        C = DTI.context_len
        out["predictions"] = torch.cat(
            [trainer.model(r[:, i:i + C], s[:, i:i + C], a[:, i:i + C], t[:, i:i + C]) for i in range(0, T, C)], dim=1)
    trainer.iter_data = iter([batch] * 5)
    out["bptt"] = {"losses": [trainer.iter() for _ in range(5)], "model": weights_of(trainer.model)}

    for detach_every in (1, 2):
        trainer = make_trainer(weights, detach_every)
        trainer.iter_data = iter([(*batch[:4], short_mask)])
        trainer.iter()
        out["truncated"][detach_every] = grads(trainer.model)

    for name, config in PREDICTORS.items():
        for detach_every in (1, 2):
            extension = SyntheticGradientExtension(config)
            trainer = make_trainer(weights, detach_every, (extension,))
            manager = extension._managers()[0]
            torch.manual_seed(1)
            with torch.no_grad():
                for p in manager.predictor.parameters():
                    p.add_(0.1 * torch.randn_like(p))       # non-zero heads, so ghat is not trivially 0
                manager.g_scale.copy_(1e-3 * (1 + torch.arange(len(manager.g_scale))))
                manager.rho.fill_(0.4)
            entry = {"predictor": weights_of(manager.predictor), "g_scale": manager.g_scale.clone(), "rho": 0.4}
            trainer.iter_data = iter([batch])
            extension.before_batch(trainer)
            trainer.iter()                                  # not after_batch: it would clip and step the predictor
            entry["model_grads"] = grads(trainer.model)
            entry["predictor_grads"] = grads(manager.predictor)
            assert all(g.abs().sum() > 0 for g in entry["predictor_grads"].values())
            out["sg"][name, detach_every] = entry

    path = Path(__file__).with_name("pre_refactor.pt")
    torch.save(out, path)
    print(f"Saved {path} ({path.stat().st_size / 1024:.0f} KB); bptt losses {out['bptt']['losses']}")


if __name__ == "__main__":
    main()
