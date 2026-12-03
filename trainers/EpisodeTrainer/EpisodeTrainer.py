import torch

from trainers import BaseTrainer
from trainers.EpisodeTrainer import EpisodeTrainConfig
from trainers.TrainingContracts import StepSpec

class EpisodeTrainer(BaseTrainer[EpisodeTrainConfig]):

    def iter(self) -> float:
        s, a, r, t, m = tuple(t.to(self.train_config.device, non_blocking=True) for t in next(self.iter_data))
        

        self.model.reset_states(self.train_config.batch_size)
        

        C, T = self.model_config.context_len, s.shape[1]
        steps = [StepSpec(start=i, end=min(i + C, T)) for i in range(0, T, C)]
        per_window = self.train_config.detach_every or len(steps)       # None -> one window = full BPTT
        windows = [steps[i:i + per_window] for i in range(0, len(steps), per_window)]

        n_total = m.sum()
        total_loss = torch.zeros((), device=self.train_config.device)
        self.optimization.zero_grad()

        for i, window in enumerate(windows):
            is_episode_end = i == len(windows) - 1

            preds = []
            for step in window:
                for extension in self.training_extensions:
                    extension.before_chunk(self)
                sl = slice(step.start, step.end)
                preds.append(self.model(r[:, sl], s[:, sl], a[:, sl], t[:, sl]))

            lo, hi = window[0].start, window[-1].end
            m_w = m[:, lo:hi]
            if m_w.sum() == 0:                             # fully padded window: model.loss would be 0/0
                continue
            loss_w = self.model.loss(a[:, lo:hi], torch.cat(preds, dim=1), m_w) * (m_w.sum() / n_total)
            total_loss += loss_w.detach()

            for extension in self.training_extensions: 
                loss_w = extension.modify_loss(self, loss_w, is_episode_end)

            self.optimization.backward(loss_w)             # frees this window's graph
            

            for extension in self.training_extensions: 
                extension.post_backward(self)

            self.model.detach_states()      # detach at the end of a window. Placed here so W_0 can be learn
            

        return self.optimization.apply(self.model.parameters(), total_loss)