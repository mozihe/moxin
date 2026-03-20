import torch
import torch.nn.functional as F


class FlowMatching:
    def __init__(self, timestep_sampling="uniform", inference_steps=10,
                 cfg_drop_rate=0.1, cfg_guidance_scale=1.5,
                 proprio_drop_rate=0.0):
        self.timestep_sampling = timestep_sampling
        self.inference_steps = inference_steps
        self.cfg_drop_rate = cfg_drop_rate
        self.cfg_guidance_scale = cfg_guidance_scale
        self.proprio_drop_rate = proprio_drop_rate

    def sample_timestep(self, batch_size, device):
        if self.timestep_sampling == "beta":
            t = torch.distributions.Beta(1.0, 3.0).sample((batch_size,))
        elif self.timestep_sampling == "logit_normal":
            t = torch.sigmoid(torch.randn(batch_size) * 1.0)
        else:
            t = torch.rand(batch_size)
        return t.to(device).clamp(1e-5, 1.0 - 1e-5)

    def compute_loss(self, action_expert, vlm_features, proprio, clean_actions,
                     action_mask=None, context_mask=None):
        B = clean_actions.shape[0]
        t = self.sample_timestep(B, clean_actions.device)
        noise = torch.randn_like(clean_actions)

        x_t = (1 - t[:, None, None]) * clean_actions + t[:, None, None] * noise
        v_target = noise - clean_actions

        cond_features = vlm_features
        cond_proprio = proprio
        if self.cfg_drop_rate > 0:
            drop_v = torch.rand(B, device=vlm_features.device) < self.cfg_drop_rate
            cond_features = vlm_features.clone()
            cond_features[drop_v] = 0.0
        if self.proprio_drop_rate > 0:
            drop_p = torch.rand(B, device=proprio.device) < self.proprio_drop_rate
            cond_proprio = proprio.clone()
            cond_proprio[drop_p] = 0.0

        v_pred = action_expert(cond_features, cond_proprio, x_t, t,
                               context_mask=context_mask, action_mask=action_mask)

        if action_mask is not None:
            mask = action_mask.unsqueeze(-1)
            se = (v_pred - v_target).pow(2) * mask
            return se.sum() / mask.sum().clamp_min(1.0) / v_pred.shape[-1]

        return F.mse_loss(v_pred, v_target)

    @torch.no_grad()
    def sample(self, action_expert, vlm_features, proprio, chunk_size, action_dim,
               num_steps=None, guidance_scale=None):
        num_steps = num_steps or self.inference_steps
        w = guidance_scale if guidance_scale is not None else self.cfg_guidance_scale
        B = vlm_features.shape[0]
        device = vlm_features.device
        use_cfg = w > 1.0

        x = torch.randn(B, chunk_size, action_dim, device=device)
        dt = 1.0 / num_steps

        null_features = torch.zeros_like(vlm_features) if use_cfg else None

        for i in range(num_steps, 0, -1):
            t = torch.full((B,), i / num_steps, device=device)
            t_mid = torch.full((B,), (i - 0.5) / num_steps, device=device)

            v1 = self._guided_velocity(action_expert, vlm_features, null_features, proprio, x, t, w, use_cfg)
            x_mid = x - v1 * (dt / 2)
            v2 = self._guided_velocity(action_expert, vlm_features, null_features, proprio, x_mid, t_mid, w, use_cfg)
            x = x - v2 * dt

        return x

    @staticmethod
    def _guided_velocity(action_expert, cond_feat, null_feat, proprio, x, t, w, use_cfg):
        v_cond = action_expert(cond_feat, proprio, x, t)
        if not use_cfg:
            return v_cond
        v_uncond = action_expert(null_feat, proprio, x, t)
        return v_uncond + w * (v_cond - v_uncond)
