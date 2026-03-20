import h5py
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF
from model.utils import image2tensor


class VLADataset(Dataset):
    def __init__(self, hdf5_path, tokenizer, preprocess=None, max_length=512,
                 action_chunk_size=16, image_special_token='@' * 196,
                 num_obs_frames=1, augment=True):
        super().__init__()
        self.hdf5_path = hdf5_path
        self.tokenizer = tokenizer
        self.preprocess = preprocess
        self.max_length = max_length
        self.chunk_size = action_chunk_size
        self.num_obs_frames = num_obs_frames
        self.augment = augment
        if num_obs_frames > 1:
            self.image_token = '\n'.join([image_special_token] * num_obs_frames)
        else:
            self.image_token = image_special_token
        self.episode_keys, self.lengths, self.action_stats, self.proprio_stats = self._scan_episodes()
        self.cumulative = np.cumsum(self.lengths)

    @staticmethod
    def _compute_stats(data):
        return {
            'mean': data.mean(axis=0).astype(np.float32),
            'std': data.std(axis=0).astype(np.float32).clip(min=1e-6),
        }

    def _scan_episodes(self):
        keys, lengths = [], []
        all_actions, all_proprios = [], []
        with h5py.File(self.hdf5_path, 'r') as f:
            episodes = f['episodes']
            for k in sorted(episodes.keys()):
                T = episodes[k]['actions'].shape[0]
                keys.append(k)
                lengths.append(T)
                all_actions.append(episodes[k]['actions'][:])
                all_proprios.append(episodes[k]['proprio'][:])

        action_stats = self._compute_stats(np.concatenate(all_actions, axis=0))
        proprio_stats = self._compute_stats(np.concatenate(all_proprios, axis=0))
        return keys, lengths, action_stats, proprio_stats

    def normalise_action(self, action):
        return (action - self.action_stats['mean']) / self.action_stats['std']

    def denormalise_action(self, action):
        return action * self.action_stats['std'] + self.action_stats['mean']

    def normalise_proprio(self, proprio):
        return (proprio - self.proprio_stats['mean']) / self.proprio_stats['std']

    def denormalise_proprio(self, proprio):
        return proprio * self.proprio_stats['std'] + self.proprio_stats['mean']

    def __len__(self):
        return int(self.cumulative[-1])

    def _locate(self, index):
        ep_idx = np.searchsorted(self.cumulative, index, side='right')
        t = index - (self.cumulative[ep_idx - 1] if ep_idx > 0 else 0)
        return self.episode_keys[ep_idx], int(t)

    def _augment_frames(self, pil_images):
        fn_idx, b, c, s, h = T.ColorJitter.get_params(
            (0.7, 1.3), (0.7, 1.3), (0.8, 1.2), (-0.02, 0.02))
        H, W = pil_images[0].height, pil_images[0].width
        angle, trans, scale, shear = T.RandomAffine.get_params(
            [0, 0], (0.04, 0.04), None, None, (H, W))
        out = []
        for img in pil_images:
            for i in fn_idx:
                if i == 0: img = TF.adjust_brightness(img, b)
                elif i == 1: img = TF.adjust_contrast(img, c)
                elif i == 2: img = TF.adjust_saturation(img, s)
                elif i == 3: img = TF.adjust_hue(img, h)
            out.append(TF.affine(img, angle, list(trans), scale, list(shear)))
        return out

    def _tokenize_prompt(self, instruction):
        messages = [{"role": "user", "content": f"{self.image_token}{instruction}"}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False)
        return self.tokenizer(text).input_ids[:self.max_length]

    def __getitem__(self, index):
        ep_key, t = self._locate(index)
        N = self.num_obs_frames

        with h5py.File(self.hdf5_path, 'r') as f:
            ep = f['episodes'][ep_key]
            frame_indices = [max(0, t - N + 1 + i) for i in range(N)]
            images_np = [ep['images'][fi] for fi in frame_indices]
            proprio = ep['proprio'][t].astype(np.float32)
            raw_inst = ep['instruction'][()]
            instruction = raw_inst.decode('utf-8') if isinstance(raw_inst, bytes) else str(raw_inst)

            T = ep['actions'].shape[0]
            raw_chunk = ep['actions'][t:min(t + self.chunk_size, T)].astype(np.float32)

        proprio = self.normalise_proprio(proprio)
        chunk = self.normalise_action(raw_chunk)
        valid_actions = chunk.shape[0]
        if valid_actions < self.chunk_size:
            pad = np.zeros((self.chunk_size - valid_actions, chunk.shape[1]), dtype=np.float32)
            chunk = np.concatenate([chunk, pad], axis=0)

        action_mask = torch.zeros(self.chunk_size)
        action_mask[:valid_actions] = 1.0

        raw_ids = self._tokenize_prompt(instruction)
        real_len = len(raw_ids)
        input_ids = raw_ids + [self.tokenizer.pad_token_id] * (self.max_length - real_len)
        X = torch.tensor(input_ids, dtype=torch.long)

        context_mask = torch.zeros(self.max_length, dtype=torch.bool)
        context_mask[:real_len] = True

        pil_images = [Image.fromarray(im) for im in images_np]
        if self.augment:
            pil_images = self._augment_frames(pil_images)
        image_tensors = torch.cat([image2tensor(img, self.preprocess) for img in pil_images], dim=0)

        return X, image_tensors, torch.from_numpy(chunk), torch.from_numpy(proprio), action_mask, context_mask
