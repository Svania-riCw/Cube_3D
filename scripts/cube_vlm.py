"""Structured Qwen3-VL reader: nine spatial visual tokens, six colour words per token."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

COLORS = ('white', 'red', 'green', 'yellow', 'orange', 'blue')
PROMPT = 'Read each cube sticker: white, red, green, yellow, orange, blue.\n'


class Reader(nn.Module):
    def __init__(self, folder, adapter=None, size=96, train_adapter=False, joint=False, task=None):
        super().__init__()
        if size not in (96,192):
            raise ValueError('Expected 96 or 192 pixels')
        self.size = size
        self.joint = joint
        self.d = d = size//32
        self.rows, self.cols = (2,3) if joint else (1,1)
        self.h, self.w = self.rows*d, self.cols*d
        if task is not None:
            self.h, self.w = task.grid
        processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
        tokenizer = processor.tokenizer
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            folder, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa')
        model.requires_grad_(False)
        # Prefix contains no labels from the cube. Each 32px square is
        # one visual token. At 192px we pool 2x2 tokens per sticker.
        prompt = task.prompt if task else (("Six unordered cube views. " if joint else "")+PROMPT)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        ids += [model.config.vision_start_token_id] + [model.config.image_token_id]*(self.h*self.w)
        if task is not None:
            ids += [model.config.vision_end_token_id]
        grid = torch.tensor([[1, 2*self.h, 2*self.w]])
        ids = torch.tensor([ids])
        pos, _ = model.model.get_rope_index(ids, grid)
        self.register_buffer('tokens', ids)
        self.register_buffer('pos', pos)
        self.register_buffer('grid', grid)
        words = [tokenizer.encode(' '+c, add_special_tokens=False) for c in COLORS]
        assert all(len(w) == 1 for w in words), words
        self.register_buffer('readout', model.lm_head.weight[[w[0] for w in words]].detach().clone())
        ip = processor.image_processor
        self.register_buffer('mean', torch.tensor(ip.image_mean).view(1,3,1,1))
        self.register_buffer('std', torch.tensor(ip.image_std).view(1,3,1,1))
        # Check fast vectorized patch packing against the official processor.
        probe = np.random.default_rng(4).integers(0,256,(32*self.h,32*self.w,3),dtype='uint8')
        ref = ip(images=[probe], return_tensors='pt', do_resize=False)
        assert torch.equal(ref.image_grid_thw, grid)
        torch.testing.assert_close(self.patchify(torch.from_numpy(probe[None])),
                                   ref.pixel_values.float(), atol=2e-5, rtol=1e-5)
        if adapter:
            self.backbone = PeftModel.from_pretrained(model.model, str(adapter), is_trainable=train_adapter)
        else:
            config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.,
                                target_modules=['q_proj', 'v_proj'], bias='none')
            self.backbone = get_peft_model(model.model, config)

    def patchify(self, x):
        x = (x.permute(0,3,1,2).float()/255 - self.mean)/self.std
        return (x.reshape(-1,3,self.h,2,16,self.w,2,16).permute(0,2,5,3,6,1,4,7)
                .unsqueeze(6).expand(-1,-1,-1,-1,-1,-1,2,-1,-1).reshape(-1,1536))

    def forward(self, x):
        if x.shape[1:] != (self.size,self.size,3) or (self.joint and len(x)%6):
            raise ValueError("Expected complete rectified RGB faces")
        if self.joint:
            # Merge six adjacent URFDLB views of the SAME cube. No labels or
            # scramble are supplied to the model. Undo this layout on output.
            x = (x.reshape(-1,2,3,self.size,self.size,3).permute(0,1,3,2,4,5)
                 .reshape(-1,2*self.size,3*self.size,3))
        n = len(x)
        result = self.backbone(input_ids=self.tokens.expand(n,-1),
                               position_ids=self.pos.expand(-1,n,-1),
                               image_grid_thw=self.grid.repeat(n,1),
                               pixel_values=self.patchify(x).bfloat16(), use_cache=False)
        d = self.d
        scores = F.linear(result.last_hidden_state[:,-self.h*self.w:].float(), self.readout.float())
        scores = scores.view(n,self.rows,3,d//3,self.cols,3,d//3,6).mean((3,6))
        return scores.permute(0,1,3,2,4,5).reshape(-1,9,6)


def data(folder, name):
    folder = Path(folder)
    if not (folder/(name+'.done')).exists():
        raise RuntimeError(f'Incomplete shard {name}')
    arr = np.load(folder/(name+'.npy'))
    x = torch.from_numpy(arr.reshape(-1,*arr.shape[-3:]))
    y = torch.from_numpy(np.load(folder/(name+'-labels.npy')).reshape(-1,9)).long()
    return x, y
