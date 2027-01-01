from dataclasses import dataclass, fields

import yaml


@dataclass
class TrainConfig:
    
    batch_size: int = 32
    grad_accum_steps: int = 4
    max_steps: int = 3000
    warmup_steps: int = 100
    lr_max: float = 3e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    
    log_interval: int = 20          
    eval_interval: int = 250        
    eval_iters: int = 50            
    checkpoint_interval: int = 250 
    seed: int = 1337
    precision: str = "auto"
    out_dir: str = "checkpoints"

    def tokens_per_step(self, block_size):
        return self.batch_size * self.grad_accum_steps * block_size


def load_train_config(path):
    with open(path, "r", encoding="utf-8") as f:
        values = yaml.safe_load(f)

    known = {f.name for f in fields(TrainConfig)}
    cfg = TrainConfig(**{k: v for k, v in values.items() if k in known})
    for name in ("lr_max", "min_lr_ratio", "weight_decay", "beta1", "beta2", "grad_clip"):
        setattr(cfg, name, float(getattr(cfg, name)))
    return cfg
    