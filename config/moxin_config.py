from transformers import PretrainedConfig


class MoXinConfig(PretrainedConfig):
    model_type = "moxin"

    def __init__(
            self,
            dim: int = 768,
            n_moe_layers: int = 10,
            n_ff_layers: int = 2,
            n_q_heads: int = 8,
            n_kv_heads: int = 2,
            vocab_size: int = 9600,
            hidden_dim: int = 8 * 768 // 3,
            norm_eps: float = 1e-5,
            max_seq_len: int = 1024,
            rope_theta: int = 1e6,
            dropout: float = 0.0,
            num_experts_per_tok: int = 2,
            num_experts: int = 4,
            num_shared_experts: int = 1,
            loss_alpha: float = 0.1,
            **kwargs,
    ):
        self.dim = dim
        self.n_ff_layers = n_ff_layers
        self.n_moe_layers = n_moe_layers
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.norm_eps = norm_eps
        self.max_seq_len = max_seq_len
        self.rope_theta = rope_theta
        self.dropout = dropout
        self.num_experts_per_tok = num_experts_per_tok
        self.num_experts = num_experts
        self.num_shared_experts = num_shared_experts
        self.loss_alpha = loss_alpha
        super().__init__(**kwargs)
