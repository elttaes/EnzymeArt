import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer
from transformers.models.esm.modeling_esm import (
    EsmContactPredictionHead,
    EsmEmbeddings,
    EsmForMaskedLM,
    EsmIntermediate,
    EsmLMHead,
    EsmModel,
    EsmOutput,
    EsmPreTrainedModel,
    EsmSelfOutput,
)


class RotaryEmbedding(nn.Module):
    """Apply rotary position embeddings to queries and keys."""

    def __init__(self, head_size):
        super().__init__()
        exponents = torch.arange(0, head_size, 2).float() / head_size
        self.register_buffer("inv_freq", (10000**exponents).reciprocal())
        self._cached_positions = None
        self._cos = None
        self._sin = None

    def forward(self, query, key):
        rotary_shape = (key.size(-2), key.device, self.inv_freq.dtype)
        if self._cached_positions != rotary_shape:
            positions = torch.arange(key.size(-2), device=key.device, dtype=self.inv_freq.dtype)
            angles = torch.outer(positions, self.inv_freq).repeat(1, 2)
            self._cos = angles.cos()
            self._sin = angles.sin()
            self._cached_positions = rotary_shape

        def rotate(tensor):
            first, second = tensor.chunk(2, dim=-1)
            return tensor * self._cos + torch.cat((-second, first), dim=-1) * self._sin

        return rotate(query), rotate(key)


class ModifiedEsmSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_size = config.hidden_size // self.num_heads
        if self.num_heads * self.head_size != config.hidden_size:
            raise ValueError("ESM hidden size must be divisible by the number of attention heads")
        self.query = nn.Linear(config.hidden_size, config.hidden_size)
        self.key = nn.Linear(config.hidden_size, config.hidden_size)
        self.value = nn.Linear(config.hidden_size, config.hidden_size)
        self.rotary_embeddings = (
            RotaryEmbedding(self.head_size) if config.position_embedding_type == "rotary" else None
        )

    def _split_heads(self, tensor):
        return tensor.unflatten(-1, (self.num_heads, self.head_size)).transpose(1, 2)

    def forward(self, hidden_states, attention_mask):
        query = self._split_heads(self.query(hidden_states))
        key = self._split_heads(self.key(hidden_states))
        value = self._split_heads(self.value(hidden_states))

        query = query * self.head_size**-0.5
        if self.rotary_embeddings is not None:
            query, key = self.rotary_embeddings(query, key)

        context = F.scaled_dot_product_attention(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            attn_mask=attention_mask,
            scale=1.0,
        )
        return context.transpose(1, 2).contiguous().flatten(2)


class ModifiedEsmAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self = ModifiedEsmSelfAttention(config)
        self.output = EsmSelfOutput(config)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, hidden_states, attention_mask):
        attended = self.self(self.LayerNorm(hidden_states), attention_mask)
        return self.output(attended, hidden_states)


class StandardCrossAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, dropout=0.0):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.attn_dropout = dropout
        self.Wq = nn.Linear(hidden_size, hidden_size)
        self.Wkv = nn.Linear(hidden_size, 2 * hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

    def _split_heads(self, tensor):
        return tensor.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)

    def forward(self, x, context):
        query = self._split_heads(self.Wq(x))
        key, value = self.Wkv(context).chunk(2, dim=-1)
        mixed = F.scaled_dot_product_attention(
            query,
            self._split_heads(key),
            self._split_heads(value),
            dropout_p=self.attn_dropout if self.training else 0.0,
        )
        return self.out_proj(mixed.transpose(1, 2).contiguous().flatten(2))


class PreNormCrossAttention(nn.Module):
    def __init__(self, config, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(config.hidden_size)
        self.flash_attention = StandardCrossAttention(config.hidden_size, 16, dropout=dropout)
        self.scale = nn.Parameter(torch.zeros(1))

    def forward(self, x, context):
        update = self.flash_attention(self.norm(x), self.norm(context))
        return x + self.scale * update


class ModifiedEsmLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = ModifiedEsmAttention(config)
        self.intermediate = EsmIntermediate(config)
        self.output = EsmOutput(config)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.cross_attention_seq_struct = PreNormCrossAttention(config)

    def forward(self, hidden_states, context, attention_mask):
        hidden_states = self.attention(hidden_states, attention_mask)
        hidden_states = self.cross_attention_seq_struct(hidden_states, context)
        intermediate = self.intermediate(self.LayerNorm(hidden_states))
        return self.output(intermediate, hidden_states)


class ModifiedEsmEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layer = nn.ModuleList(ModifiedEsmLayer(config) for _ in range(config.num_hidden_layers))
        self.emb_layer_norm_after = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, hidden_states, context, attention_mask):
        for layer in self.layer:
            hidden_states = layer(hidden_states, context, attention_mask)
        return self.emb_layer_norm_after(hidden_states)


class ModifiedEsmModel(EsmModel):
    supports_gradient_checkpointing = False

    def __init__(self, config):
        if config.is_decoder or config.add_cross_attention:
            raise ValueError("EnzymeArt requires an encoder-only ESM configuration")
        if config.position_embedding_type in {"relative_key", "relative_key_query"}:
            raise ValueError("EnzymeArt requires ESM attention without relative key embeddings")
        EsmPreTrainedModel.__init__(self, config)
        self.embeddings = EsmEmbeddings(config)
        if config.position_embedding_type == "rotary":
            self.embeddings.position_embeddings = nn.Embedding(
                config.max_position_embeddings, config.hidden_size, padding_idx=config.pad_token_id
            )
        self.encoder = ModifiedEsmEncoder(config)
        self.contact_head = EsmContactPredictionHead(
            in_features=config.num_hidden_layers * config.num_attention_heads, bias=True
        )
        self.post_init()

    def forward(self, input_ids, context, attention_mask):
        dtype = self.embeddings.word_embeddings.weight.dtype
        mask = (1.0 - attention_mask[:, None, None, :].to(dtype)) * torch.finfo(dtype).min
        hidden_states = self.embeddings(input_ids=input_ids, attention_mask=attention_mask)
        return self.encoder(hidden_states, context, mask)


class EsmForEnzymeArt(EsmForMaskedLM):
    supports_gradient_checkpointing = False

    def __init__(self, config, dropout=0.1):
        tokenizer = AutoTokenizer.from_pretrained(config.name_or_path)
        config.hidden_dropout_prob = dropout
        EsmPreTrainedModel.__init__(self, config)

        self.esm = ModifiedEsmModel(config)
        self.lm_head = EsmLMHead(config)
        self.func_proj = nn.Linear(768, config.hidden_size)
        self.post_init()

        self.mask_id = tokenizer.mask_token_id
        self.pad_id = tokenizer.pad_token_id
        self.bos_id = tokenizer.cls_token_id
        self.eos_id = tokenizer.eos_token_id
        self.x_id = tokenizer.convert_tokens_to_ids("X")
        self.tokenizer = tokenizer

    def forward(self, input_ids, func):
        """Return logits and last_hidden_state for the supplied sequence and text features."""
        context = self.func_proj(func)
        hidden_states = self.esm(input_ids, context, input_ids.ne(self.pad_id))
        return {"logits": self.lm_head(hidden_states), "last_hidden_state": hidden_states}
