import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """
    Implements positional encoding for transformer models using sinusoidal functions.
    """

    def __init__(self, d_model: int, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()

        # Create a matrix to hold positional encodings for all positions up to `max_len`.
        pe = torch.zeros(max_len, d_model)

        # Create a column vector of positions `[0, 1, 2, ..., max_len-1]`.
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # Create the division term for the sinusoidal functions.
        # This creates different frequencies for each dimension pair.
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        # Apply sine to even indices (0, 2, 4, ...).
        pe[:, 0::2] = torch.sin(position * div_term)

        # Apply cosine to odd indices (1, 3, 5, ...).
        pe[:, 1::2] = torch.cos(position * div_term)

        # Reshape from (max_len, d_model) to (max_len, 1, d_model) to match expected input shape.
        pe = pe.unsqueeze(0).transpose(0, 1)

        # Register as buffer so it's saved with the model but not trained.
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Add positional encoding to input, using only the relevant sequence length.
        return x + self.pe[: x.size(0), :]


class Transformer(nn.Module):
    def __init__(
        self,
        num_tokens: int,
        d_model: int = 256,
        head_count: int = 8,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        ff_dim: int = 2048,
        dropout: float = 0.1,
    ):
        super(Transformer, self).__init__()

        self.d_model = d_model
        self.embedding = nn.Embedding(num_tokens, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layers = nn.TransformerEncoderLayer(
            d_model, head_count, ff_dim, dropout, batch_first=False
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layers, num_encoder_layers
        )
        decoder_layers = nn.TransformerDecoderLayer(
            d_model, head_count, ff_dim, dropout, batch_first=False
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layers, num_decoder_layers
        )
        self.fc_out = nn.Linear(d_model, num_tokens)

    @staticmethod
    def generate_square_subsequent_mask(size):
        mask = (torch.triu(torch.ones(size, size)) == 1).transpose(0, 1)
        mask = (
            mask.float()
            .masked_fill(mask == 0, float("-inf"))
            .masked_fill(mask == 1, float(0.0))
        )
        return mask

    def encode(self, src, src_mask, src_padding_mask=None):
        """Encodes the source sequence."""

        src_emb = self.embedding(src) * math.sqrt(self.d_model)
        src_pos = self.pos_encoder(src_emb)

        return self.transformer_encoder(src_pos, src_mask, src_padding_mask)

    def decode(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor,
        memory_key_padding_mask=None,
        tgt_padding_mask=None,
    ):
        """Decodes the target sequence using the encoder's memory."""

        tgt_emb = self.embedding(tgt) * math.sqrt(self.d_model)
        tgt_pos = self.pos_encoder(tgt_emb)

        return self.transformer_decoder(
            tgt_pos,
            memory,
            tgt_mask,
            None,  # Optional memory_mask
            tgt_padding_mask,
            memory_key_padding_mask,
        )

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_mask: torch.Tensor,
        src_padding_mask: torch.Tensor,
        tgt_padding_mask: torch.Tensor,
        memory_key_padding_mask: torch.Tensor,
    ):
        """The forward pass of the Transformer model."""

        memory = self.encode(src, src_mask, src_padding_mask)
        output = self.decode(
            tgt, memory, tgt_mask, memory_key_padding_mask, tgt_padding_mask
        )

        return self.fc_out(output)

    def get_parameter_count(self) -> tuple[int, int]:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return total_params, trainable_params
