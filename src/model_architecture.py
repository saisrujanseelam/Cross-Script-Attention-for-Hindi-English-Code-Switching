

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from typing import Optional, Tuple


class AdapterLayer(nn.Module):
    """
    Bottleneck adapter layer for parameter-efficient fine-tuning.
    
    Architecture:
        input -> down_project -> activation -> up_project -> residual
    
    Args:
        hidden_size: Size of input/output
        adapter_size: Size of bottleneck (default: 128)
        activation: Activation function (default: ReLU)
    """
    
    def __init__(
        self,
        hidden_size: int,
        adapter_size: int = 128,
        activation: str = 'relu'
    ):
        super().__init__()
        
        self.down_project = nn.Linear(hidden_size, adapter_size)
        
        # Select activation function
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'gelu':
            self.activation = nn.GELU()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        else:
            self.activation = nn.ReLU()
        
        self.up_project = nn.Linear(adapter_size, hidden_size)
        
        # Initialize with small values for stability
        nn.init.normal_(self.down_project.weight, std=1e-3)
        nn.init.normal_(self.up_project.weight, std=1e-3)
        nn.init.zeros_(self.down_project.bias)
        nn.init.zeros_(self.up_project.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with residual connection.
        
        Args:
            x: Input tensor [batch_size, seq_len, hidden_size]
        
        Returns:
            Output tensor [batch_size, seq_len, hidden_size]
        """
        residual = x
        
        # Bottleneck transformation
        x = self.down_project(x)
        x = self.activation(x)
        x = self.up_project(x)
        
        # Residual connection
        return x + residual


class BaselineModel(nn.Module):
    """
    Baseline model: Frozen HingRoBERTa + classification head.
    
    No trainable parameters in the encoder.
    
    Args:
        model_name: HuggingFace model name
        num_pos_tags: Number of POS tag classes
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        model_name: str = 'l3cube-pune/hindi-roberta',
        num_pos_tags: int = 14,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Load and freeze encoder
        self.encoder = AutoModel.from_pretrained(model_name)
        for param in self.encoder.parameters():
            param.requires_grad = False
        
        hidden_size = self.encoder.config.hidden_size
        
        # Classification head
        self.dropout = nn.Dropout(dropout)
        self.pos_classifier = nn.Linear(hidden_size, num_pos_tags)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
        
        Returns:
            Logits for POS tags [batch_size, seq_len, num_pos_tags]
        """
        # Get encoder outputs (frozen)
        with torch.no_grad():
            outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
        
        sequence_output = outputs.last_hidden_state  # [batch, seq, hidden]
        
        # Apply dropout and classify
        sequence_output = self.dropout(sequence_output)
        logits = self.pos_classifier(sequence_output)
        
        return logits
    
    def count_parameters(self) -> Tuple[int, int]:
        """
        Count total and trainable parameters.
        
        Returns:
            (total_params, trainable_params)
        """
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


class AdapterOnlyModel(nn.Module):
    """
    Adapter-only model: Frozen HingRoBERTa + adapter modules.
    
    No morphological features, only adapters for task specialization.
    
    Args:
        model_name: HuggingFace model name
        num_pos_tags: Number of POS tag classes
        adapter_size: Bottleneck size for adapters
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        model_name: str = 'l3cube-pune/hindi-roberta',
        num_pos_tags: int = 14,
        adapter_size: int = 128,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Load and freeze encoder
        self.encoder = AutoModel.from_pretrained(model_name)
        for param in self.encoder.parameters():
            param.requires_grad = False
        
        hidden_size = self.encoder.config.hidden_size
        
        # Adapter module
        self.adapter = AdapterLayer(hidden_size, adapter_size)
        
        # Classification head
        self.dropout = nn.Dropout(dropout)
        self.pos_classifier = nn.Linear(hidden_size, num_pos_tags)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
        
        Returns:
            Logits for POS tags [batch_size, seq_len, num_pos_tags]
        """
        # Get encoder outputs (frozen)
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        sequence_output = outputs.last_hidden_state  # [batch, seq, hidden]
        
        # Apply adapter
        adapted_output = self.adapter(sequence_output)
        
        # Apply dropout and classify
        adapted_output = self.dropout(adapted_output)
        logits = self.pos_classifier(adapted_output)
        
        return logits
    
    def count_parameters(self) -> Tuple[int, int]:
        """Count total and trainable parameters."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


class MorphologicalPOSTagger(nn.Module):
    """
    Full model: Frozen HingRoBERTa + adapters + morphological features.
    
    Integrates explicit morphological information (gender, number, case)
    through learned embeddings.
    
    Args:
        model_name: HuggingFace model name
        num_pos_tags: Number of POS tag classes
        adapter_size: Bottleneck size for adapters
        morph_embed_size: Size of each morphological embedding
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        model_name: str = 'l3cube-pune/hindi-roberta',
        num_pos_tags: int = 14,
        adapter_size: int = 128,
        morph_embed_size: int = 32,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Load and freeze encoder
        self.encoder = AutoModel.from_pretrained(model_name)
        for param in self.encoder.parameters():
            param.requires_grad = False
        
        hidden_size = self.encoder.config.hidden_size
        
        # Morphological feature embeddings
        self.gender_embedding = nn.Embedding(4, morph_embed_size)  # MASC, FEM, NEUT, UNK
        self.number_embedding = nn.Embedding(3, morph_embed_size)  # SG, PLU, UNK
        self.case_embedding = nn.Embedding(12, morph_embed_size)   # 11 cases + UNK
        
        morph_dim = morph_embed_size * 3  # Total morphological dimension
        
        # Adapter module (operates on concatenated features)
        self.adapter = AdapterLayer(hidden_size + morph_dim, adapter_size)
        
        # Classification head
        self.dropout = nn.Dropout(dropout)
        self.pos_classifier = nn.Linear(hidden_size + morph_dim, num_pos_tags)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        gender_ids: torch.Tensor,
        number_ids: torch.Tensor,
        case_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass with morphological features.
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            gender_ids: Gender feature indices [batch_size, seq_len]
            number_ids: Number feature indices [batch_size, seq_len]
            case_ids: Case feature indices [batch_size, seq_len]
        
        Returns:
            Logits for POS tags [batch_size, seq_len, num_pos_tags]
        """
        # Get encoder outputs (frozen)
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        sequence_output = outputs.last_hidden_state  # [batch, seq, hidden]
        
        # Get morphological embeddings
        gender_emb = self.gender_embedding(gender_ids)  # [batch, seq, morph_size]
        number_emb = self.number_embedding(number_ids)
        case_emb = self.case_embedding(case_ids)
        
        # Concatenate morphological features
        morph_features = torch.cat([gender_emb, number_emb, case_emb], dim=-1)
        
        # Combine with encoder output
        combined = torch.cat([sequence_output, morph_features], dim=-1)
        
        # Apply adapter
        adapted = self.adapter(combined)
        
        # Apply dropout and classify
        adapted = self.dropout(adapted)
        logits = self.pos_classifier(adapted)
        
        return logits
    
    def count_parameters(self) -> Tuple[int, int]:
        """Count total and trainable parameters."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


def print_model_summary(model: nn.Module, model_name: str = "Model"):
    """
    Print detailed model summary.
    
    Args:
        model: PyTorch model
        model_name: Name for display
    """
    total_params, trainable_params = model.count_parameters()
    frozen_params = total_params - trainable_params
    trainable_pct = 100 * trainable_params / total_params
    
    print(f"\n{'='*60}")
    print(f"{model_name} Summary")
    print(f"{'='*60}")
    print(f"Total parameters:      {total_params:,}")
    print(f"Trainable parameters:  {trainable_params:,} ({trainable_pct:.2f}%)")
    print(f"Frozen parameters:     {frozen_params:,} ({100-trainable_pct:.2f}%)")
    print(f"{'='*60}\n")


# Example usage
if __name__ == "__main__":
    # Initialize models
    print("Initializing models...")
    
    baseline = BaselineModel(num_pos_tags=14)
    adapter_only = AdapterOnlyModel(num_pos_tags=14)
    full_model = MorphologicalPOSTagger(num_pos_tags=14)
    
    # Print summaries
    print_model_summary(baseline, "Baseline Model")
    print_model_summary(adapter_only, "Adapter-Only Model")
    print_model_summary(full_model, "Full Model (Adapters + Morphology)")
    
    # Test forward pass
    batch_size, seq_len = 4, 128
    
    input_ids = torch.randint(0, 30000, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)
    gender_ids = torch.randint(0, 4, (batch_size, seq_len))
    number_ids = torch.randint(0, 3, (batch_size, seq_len))
    case_ids = torch.randint(0, 12, (batch_size, seq_len))
    
    print("Testing forward passes...")
    
    with torch.no_grad():
        baseline_out = baseline(input_ids, attention_mask)
        print(f"Baseline output shape: {baseline_out.shape}")
        
        adapter_out = adapter_only(input_ids, attention_mask)
        print(f"Adapter-only output shape: {adapter_out.shape}")
        
        full_out = full_model(input_ids, attention_mask, gender_ids, number_ids, case_ids)
        print(f"Full model output shape: {full_out.shape}")
    
    print("\n✓ All models initialized and tested successfully!")
