"""Unit tests for models."""

import pytest
import torch
from src.models.transformer_model import TransformerClassifier


def test_transformer_classifier_initialization():
    """Test model initialization."""
    model = TransformerClassifier(
        model_name="bert-base-uncased",
        num_labels=2,
        dropout=0.1
    )
    assert model is not None
    assert hasattr(model, 'encoder')
    assert hasattr(model, 'classifier')


def test_transformer_classifier_forward():
    """Test forward pass."""
    model = TransformerClassifier(
        model_name="bert-base-uncased",
        num_labels=2
    )
    
    # Create dummy input
    batch_size = 2
    seq_length = 32
    input_ids = torch.randint(0, 1000, (batch_size, seq_length))
    attention_mask = torch.ones((batch_size, seq_length))
    labels = torch.randint(0, 2, (batch_size,))
    
    # Forward pass
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels
    )
    
    assert 'logits' in outputs
    assert 'loss' in outputs
    assert outputs['logits'].shape == (batch_size, 2)
    assert outputs['loss'] is not None


def test_model_freeze_encoder():
    """Test encoder freezing."""
    model = TransformerClassifier(
        model_name="bert-base-uncased",
        freeze_encoder=True
    )
    
    # Check that encoder parameters are frozen
    for param in model.encoder.parameters():
        assert not param.requires_grad


if __name__ == "__main__":
    pytest.main([__file__])
