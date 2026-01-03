"""Unit tests for data processing."""

import pytest
from src.data.dataset import TextDataset
from transformers import AutoTokenizer


def test_text_dataset():
    """Test TextDataset class."""
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    
    texts = ["This is test 1", "This is test 2", "This is test 3"]
    labels = [0, 1, 0]
    
    dataset = TextDataset(
        texts=texts,
        labels=labels,
        tokenizer=tokenizer,
        max_length=32
    )
    
    assert len(dataset) == 3
    
    # Test single item
    item = dataset[0]
    assert 'input_ids' in item
    assert 'attention_mask' in item
    assert 'labels' in item
    assert item['input_ids'].shape[0] == 32
    assert item['labels'].item() == 0


def test_dataset_length():
    """Test dataset length."""
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    
    texts = ["Test"] * 10
    labels = [0] * 10
    
    dataset = TextDataset(texts, labels, tokenizer)
    assert len(dataset) == 10


if __name__ == "__main__":
    pytest.main([__file__])
