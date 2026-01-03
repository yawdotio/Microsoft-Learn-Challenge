"""Training script."""

import argparse
import yaml
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from transformers import AdamW, get_linear_schedule_with_warmup
from tqdm import tqdm


class Trainer:
    """Model trainer."""
    
    def __init__(self, config: dict):
        """Initialize trainer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
    
    def train_epoch(self, model, dataloader, optimizer, scheduler):
        """Train for one epoch.
        
        Args:
            model: Model to train
            dataloader: Training dataloader
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            
        Returns:
            Average loss for the epoch
        """
        model.train()
        total_loss = 0
        
        progress_bar = tqdm(dataloader, desc="Training")
        for batch in progress_bar:
            # Move batch to device
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            # Forward pass
            outputs = model(**batch)
            loss = outputs['loss']
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})
        
        return total_loss / len(dataloader)
    
    def evaluate(self, model, dataloader):
        """Evaluate model.
        
        Args:
            model: Model to evaluate
            dataloader: Validation dataloader
            
        Returns:
            Average loss and accuracy
        """
        model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = model(**batch)
                
                total_loss += outputs['loss'].item()
                predictions = torch.argmax(outputs['logits'], dim=-1)
                correct += (predictions == batch['labels']).sum().item()
                total += batch['labels'].size(0)
        
        avg_loss = total_loss / len(dataloader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def train(self, model, train_dataloader, val_dataloader):
        """Full training loop.
        
        Args:
            model: Model to train
            train_dataloader: Training dataloader
            val_dataloader: Validation dataloader
        """
        model.to(self.device)
        
        # Setup optimizer and scheduler
        optimizer = AdamW(model.parameters(), lr=self.config['learning_rate'])
        num_training_steps = len(train_dataloader) * self.config['num_epochs']
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.config['warmup_steps'],
            num_training_steps=num_training_steps
        )
        
        best_val_loss = float('inf')
        
        for epoch in range(self.config['num_epochs']):
            print(f"\nEpoch {epoch + 1}/{self.config['num_epochs']}")
            
            # Train
            train_loss = self.train_epoch(model, train_dataloader, optimizer, scheduler)
            print(f"Training loss: {train_loss:.4f}")
            
            # Evaluate
            val_loss, val_accuracy = self.evaluate(model, val_dataloader)
            print(f"Validation loss: {val_loss:.4f}, Accuracy: {val_accuracy:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                output_dir = Path(self.config['output_dir'])
                output_dir.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), output_dir / "best_model.pt")
                print(f"Saved best model with validation loss: {val_loss:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Train model")
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize trainer
    trainer = Trainer(config)
    
    # TODO: Load your data and create dataloaders
    # train_dataloader = ...
    # val_dataloader = ...
    # model = ...
    
    # Train model
    # trainer.train(model, train_dataloader, val_dataloader)
    
    print("Training script template ready. Implement data loading and model initialization.")


if __name__ == "__main__":
    main()
