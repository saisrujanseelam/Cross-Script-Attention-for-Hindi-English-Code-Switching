

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
import time


class EarlyStopping:
    """
    Early stopping to stop training when validation metric stops improving.
    
    Args:
        patience: Number of epochs to wait for improvement
        min_delta: Minimum change to qualify as improvement
        mode: 'min' for loss, 'max' for accuracy
    """
    
    def __init__(
        self,
        patience: int = 3,
        min_delta: float = 0.0,
        mode: str = 'max'
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        if mode == 'max':
            self.is_better = lambda current, best: current > best + min_delta
        else:
            self.is_better = lambda current, best: current < best - min_delta
    
    def __call__(self, score: float) -> bool:
        """
        Check if training should stop.
        
        Args:
            score: Current metric value
        
        Returns:
            True if should stop, False otherwise
        """
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.is_better(score, self.best_score):
            self.best_score = score
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
            return False


def train_epoch_baseline(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: Optional[float] = 1.0
) -> Tuple[float, float]:
    """
    Train one epoch for baseline model (no morphology).
    
    Args:
        model: Model to train
        loader: Training data loader
        optimizer: Optimizer
        criterion: Loss function
        device: Device to use
        grad_clip: Gradient clipping value
    
    Returns:
        (average_loss, accuracy)
    """
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    progress_bar = tqdm(loader, desc="Training")
    
    for batch in progress_bar:
        # Move to device
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        
        # Calculate loss
        loss = criterion(
            logits.view(-1, logits.shape[-1]),
            labels.view(-1)
        )
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        
        optimizer.step()
        
        # Statistics
        total_loss += loss.item()
        predictions = torch.argmax(logits, dim=-1)
        mask = labels != -100
        correct += ((predictions == labels) & mask).sum().item()
        total += mask.sum().item()
        
        # Update progress bar
        current_acc = correct / max(total, 1)
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{current_acc:.4f}'
        })
    
    avg_loss = total_loss / len(loader)
    accuracy = correct / max(total, 1)
    
    return avg_loss, accuracy


def train_epoch_morphological(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: Optional[float] = 1.0
) -> Tuple[float, float]:
    """
    Train one epoch for morphological model.
    
    Args:
        model: Model to train
        loader: Training data loader
        optimizer: Optimizer
        criterion: Loss function
        device: Device to use
        grad_clip: Gradient clipping value
    
    Returns:
        (average_loss, accuracy)
    """
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    progress_bar = tqdm(loader, desc="Training")
    
    for batch in progress_bar:
        # Move to device
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        gender_ids = batch['gender_ids'].to(device)
        number_ids = batch['number_ids'].to(device)
        case_ids = batch['case_ids'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits = model(input_ids, attention_mask, gender_ids, number_ids, case_ids)
        
        # Calculate loss
        loss = criterion(
            logits.view(-1, logits.shape[-1]),
            labels.view(-1)
        )
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        
        optimizer.step()
        
        # Statistics
        total_loss += loss.item()
        predictions = torch.argmax(logits, dim=-1)
        mask = labels != -100
        correct += ((predictions == labels) & mask).sum().item()
        total += mask.sum().item()
        
        # Update progress bar
        current_acc = correct / max(total, 1)
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{current_acc:.4f}'
        })
    
    avg_loss = total_loss / len(loader)
    accuracy = correct / max(total, 1)
    
    return avg_loss, accuracy


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_morphology: bool = False
) -> Dict[str, float]:
    """
    Evaluate model on test set.
    
    Args:
        model: Model to evaluate
        loader: Test data loader
        criterion: Loss function
        device: Device to use
        use_morphology: Whether model uses morphological features
    
    Returns:
        Dictionary with loss and accuracy
    """
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            # Move to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Forward pass
            if use_morphology:
                gender_ids = batch['gender_ids'].to(device)
                number_ids = batch['number_ids'].to(device)
                case_ids = batch['case_ids'].to(device)
                logits = model(input_ids, attention_mask, gender_ids, number_ids, case_ids)
            else:
                logits = model(input_ids, attention_mask)
            
            # Calculate loss
            loss = criterion(
                logits.view(-1, logits.shape[-1]),
                labels.view(-1)
            )
            
            # Statistics
            total_loss += loss.item()
            predictions = torch.argmax(logits, dim=-1)
            mask = labels != -100
            correct += ((predictions == labels) & mask).sum().item()
            total += mask.sum().item()
    
    avg_loss = total_loss / len(loader)
    accuracy = correct / max(total, 1)
    
    return {
        'loss': avg_loss,
        'accuracy': accuracy
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int = 10,
    learning_rate: float = 2e-4,
    use_morphology: bool = False,
    early_stopping_patience: int = 3,
    save_path: Optional[str] = None
) -> Dict[str, List[float]]:
    """
    Complete training loop with early stopping.
    
    Args:
        model: Model to train
        train_loader: Training data loader
        test_loader: Test data loader
        device: Device to use
        epochs: Maximum number of epochs
        learning_rate: Learning rate
        use_morphology: Whether model uses morphological features
        early_stopping_patience: Patience for early stopping
        save_path: Path to save best model
    
    Returns:
        Dictionary with training history
    """
    print(f"\n{'='*60}")
    print(f"Training Configuration")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Epochs: {epochs}")
    print(f"Learning rate: {learning_rate}")
    print(f"Use morphology: {use_morphology}")
    print(f"Early stopping patience: {early_stopping_patience}")
    print(f"{'='*60}\n")
    
    # Setup
    model = model.to(device)
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    early_stopping = EarlyStopping(patience=early_stopping_patience, mode='max')
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'test_loss': [],
        'test_acc': []
    }
    
    best_acc = 0.0
    
    # Training loop
    for epoch in range(epochs):
        epoch_start = time.time()
        
        print(f"\nEpoch {epoch + 1}/{epochs}")
        print(f"-" * 60)
        
        # Train
        if use_morphology:
            train_loss, train_acc = train_epoch_morphological(
                model, train_loader, optimizer, criterion, device
            )
        else:
            train_loss, train_acc = train_epoch_baseline(
                model, train_loader, optimizer, criterion, device
            )
        
        # Evaluate
        test_metrics = evaluate_model(
            model, test_loader, criterion, device, use_morphology
        )
        
        # Record history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_metrics['loss'])
        history['test_acc'].append(test_metrics['accuracy'])
        
        # Print results
        epoch_time = time.time() - epoch_start
        print(f"\nEpoch {epoch + 1} Results:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Test Loss:  {test_metrics['loss']:.4f} | Test Acc:  {test_metrics['accuracy']:.4f}")
        print(f"  Time: {epoch_time:.1f}s")
        
        # Save best model
        if test_metrics['accuracy'] > best_acc:
            best_acc = test_metrics['accuracy']
            print(f"  ✓ New best accuracy: {best_acc:.4f}")
            
            if save_path:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'accuracy': best_acc,
                }, save_path)
                print(f"  ✓ Model saved to {save_path}")
        
        # Early stopping
        if early_stopping(test_metrics['accuracy']):
            print(f"\nEarly stopping triggered at epoch {epoch + 1}")
            break
    
    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"Best Test Accuracy: {best_acc:.4f} ({best_acc*100:.2f}%)")
    print(f"{'='*60}\n")
    
    return history


# Example usage
if __name__ == "__main__":
    from model_architecture import BaselineModel, MorphologicalPOSTagger
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create dummy data loaders for testing
    # In practice, use actual data loaders from data_preprocessing.py
    
    print("\nTraining utilities module loaded successfully!")
    print("Use train_model() to train your models.")
