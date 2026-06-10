

import json
import pickle
from typing import List, Dict, Tuple, Optional
from datasets import load_dataset
from transformers import AutoTokenizer
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


class POSDataset(Dataset):
    """
    Custom PyTorch Dataset for POS tagging with morphological features.
    
    Args:
        data: List of dictionaries containing sentences and annotations
        tokenizer: HuggingFace tokenizer
        max_length: Maximum sequence length
        pos_to_id: Mapping from POS tags to indices
        morph_to_id: Mappings for morphological features
    """
    
    def __init__(
        self,
        data: List[Dict],
        tokenizer: AutoTokenizer,
        max_length: int = 256,
        pos_to_id: Optional[Dict] = None,
        morph_to_id: Optional[Dict] = None
    ):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pos_to_id = pos_to_id
        self.morph_to_id = morph_to_id or {
            'gender': {'MASC': 0, 'FEM': 1, 'NEUT': 2, 'UNK': 3},
            'number': {'SG': 0, 'PLU': 1, 'UNK': 2},
            'case': {
                'NOM': 0, 'ACC': 1, 'ERG': 2, 'GEN': 3, 
                'DAT': 4, 'INS': 5, 'LOC': 6, 'ABL': 7,
                'VOC': 8, 'OBL': 9, 'DIR': 10, 'UNK': 11
            }
        }
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single training example.
        
        Returns:
            Dictionary containing:
                - input_ids: Tokenized input
                - attention_mask: Attention mask
                - labels: POS tag labels
                - gender_ids: Gender feature indices
                - number_ids: Number feature indices
                - case_ids: Case feature indices
        """
        sample = self.data[idx]
        
        # Tokenize
        encoding = self.tokenizer(
            sample['tokens'],
            is_split_into_words=True,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Get word IDs to align labels with subword tokens
        word_ids = encoding.word_ids()
        
        # Initialize labels with -100 (ignored in loss)
        labels = torch.full((self.max_length,), -100, dtype=torch.long)
        gender_ids = torch.full((self.max_length,), self.morph_to_id['gender']['UNK'], dtype=torch.long)
        number_ids = torch.full((self.max_length,), self.morph_to_id['number']['UNK'], dtype=torch.long)
        case_ids = torch.full((self.max_length,), self.morph_to_id['case']['UNK'], dtype=torch.long)
        
        # Align labels with tokens
        previous_word_idx = None
        for idx, word_idx in enumerate(word_ids):
            if word_idx is None:
                continue
            
            # Only label the first token of each word
            if word_idx != previous_word_idx and word_idx < len(sample['pos_tags']):
                labels[idx] = self.pos_to_id.get(sample['pos_tags'][word_idx], 0)
                
                # Add morphological features if available
                if 'morph_features' in sample and word_idx < len(sample['morph_features']):
                    morph = sample['morph_features'][word_idx]
                    gender_ids[idx] = self.morph_to_id['gender'].get(morph.get('gender', 'UNK'), 3)
                    number_ids[idx] = self.morph_to_id['number'].get(morph.get('number', 'UNK'), 2)
                    case_ids[idx] = self.morph_to_id['case'].get(morph.get('case', 'UNK'), 11)
            
            previous_word_idx = word_idx
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': labels,
            'gender_ids': gender_ids,
            'number_ids': number_ids,
            'case_ids': case_ids
        }


def load_comi_lingua_dataset(
    split: str = 'train',
    sample_size: Optional[int] = None,
    cache_dir: Optional[str] = None
) -> List[Dict]:
    """
    Load COMI-LINGUA POS tagging dataset from HuggingFace.
    
    Args:
        split: Dataset split ('train', 'test', 'validation')
        sample_size: Optional number of samples to load (for quick testing)
        cache_dir: Optional cache directory
    
    Returns:
        List of dictionaries with keys: 'sentence', 'tokens', 'pos_tags'
    """
    print(f"Loading COMI-LINGUA {split} split...")
    
    try:
        dataset = load_dataset(
            "l3cube-pune/COMI-LINGUA",
            "POS",
            split=split,
            trust_remote_code=True,
            cache_dir=cache_dir
        )
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Attempting to load from local cache...")
        dataset = load_dataset(
            "l3cube-pune/COMI-LINGUA",
            "POS",
            split=split,
            trust_remote_code=True
        )
    
    # Convert to list of dictionaries
    data = []
    for item in tqdm(dataset, desc=f"Processing {split} data"):
        data.append({
            'sentence': item.get('sentence', ''),
            'tokens': item['tokens'],
            'pos_tags': item['pos_tags']
        })
    
    # Sample if requested
    if sample_size and sample_size < len(data):
        print(f"Sampling {sample_size} examples from {len(data)} total")
        data = data[:sample_size]
    
    print(f"Loaded {len(data)} {split} samples")
    return data


def create_pos_vocabulary(data: List[Dict]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """
    Create POS tag vocabulary from dataset.
    
    Args:
        data: List of data dictionaries
    
    Returns:
        Tuple of (pos_to_id, id_to_pos) mappings
    """
    pos_tags = set()
    for sample in data:
        pos_tags.update(sample['pos_tags'])
    
    pos_tags = sorted(list(pos_tags))
    pos_to_id = {tag: idx for idx, tag in enumerate(pos_tags)}
    id_to_pos = {idx: tag for tag, idx in pos_to_id.items()}
    
    print(f"Created vocabulary with {len(pos_tags)} POS tags:")
    print(f"  {', '.join(pos_tags)}")
    
    return pos_to_id, id_to_pos


def create_dataloaders(
    train_data: List[Dict],
    test_data: List[Dict],
    tokenizer: AutoTokenizer,
    pos_to_id: Dict[str, int],
    batch_size: int = 32,
    max_length: int = 256,
    morph_to_id: Optional[Dict] = None,
    num_workers: int = 2
) -> Tuple[DataLoader, DataLoader]:
    """
    Create PyTorch DataLoaders for training and testing.
    
    Args:
        train_data: Training data
        test_data: Test data
        tokenizer: HuggingFace tokenizer
        pos_to_id: POS tag to ID mapping
        batch_size: Batch size
        max_length: Maximum sequence length
        morph_to_id: Morphological feature mappings
        num_workers: Number of data loading workers
    
    Returns:
        Tuple of (train_loader, test_loader)
    """
    train_dataset = POSDataset(
        train_data,
        tokenizer,
        max_length=max_length,
        pos_to_id=pos_to_id,
        morph_to_id=morph_to_id
    )
    
    test_dataset = POSDataset(
        test_data,
        tokenizer,
        max_length=max_length,
        pos_to_id=pos_to_id,
        morph_to_id=morph_to_id
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    
    print(f"Created dataloaders:")
    print(f"  Train: {len(train_loader)} batches ({len(train_dataset)} samples)")
    print(f"  Test: {len(test_loader)} batches ({len(test_dataset)} samples)")
    
    return train_loader, test_loader


def save_processed_data(
    data: List[Dict],
    filepath: str
) -> None:
    """Save processed data to pickle file."""
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)
    print(f"Saved data to {filepath}")


def load_processed_data(filepath: str) -> List[Dict]:
    """Load processed data from pickle file."""
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    print(f"Loaded {len(data)} samples from {filepath}")
    return data


# Example usage
if __name__ == "__main__":
    # Load dataset
    train_data = load_comi_lingua_dataset('train', sample_size=1000)
    test_data = load_comi_lingua_dataset('test', sample_size=200)
    
    # Create vocabulary
    pos_to_id, id_to_pos = create_pos_vocabulary(train_data + test_data)
    
    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained('l3cube-pune/hindi-roberta')
    
    # Create dataloaders
    train_loader, test_loader = create_dataloaders(
        train_data,
        test_data,
        tokenizer,
        pos_to_id,
        batch_size=32
    )
    
    # Test batch
    batch = next(iter(train_loader))
    print(f"\nBatch shapes:")
    for key, value in batch.items():
        print(f"  {key}: {value.shape}")
