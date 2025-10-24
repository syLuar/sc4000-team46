"""
Model definitions and training utilities
"""
import torch
import torch.nn as nn
import torch.nn.utils.rnn as rnn_utils
from torch.utils.data import Dataset, DataLoader
import lightgbm as lgb
import numpy as np

SEED = 42

# Dataset classes
class SequenceDataset(Dataset):
    """Dataset for GRU sequences"""
    def __init__(self, sequences, labels=None):
        self.sequences = sequences
        self.labels = labels
        self.lengths = [len(seq) for seq in sequences]
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = torch.FloatTensor(self.sequences[idx])
        length = self.lengths[idx]
        if self.labels is not None:
            label = torch.FloatTensor([self.labels[idx]])
            return seq, length, label
        return seq, length

def collate_fn(batch):
    """Collate function for variable length sequences"""
    if len(batch[0]) == 3:
        sequences, lengths, labels = zip(*batch)
        sequences_padded = rnn_utils.pad_sequence(sequences, batch_first=True)
        return sequences_padded, torch.LongTensor(lengths), torch.cat(labels)
    else:
        sequences, lengths = zip(*batch)
        sequences_padded = rnn_utils.pad_sequence(sequences, batch_first=True)
        return sequences_padded, torch.LongTensor(lengths)

# Model architectures
class GRUModel(nn.Module):
    """GRU model for sequence classification"""
    def __init__(self, input_dim, hidden_dim=128, num_layers=2, dropout=0.3):
        super(GRUModel, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, 
                          batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x, lengths):
        packed = rnn_utils.pack_padded_sequence(x, lengths.cpu(), 
                                                batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        out = self.fc(hidden[-1])
        return out.squeeze()

# Training functions
def train_lgb_fold(X_train, y_train, X_val, y_val, params=None, fold_idx=0, model_name='lgb'):
    """Train LightGBM model for one fold with checkpointing"""
    import os
    os.makedirs('models', exist_ok=True)
    
    if params is None:
        params = {}
    
    # Default parameters (can be overridden by params argument)
    default_params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'dart',
        'num_leaves': 64,
        'learning_rate': 0.035,
        'feature_fraction': 0.05,
        'bagging_fraction': 0.75,
        'bagging_freq': 5,
        'max_depth': -1,
        'min_data_in_leaf': 256,
        'max_bin': 63,
        'min_data_in_bin': 256,
        'boost_from_average': False,
        'tree_learner': 'serial',
        'lambda_l1': 0.1,
        'lambda_l2': 30,
        'num_threads': 20,
        'seed': SEED,
        'verbose': -1,
        'drop_rate': 0.15,
        'skip_drop': 0.5,
        'max_drop': 50,
    }
    
    # Merge custom params with defaults
    default_params.update(params)
    params = default_params
    
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=6000,
        valid_sets=[train_data, val_data],
        callbacks=[lgb.early_stopping(150), lgb.log_evaluation(100)]
    )
    
    # Save checkpoint immediately after training
    checkpoint_path = f'models/{model_name}_fold{fold_idx}.txt'
    model.save_model(checkpoint_path)
    print(f"✓ Checkpoint saved: {checkpoint_path}")
    
    return model

def train_gru_fold(train_sequences, y_train, val_sequences, y_val, input_dim, fold_idx=0, epochs=40, checkpoint_dir='models'):
    """Train GRU model for one fold with checkpointing"""
    import os
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_dataset = SequenceDataset(train_sequences, y_train)
    val_dataset = SequenceDataset(val_sequences, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False, collate_fn=collate_fn)
    
    model = GRUModel(input_dim, hidden_dim=256, num_layers=2, dropout=0.3).to(device)  # Larger for better performance
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)  # Lower learning rate
    
    best_val_loss = float('inf')
    patience = 10  # Increased from 5 to 10
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for sequences, lengths, labels in train_loader:
            sequences = sequences.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(sequences, lengths)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for sequences, lengths, labels in val_loader:
                sequences = sequences.to(device)
                lengths = lengths.to(device)
                labels = labels.to(device)
                
                outputs = model(sequences, lengths)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        print(f'Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
        
        # Save checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            checkpoint_path = f'{checkpoint_dir}/gru_fold{fold_idx}_epoch{epoch+1}.pt'
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
            }, checkpoint_path)
            print(f'Checkpoint saved: {checkpoint_path}')
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
            # Save best model
            best_model_path = f'{checkpoint_dir}/gru_fold{fold_idx}_best.pt'
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': best_model_state,
                'val_loss': best_val_loss,
            }, best_model_path)
            print(f'Best model saved: {best_model_path} (val_loss: {best_val_loss:.4f})')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'Early stopping at epoch {epoch+1}')
                break
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    return model

