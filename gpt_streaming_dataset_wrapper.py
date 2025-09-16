"""
GPT Streaming Dataset Wrapper

This module provides a wrapper around StreamingDataset that adds GPT-specific
tokenization and processing capabilities using composition pattern.
It also includes data conversion functionality to create MDS format datasets.
"""

import os
import json
import math
import shutil
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple, Union, List
import torch
import numpy as np
from dataclasses import dataclass
from tqdm import tqdm
from streaming import StreamingDataset, Stream, MDSWriter

# Default pad token if tokenizer doesn't have one
_PAD_TOKEN_ID = 0


@dataclass
class GPTStreamingDatasetConfig:
    """Configuration for GPT Streaming Dataset"""
    
    # Tokenizer
    tokenizer: Any
    
    # Sequence settings
    sequence_length: int = 1024
    add_extra_token_to_sequence: bool = True
    
    # Mask and position settings
    reset_position_ids: bool = False
    reset_attention_mask: bool = False
    eod_mask_loss: bool = True
    create_attention_mask: bool = True
    
    # Streaming settings
    predownload: Optional[int] = None
    cache_limit: Optional[str] = None
    download_retry: int = 2
    download_timeout: float = 60
    
    # Training settings
    micro_batch_size: Optional[int] = 1
    shuffle: bool = False
    random_seed: int = 9176
    
    # Data conversion settings
    eod_token_id: int = 2
    shard_size: str = "1GB"
    compression: str = "zstd"
    drop_last: bool = True


def convert_raw_data_to_mds(
    input_path: str,
    output_path: str,
    config: GPTStreamingDatasetConfig,
    columns: Optional[Dict[str, str]] = None
) -> str:
    """Convert raw data to MDS format for streaming
    
    Args:
        input_path (str): Path to input data (.jsonl or .txt)
        output_path (str): Path where MDS dataset will be created
        config (GPTStreamingDatasetConfig): Configuration object
        columns (Dict[str, str], optional): Column specifications for MDS
        
    Returns:
        str: Path to created MDS dataset
    """
    # Default columns for GPT training
    if columns is None:
        columns = {
            "tokens": "json",  # Tokenized text
            "text": "str",     # Original text (optional)
        }
    
    # Remove existing output directory
    if os.path.exists(output_path):
        shutil.rmtree(output_path)
    
    os.makedirs(output_path, exist_ok=True)
    
    def iter_docs(file_path: str):
        """Iterator over documents in the input file"""
        if file_path.endswith(".jsonl"):
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line.strip())
                    yield obj
        elif file_path.endswith(".txt"):
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    yield {"text": line.strip()}
        else:
            raise ValueError("Unsupported input format. Use .jsonl or .txt")
    
    def chunk_iter(ids: List[int], seq_len: int, drop_last: bool = True):
        """Split token sequence into chunks of specified length"""
        n = len(ids)
        steps = n // seq_len if drop_last else math.ceil(n / seq_len)
        for i in range(steps):
            start = i * seq_len
            end = start + seq_len
            if end > n and drop_last:
                break
            chunk = ids[start:end]
            if len(chunk) < seq_len:
                # Pad with zeros if needed
                pad = [0] * (seq_len - len(chunk))
                chunk = chunk + pad
            yield chunk
    
    print(f"Converting {input_path} to MDS format at {output_path}")
    
    with MDSWriter(
        out=output_path,
        columns=columns,
        compression=config.compression,
        size_limit=config.shard_size
    ) as writer:
        
        total_samples = 0
        
        for doc in tqdm(iter_docs(input_path), desc="Converting to MDS"):
            # Handle different input formats
            if 'text' in doc:
                text = doc['text']
                # Tokenize the text
                if hasattr(config.tokenizer, 'encode'):
                    tokens = config.tokenizer.encode(text)
                elif hasattr(config.tokenizer, 'tokenize'):
                    tokens = config.tokenizer.tokenize(text)
                else:
                    raise ValueError("Tokenizer must have 'encode' or 'tokenize' method")
                
                # Add EOD token
                if isinstance(tokens, list):
                    tokens.append(config.eod_token_id)
                    
            elif 'tokens' in doc:
                tokens = doc['tokens']
                text = doc.get('text', '')
                # Add EOD token if not present
                if isinstance(tokens, list) and (not tokens or tokens[-1] != config.eod_token_id):
                    tokens.append(config.eod_token_id)
                    
            elif 'prompt' in doc:  # Support for the math problem format: {"prompt": [{"content": "..."}], "label": "..."}
                try:
                    # Extract text from prompt structure
                    if isinstance(doc['prompt'], list) and len(doc['prompt']) > 0:
                        if 'content' in doc['prompt'][0]:
                            text = doc['prompt'][0]['content']
                        else:
                            text = str(doc['prompt'])
                    else:
                        text = str(doc['prompt'])
                    
                    # Tokenize the text
                    if hasattr(config.tokenizer, 'encode'):
                        tokens = config.tokenizer.encode(text)
                    elif hasattr(config.tokenizer, 'tokenize'):
                        tokens = config.tokenizer.tokenize(text)
                    else:
                        raise ValueError("Tokenizer must have 'encode' or 'tokenize' method")
                    
                    # Ensure tokens is a list and add EOD token
                    if isinstance(tokens, (torch.Tensor, np.ndarray)):
                        tokens = tokens.tolist()
                    if isinstance(tokens, list):
                        tokens.append(config.eod_token_id)
                        
                except (KeyError, IndexError, TypeError) as e:
                    print(f"Warning: Failed to extract text from prompt: {e}")
                    print(f"Document: {doc}")
                    continue
            else:
                print(f"Warning: Document keys: {doc.keys()}")
                raise ValueError("Document must contain 'text', 'tokens', or 'prompt' field")
            
            # Ensure tokens is a list
            if isinstance(tokens, torch.Tensor):
                tokens = tokens.tolist()
            elif isinstance(tokens, np.ndarray):
                tokens = tokens.tolist()
            
            # Debug: print tokens length
            if len(tokens) == 0:
                print(f"Warning: Empty tokens for document: {doc}")
                continue
            
            # Split into chunks if the sequence is longer than desired length
            target_length = config.sequence_length
            if config.add_extra_token_to_sequence:
                target_length += 1
            
            chunk_count = 0
            for chunk in chunk_iter(tokens, target_length, config.drop_last):
                sample = {"tokens": chunk}
                if text:
                    sample["text"] = text
                
                writer.write(sample)
                total_samples += 1
                chunk_count += 1
            
            # Debug: print chunk count
            if chunk_count == 0:
                print(f"Warning: No chunks created for tokens of length {len(tokens)} with target_length {target_length}, drop_last={config.drop_last}")
    
    print(f"Conversion complete! Created {total_samples} samples in {output_path}")
    return output_path


class GPTStreamingDatasetWrapper:
    """A GPT dataset wrapper that uses StreamingDataset for efficient data loading
    
    This class combines the tokenization and processing logic from GPTDataset
    with the streaming capabilities of StreamingDataset using composition pattern.
    It also includes automatic data conversion to MDS format when needed.
    
    Args:
        remote (str, optional): Remote path to download the dataset from
        local (str, optional): Local working directory to cache shards
        split (str, optional): Which dataset split to use
        config (GPTStreamingDatasetConfig): The configuration object
        streams (Sequence[Stream], optional): One or more streams to use
        raw_data_path (str, optional): Path to raw data file to convert to MDS first
        mds_output_path (str, optional): Where to save converted MDS data
        **kwargs: Additional arguments passed to StreamingDataset
    """

    def __init__(
        self,
        *,
        remote: Optional[str] = None,
        local: Optional[str] = None,
        split: Optional[str] = None,
        config: GPTStreamingDatasetConfig,
        streams: Optional[Sequence[Stream]] = None,
        raw_data_path: Optional[str] = None,
        mds_output_path: Optional[str] = None,
        **kwargs
    ) -> None:
        
        # Store config for later use
        self.config = config
        
        # Initialize mask caching variables
        self.masks_and_position_ids_are_cacheable = not any([
            self.config.reset_position_ids,
            self.config.reset_attention_mask,
            self.config.eod_mask_loss,
        ])
        self.masks_and_position_ids_are_cached = False
        self.cached_attention_mask = None
        self.cached_loss_mask = None
        self.cached_position_ids = None

        # Set pad token id
        try:
            self._pad_token_id = self.config.tokenizer.pad
        except Exception:
            self._pad_token_id = _PAD_TOKEN_ID

        # Handle data conversion if raw data path is provided
        if raw_data_path is not None:
            if mds_output_path is None:
                # Create default output path
                base_name = os.path.splitext(os.path.basename(raw_data_path))[0]
                mds_output_path = f"{base_name}_mds"
            
            print(f"Converting raw data to MDS format...")
            mds_path = convert_raw_data_to_mds(
                input_path=raw_data_path,
                output_path=mds_output_path,
                config=config
            )
            
            # Use the converted MDS data as local path
            if local is None:
                local = mds_path
            print(f"Using converted MDS data at: {local}")

        # Prepare StreamingDataset arguments
        streaming_kwargs = {
            'remote': remote,
            'local': local,
            'split': split,
            'batch_size': getattr(config, 'micro_batch_size', None),
            'shuffle': getattr(config, 'shuffle', False),
            'shuffle_seed': getattr(config, 'random_seed', 9176),
            'predownload': config.predownload,
            'cache_limit': config.cache_limit,
            'download_retry': config.download_retry,
            'download_timeout': config.download_timeout,
        }
        
        # Add any additional kwargs
        streaming_kwargs.update(kwargs)
        
        # Remove None values
        streaming_kwargs = {k: v for k, v in streaming_kwargs.items() if v is not None}
        
        # Initialize StreamingDataset as a member
        if streams is not None:
            streaming_kwargs['streams'] = streams
            
        self.streaming_dataset = StreamingDataset(**streaming_kwargs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a processed sample by index
        
        Args:
            idx (int): The index into the dataset
            
        Returns:
            Dict[str, torch.Tensor]: The sample information wrapped in a dictionary
        """
        # Get raw sample from StreamingDataset
        raw_sample = self.streaming_dataset[idx]
        
        return self._process_sample(raw_sample)

    def _process_sample(self, raw_sample: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Process a raw sample into the format expected by GPT training
        
        Args:
            raw_sample (Dict[str, Any]): Raw sample from StreamingDataset
            
        Returns:
            Dict[str, torch.Tensor]: Processed sample
        """
        # Extract text/tokens from raw sample
        # Assume the raw sample has 'tokens' field with tokenized text
        if 'tokens' in raw_sample:
            text = raw_sample['tokens']
            if isinstance(text, (list, np.ndarray)):
                text = torch.tensor(text, dtype=torch.long)
            elif not isinstance(text, torch.Tensor):
                # If it's a string, tokenize it
                text = self._tokenize_text(text)
        elif 'text' in raw_sample:
            # If raw text is provided, tokenize it
            text = self._tokenize_text(raw_sample['text'])
        else:
            raise ValueError("Sample must contain either 'tokens' or 'text' field")

        # Ensure text is the right length
        text = self._pad_or_truncate_sequence(text)
        
        # Create tokens and labels
        if self.config.add_extra_token_to_sequence:
            tokens = text[:-1].contiguous()
            labels = text[1:].contiguous()
        else:
            tokens = text
            labels = torch.roll(text, shifts=-1, dims=0)
            labels[-1] = self._pad_token_id

        # Generate or use cached masks and position ids
        if (not self.masks_and_position_ids_are_cacheable or 
            not self.masks_and_position_ids_are_cached):
            attention_mask, loss_mask, position_ids = self._get_ltor_masks_and_position_ids(
                tokens,
                self.config.tokenizer.eos_token_id,
                self.config.reset_position_ids,
                self.config.reset_attention_mask,
                self.config.eod_mask_loss,
                self.config.create_attention_mask,
            )
            if self.masks_and_position_ids_are_cacheable:
                self.cached_attention_mask = attention_mask
                self.cached_loss_mask = loss_mask
                self.cached_position_ids = position_ids
                self.masks_and_position_ids_are_cached = True
        else:
            attention_mask = self.cached_attention_mask
            loss_mask = self.cached_loss_mask
            position_ids = self.cached_position_ids

        # Handle padding in loss mask
        loss_mask[labels == self._pad_token_id] = 0.0

        # Ensure padded tokens can be embedded
        tokens[tokens == self._pad_token_id] = 0
        labels[labels == self._pad_token_id] = 0

        # Return the processed sample
        if self.config.create_attention_mask:
            return {
                "tokens": tokens,
                "labels": labels,
                "attention_mask": attention_mask,
                "loss_mask": loss_mask,
                "position_ids": position_ids,
            }
        else:
            return {
                "tokens": tokens,
                "labels": labels,
                "loss_mask": loss_mask,
                "position_ids": position_ids,
            }

    def _tokenize_text(self, text: str) -> torch.Tensor:
        """Tokenize raw text using the configured tokenizer
        
        Args:
            text (str): Raw text to tokenize
            
        Returns:
            torch.Tensor: Tokenized text
        """
        if hasattr(self.config.tokenizer, 'tokenize'):
            tokens = self.config.tokenizer.tokenize(text)
        elif hasattr(self.config.tokenizer, 'encode'):
            tokens = self.config.tokenizer.encode(text)
        else:
            raise ValueError("Tokenizer must have either 'tokenize' or 'encode' method")
            
        return torch.tensor(tokens, dtype=torch.long)

    def _pad_or_truncate_sequence(self, text: torch.Tensor) -> torch.Tensor:
        """Pad or truncate sequence to the configured length
        
        Args:
            text (torch.Tensor): Input sequence
            
        Returns:
            torch.Tensor: Padded/truncated sequence
        """
        target_length = self.config.sequence_length
        if self.config.add_extra_token_to_sequence:
            target_length += 1
            
        current_length = text.size(0)
        
        if current_length < target_length:
            # Pad sequence
            padding_length = target_length - current_length
            padding = torch.full((padding_length,), self._pad_token_id, dtype=text.dtype)
            text = torch.cat([text, padding], dim=0)
        elif current_length > target_length:
            # Truncate sequence
            text = text[:target_length]
            
        return text

    def _get_ltor_masks_and_position_ids(
        self,
        data: torch.Tensor,
        eod_token: int,
        reset_position_ids: bool,
        reset_attention_mask: bool,
        eod_mask_loss: bool,
        create_attention_mask: bool,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Build masks and position id for left to right model.
        
        Args:
            data (torch.Tensor): The data tensor that holds the tokens
            eod_token (int): ID of the token that is considered the EOD
            reset_position_ids (bool): Switch to reset the document position ID's
            reset_attention_mask (bool): Switch to reset the attention mask
            eod_mask_loss (bool): Switch to enable the EOD mask loss
            create_attention_mask (bool): Switch to enable attention masks generation
            
        Returns:
            Tuple containing attention mask, loss mask, and position ids
        """
        seq_length = data.numel()

        if create_attention_mask:
            attention_mask = torch.tril(
                torch.ones((seq_length, seq_length), device=data.device)
            ).unsqueeze(0)
        else:
            attention_mask = None

        # Loss mask
        loss_mask = torch.ones(seq_length, dtype=torch.float, device=data.device)
        if eod_mask_loss:
            loss_mask[data == eod_token] = 0.0

        # Position ids
        position_ids = torch.arange(seq_length, dtype=torch.long, device=data.device)
        if reset_position_ids:
            position_ids = position_ids.clone()

        if reset_position_ids or reset_attention_mask:
            # Find indices where EOD token is
            eod_index = position_ids[data == eod_token]
            if reset_position_ids:
                eod_index = eod_index.clone()

            # Loop through EOD indices
            prev_index = 0
            for j in range(eod_index.numel()):
                i = eod_index[j]
                # Mask attention loss
                if reset_attention_mask and attention_mask is not None:
                    attention_mask[0, (i + 1):, :(i + 1)] = 0
                # Reset positions
                if reset_position_ids:
                    position_ids[(i + 1):] -= i + 1 - prev_index
                    prev_index = i + 1

        if attention_mask is not None:
            # Convert attention mask to binary
            attention_mask = attention_mask < 0.5

        return attention_mask, loss_mask, position_ids

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        """Iterate over the dataset, yielding processed samples
        
        Returns:
            Iterator[Dict[str, torch.Tensor]]: Iterator over processed samples
        """
        for raw_sample in self.streaming_dataset:
            yield self._process_sample(raw_sample)

    def state_dict(self) -> Dict[str, Any]:
        """Get the state dict for checkpointing
        
        Returns:
            Dict[str, Any]: State dictionary
        """
        # Delegate to StreamingDataset's state_dict
        return self.streaming_dataset.state_dict(num_samples=0, from_beginning=True)

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Load state dict for resumption
        
        Args:
            state_dict (Dict[str, Any]): State dictionary to load
        """
        self.streaming_dataset.load_state_dict(state_dict)

    @property
    def num_samples(self) -> int:
        """Get the total number of samples in the dataset
        
        Returns:
            int: Number of samples
        """
        return self.streaming_dataset.size

    def __len__(self) -> int:
        """Get the length of the dataset
        
        Returns:
            int: Number of samples
        """
        return self.num_samples

    # Delegate other useful StreamingDataset properties and methods
    @property
    def size(self) -> int:
        """Get the total number of samples in the dataset"""
        return self.streaming_dataset.size

    @property
    def epoch(self) -> int:
        """Get the current epoch"""
        return getattr(self.streaming_dataset, 'epoch', 0)
    
    @property
    def sample_in_epoch(self) -> int:
        """Get the current sample in epoch"""
        return getattr(self.streaming_dataset, 'sample_in_epoch', 0)
        
    def get_item(self, idx: int) -> Dict[str, torch.Tensor]:
        """Alternative method to get an item (same as __getitem__)"""
        return self[idx]


# For backward compatibility, create an alias
GPTStreamingDataset = GPTStreamingDatasetWrapper
