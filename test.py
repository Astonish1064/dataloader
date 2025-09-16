
import torch
import os
from typing import List
from transformers import AutoTokenizer
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple, Union, List
import json
from streaming import StreamingDataset,MDSWriter
from tqdm import tqdm
import shutil
import numpy as np
from datasets import Dataset
import random

def convert_to_mds(input_path, output_path,tokenizer=None):
    columns={
        "prompt":"json",
        "label":"str",
    }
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
    with MDSWriter(
        out=output_path,
        columns=columns,
        compression="zstd",
        size_limit="1MB",
    ) as w:
        for doc in tqdm(iter_docs(input_path), desc="Converting to MDS"):
            prompt=doc['prompt'][0]
            content=prompt['content']
            role=prompt['role']
            label=doc['label']
            sample={
                "prompt":prompt,
                "label":label,
            }
            w.write(sample)
    return output_path

def pack_chunk_core(i_chunk,max_pack_len,cu,inds_arr)->list[dict]:
    length=cu[1:]-cu[:-1]#每个样本的长度
    out:list[dict]=[]
    for i in i_chunk:
        begin=i*max_pack_len
        end=(i+1)*max_pack_len

        s_idx=int(np.searchsorted(cu,begin,side='right')-1)
        e_idx=int(np.searchsorted(cu,end,side='right')-1)
        
        s_off=int(begin-cu[s_idx])
        e_off=int(end-cu[e_idx])

        if s_idx==e_idx:
            longest=int(e_off-s_off)
        else:
            len_first=int(length[s_idx]-s_off)
            len_last=int(e_off)
            mid_max=int(length[s_idx+1:e_idx].max()) if e_idx-s_idx>1 else 0
            longest=max(len_first,len_last,mid_max)
        out.append(
            {
                "indices":inds_arr[s_idx:e_idx+1].tolist(),
                "start_offset":s_off,
                "end_offset":e_off,
                "longest":longest,
            }
        )
    return out

class stream_dataset():
    def __init__(self,input_path,output_path,batch_size=1,shuffle=True,max_pack_len=512,tokenizer=None,seed:int=None):
        self.max_pack_len=max_pack_len
        self.random=random.Random()
        self.tokenizer=tokenizer
        self.buffer=np.array([],dtype=np.int64)
        if seed is not None:
            self.random=random.Random(seed)
        self.output_path=convert_to_mds(
            input_path=input_path,
            output_path=output_path,
        )
        self.dataset=StreamingDataset(
            local=self.output_path,
            shuffle=shuffle,
            batch_size=batch_size,
        )
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        # 支持切片操作
        if isinstance(idx, slice):
            start, stop, step = idx.indices(len(self))
            return [self.dataset[i]["prompt"]["content"] for i in range(start, stop, step)]
        
        # 单个索引操作
        elif isinstance(idx, int):
            return self.dataset[idx]['prompt']['content']
        else:
            raise TypeError(f"Unsupported index type: {type(idx)}")
        
    def _get_batch_data(self,batch_size):
        batch_data=[]
        for i in range(batch_size):
            sample=self.dataset[i]["prompt"]["content"]
            batch_data.append(sample)
        return batch_data
    
    def get_pack_info(self,token_nums:np.array):
        total_tokens = token_nums.sum() + len(self.buffer)
        pack_num, buffer_size = divmod(total_tokens, self.max_pack_len)
        if buffer_size > 0:
            pack_num+=1
        inds = list(range(len(token_nums)))
        self.random.shuffle(inds)
        shfl_inds = inds

        shlf_lens: np.ndarray = np.take(token_nums, shfl_inds)
        cu_lens = np.cumsum(shlf_lens, dtype=np.int64)
        cu_lens = np.insert(cu_lens, 0, 0).astype(np.int64, copy=False)

        cu_arr = np.asarray(cu_lens, dtype=np.int64).reshape(-1)
        inds_arr = np.asarray(shfl_inds, dtype=np.int64).reshape(-1)
        chunk_size = 3
        i_all = list(range(pack_num))
        chunks = [i_all[i:i+chunk_size] for i in range(0, len(i_all), chunk_size)]
        pack_list = []
        for i_chunk in tqdm(chunks, total=len(chunks)):
            pack_list.extend(
                pack_chunk_core(
                    i_chunk,
                    max_pack_len=self.max_pack_len,
                    cu=cu_arr,
                    inds_arr=inds_arr,
                )
            )
        pack_infos = Dataset.from_list(pack_list)
        return pack_infos

    def clear_buffer(self):
        # 重置缓冲区为一维空数组，避免 len() 报 unsized 错误
        self.buffer = np.array([], dtype=np.int64)
    def get_samples(self,pack_info,ds):
        pack:List[dict]=[]
        for item in range(len(pack_info)):
            packed_list=self.get_sample(pack_info,ds,item)
            pack.append(packed_list)
        return pack
        
    def get_sample(self,pack_infos,ds,item):
        info=pack_infos[item]
        indices = info["indices"]
        s_off = info["start_offset"]
        e_off = info["end_offset"]

        packed_list: list[dict] = []

        for i in range(len(indices)):
            idx = indices[i]
            sample = ds[idx]
            ids = sample["input_ids"]

            st = 0 if i != 0 else s_off
            ed = len(ids) if i != len(indices) - 1 else e_off

            packed_list.append(
                {
                    "input_ids": ids[st:ed],
                    "num_tokens": ed - st,
                }
            )
        assert (total_num_tokens := sum(i["num_tokens"] for i in packed_list)) == self.pack_max_length, (
            f"Internal Error! Found size: {total_num_tokens} mismatch after hard packing."
        )
        return packed_list
        
        

    def tokenize(self,texts:Dataset)->List[int]:
        if self.tokenizer is None:
            raise ValueError("Tokenizer is not provided.")
        tokens=self.tokenizer(texts)
        input_ids = tokens['input_ids']
        token_nums=np.array([len(ids) for ids in input_ids])
        pack_infos=self.get_pack_info(token_nums)
        self.get_samples(pack_infos,tokens)
        return 

class StreamingDataLoader:
    """A very simple DataLoader for stream_dataset.

    - Batches by indices from the provided dataset
    - Supports shuffle and drop_last
    - num_workers is accepted but unused (placeholder for API compatibility)
    """

    def __init__(self,
                 dataset: stream_dataset,
                 batch_size: int = 1,
                 shuffle: bool = False,
                 num_workers: int = 0,  # unused placeholder
                 drop_last: bool = False,
                 seed: Optional[int] = None,
                 collate_fn = None) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.num_workers = int(num_workers)
        self.drop_last = bool(drop_last)
        self.seed = seed
        self._rng = random.Random(seed) if seed is not None else random
        self.collate_fn = collate_fn or self.default_collate_fn

    def __len__(self) -> int:
        n = len(self.dataset)
        b = max(1, self.batch_size)
        return (n // b) if self.drop_last else (n + b - 1) // b

    def __iter__(self) -> Iterator:
        # 生成索引并按需洗牌
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            self._rng.shuffle(indices)

        bsz = self.batch_size
        for start in range(0, len(indices), bsz):
            batch_inds = indices[start:start + bsz]
            if self.drop_last and len(batch_inds) < bsz:
                break
            yield self.collate_fn(batch_inds)

    def default_collate_fn(self, batch_indices: List[int]):
        # 简单地返回样本列表；需要张量化/对齐可在此扩展
        return [self.dataset[i] for i in batch_indices]

      
if __name__ == "__main__":
    tok=AutoTokenizer.from_pretrained("/root/workspace/models/HF/Qwen3-0.6B")
    input_path="/root/workspace/slime_latest/stream/data/origin/data.jsonl"
    output_path="/root/workspace/slime_latest/stream/data/train"
    dataset=stream_dataset(
        input_path=input_path,
        output_path=output_path,
        batch_size=1,
        tokenizer=tok,
        max_pack_len=512,
        seed=42
    )
    dataloader = StreamingDataLoader(
        dataset=dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0,
        drop_last=False,
        seed=1234,
    )
    for batch in dataloader:
        print(batch)
    # print(f"pack num: {dataset.pack_num}")
    # with open("/root/workspace/slime_latest/stream/output.log", "a", encoding="utf-8") as f:
    #     for i in range(4):
    #         prompt=dataset[i]
    #         print(prompt,file=f)
        

                