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
    def __init__(self,
        input_path:str,
        output_path:str,
        batch_size:int=1,
        shuffle:bool=False,
    ):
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

class StreamingDataLoader:
    def __init__(self,
        dataset:stream_dataset,
        prefetch:int=1,
        batch_size:int=1,
        shuffle:bool=False,
        num_workers:int=1,
        drop_last:bool=False,
        seed:int=None,
        tokenizer=None,
        max_pack_len:int=512,
    ):
        self.tokenizer=tokenizer
        self.dataset=dataset.dataset
        self.batch_size=batch_size
        self.prefetch=prefetch
        self.shuffle=shuffle
        self.num_workers=num_workers
        self.drop_last=drop_last
        self.max_pack_len=max_pack_len
        self.buffer=np.array([],dtype=np.int64)
        if seed is not None:
            self.random=random.Random(seed)
        else:
            self.random=random.Random()

    def prefetch_batch(self):
        prefetched_batches = []
        for item in self.dataset:
            prefetched_batches.append(item['prompt']['content'])
            if len(prefetched_batches) >= self.prefetch:
                return prefetched_batches
                prefetched_batches = []
        return prefetched_batches
    
    def get_pack_info(self,token_nums:np.array):
        total_tokens = token_nums.sum() + len(self.buffer)
        pack_num, buffer_size = divmod(total_tokens, self.max_pack_len)
        if buffer_size > 0:
            pack_num+=1
        token_nums=np.insert(token_nums,0,len(self.buffer))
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
    
    def __iter__(self):
        prefetch_batch=self.prefetch_batch()
        tokens,token_nums=self.tokenize(prefetch_batch)
        pack_list=self.get_pack_info(token_nums)
        samples=self.get_samples(pack_list,tokens)
        yield samples

    def get_samples(self,pack_info,ds):
        pack:List[dict]=[]
        for item in range(self.batch_size):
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
            if idx==0:
                ids=self.buffer
            else:
                sample = ds[idx-1]
                ids = sample["input_ids"]

            st = 0 if i != 0 else s_off
            ed = len(ids) if i != len(indices) - 1 else e_off

            packed_list.append(
                {
                    "input_ids": ids[st:ed],
                    "num_tokens": ed - st,
                }
            )
        # assert (total_num_tokens := sum(i["num_tokens"] for i in packed_list)) == self.max_pack_len, (
        #     f"Internal Error! Found size: {total_num_tokens} mismatch after hard packing."
        # )
        return packed_list
        
    
    def tokenize(self,texts:stream_dataset):
        tokens=self.tokenizer(texts)
        token_nums=np.array([len(t) for t in tokens['input_ids']],dtype=np.int64)
        tokens=Dataset.from_dict(tokens)
        return tokens,token_nums


if __name__ == "__main__":
    tok=AutoTokenizer.from_pretrained("/root/workspace/models/HF/Qwen3-0.6B")
    input_path="/root/workspace/slime_latest/stream/data/origin/data.jsonl"
    output_path="/root/workspace/slime_latest/stream/data/train"
    dataset=stream_dataset(
        input_path=input_path,
        output_path=output_path,
    )
    dataloader = StreamingDataLoader(
        tokenizer=tok,
        dataset=dataset,
        prefetch=4,
        batch_size=1,
        shuffle=True,
        num_workers=1,
        drop_last=False,
        seed=1234,
    )
    for data in dataloader:
        print(data)
