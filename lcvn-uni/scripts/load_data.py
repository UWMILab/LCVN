import os
from collections import Counter

from datasets import load_dataset, concatenate_datasets

from scripts.tokenized_dataset import AnoleTokenizedDataset
from scripts.interleaved_tokenized_dataset import InterleaveAnoleTokenizedDataset

import datasets
datasets.builder.has_sufficient_disk_space = lambda needed_bytes, directory='.': True


def load_data(dataset, data_dir, val_split="val_seen", max_eval_samples=None):
    data_list = []
    dataset_str = dataset[0]
    dataset_names = dataset_str.split(',')
    print(f"Attempting to load datasets: {dataset_names} from root: {data_dir} (val_split={val_split})")

    for name in dataset_names:
        specific_data_path = os.path.join(data_dir, name)

        if not os.path.exists(specific_data_path):
            print(f"Warning: Path not found for dataset '{name}': {specific_data_path}. Skipping.")
            continue

        if os.environ.get('RANK', '0') == '0':
            print(f"--- Loading dataset: {name} ---")
        data = load_dataset(
            "scripts/navigation.py",
            trust_remote_code=True,
            tasks=['navigation_simulation'],
            modes=['instruction_navigation', 'task_level_evaluation'],
            data_dir=specific_data_path,
            val_split=val_split,
        )
        if os.environ.get('RANK', '0') == '0':
            print(f"Loaded {name}: {len(data['train'])} training samples.")
        data_list.append(data)

    if not data_list:
        raise FileNotFoundError(
            f"No datasets found under data_dir={data_dir} for dataset={dataset_names}"
        )

    concatenate_data = dict()
    for k in data_list[0].keys():
        if k in ['train'] or max_eval_samples is None or max_eval_samples <= 0:
            concatenate_data[k] = concatenate_datasets([i[k] for i in data_list])
        else:
            concatenate_data[k] = concatenate_datasets([
                i[k].shuffle(seed=42).select(range(min(max_eval_samples, len(i[k]))))
                for i in data_list
            ])

    for split in ['train', 'validation', 'test']:
        if split in concatenate_data:
            print(f"\n=== {split.upper()} split train_task distribution ===")
            task_counter = Counter(concatenate_data[split]['train_task'])
            for task, count in task_counter.items():
                print(f"{task}: {count}")

    return concatenate_data


def tokenize_dataset(
    train_split,
    eval_split,
    test_split,
    model,
    processor,
    max_source_length=3100,
    max_target_length=850,
    vq_cache_dir=None,
    dynamic_padding=False,
    **kwargs,
):
    tokenized_data = dict()

    kwargs.pop("data_name", None)

    print(f"Max source length: {max_source_length}")
    print(f"Max target length: {max_target_length}")
    if vq_cache_dir:
        print(f"Using pre-encoded VQ cache: {vq_cache_dir} (dynamic_padding={dynamic_padding})")

    if not kwargs["interleave"]:
        tokenized_dataset_type = AnoleTokenizedDataset
    else:
        tokenized_dataset_type = InterleaveAnoleTokenizedDataset

    common_kwargs = dict(kwargs)
    if kwargs["interleave"]:
        common_kwargs.update({
            "vq_cache_dir": vq_cache_dir,
            "dynamic_padding": dynamic_padding,
        })

    if train_split:
        tokenized_train = tokenized_dataset_type(
            dataset=train_split,
            split='train',
            model=model,
            processor=processor,
            input_max_length=max_source_length,
            label_max_length=max_target_length,
            **common_kwargs,
        )
        tokenized_data['train'] = tokenized_train
    if eval_split:
        tokenized_eval = tokenized_dataset_type(
            dataset=eval_split,
            split='eval',
            model=model,
            processor=processor,
            input_max_length=max_source_length,
            label_max_length=max_target_length,
            **common_kwargs,
        )
        tokenized_data['eval'] = tokenized_eval
    if test_split:
        tokenized_test = tokenized_dataset_type(
            dataset=test_split,
            split='test',
            model=model,
            processor=processor,
            input_max_length=max_source_length,
            label_max_length=max_target_length,
            **common_kwargs,
        )
        tokenized_data['test'] = tokenized_test
    return tokenized_data, max_source_length, max_target_length


def get_image_token_num(model, processor, resolution):
    if hasattr(processor, 'image_seq_length'):
        return processor.image_seq_length
    elif hasattr(model, 'get_image_token_num'):
        return model.get_image_token_num(resolution=resolution)
    else:
        raise NotImplementedError(
            "Either model should have the get_image_token_num method or processor should have the image_seq_length property."
        )
