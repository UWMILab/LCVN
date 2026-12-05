import copy
import random
import torch
from PIL import Image
from torch.utils.data import Dataset


class InterleaveAnoleTokenizedDataset(Dataset):
    def __init__(
        self,
        dataset,
        model,
        processor,
        split,
        input_max_length,
        label_max_length,
        input_format,
        augment_max_k=8,
        **kwargs,
    ):
        self.model = model
        self.processor = processor
        self.split = split
        self.dataset = dataset

        self.input_max_length = input_max_length
        self.label_max_length = label_max_length
        self.augment_max_k = augment_max_k

        self.label_processor = copy.deepcopy(self.processor)
        self.label_processor.tokenizer.padding_side = "right"

        self.processor.tokenizer.padding_side = "left"

    def __len__(self):
        return len(self.dataset)

    def _base_model(self):
        # Supports both PeftModel (lora_model.model.model) and bare Anole model
        if hasattr(self.model, "base_model") and hasattr(self.model.base_model, "model"):
            return self.model.base_model.model.model
        return self.model.model

    def __getitem__(self, idx):
        item = self.dataset[idx]

        input_text = item['input_text']
        input_imgs = [img.convert("RGB") for img in item['input_imgs']] if item['input_imgs'] else []
        label_text = item['label_text']
        label_imgs = [img.convert("RGB") for img in item['label_imgs']] if item['label_imgs'] else []

        if self.split in ['train']:
            if self.augment_max_k > 0 and input_imgs:
                input_imgs = [self.augment_image(img, random.randint(0, self.augment_max_k)) for img in input_imgs]

            tokenized_input = self.processor(
                [input_text],
                images=input_imgs if input_imgs else None,
                padding="max_length",
                return_tensors="pt",
                max_length=self.input_max_length,
            )

            tokenized_label = self.label_processor(
                [label_text],
                images=label_imgs if label_imgs else None,
                padding="max_length",
                return_tensors="pt",
                max_length=self.label_max_length,
            )
            tokenized_label = {
                k: v[:, 1:] if k in ['input_ids', 'attention_mask'] else v
                for k, v in tokenized_label.items()
            }  # omit <s> starting token

            base = self._base_model()
            with torch.no_grad():
                if label_imgs:
                    mask = tokenized_label['input_ids'] == self.model.config.image_token_id
                    img_tokens = base.get_image_tokens(
                        tokenized_label['pixel_values'].to(self.model.device).to(torch.bfloat16)
                    ).to(torch.int64).to(tokenized_label['input_ids'].device).reshape(-1)
                    expected_length = mask.sum()
                    if img_tokens.shape[0] != expected_length:
                        print(f"Shape mismatch in label: img_tokens={img_tokens.shape}, expected={expected_length}")
                        img_tokens = img_tokens[:expected_length]
                    tokenized_label['input_ids'][mask] = img_tokens

                if input_imgs:
                    mask = tokenized_input['input_ids'] == self.model.config.image_token_id
                    img_tokens = base.get_image_tokens(
                        tokenized_input['pixel_values'].to(self.model.device).to(torch.bfloat16)
                    ).to(torch.int64).to(tokenized_input['input_ids'].device).reshape(-1)
                    expected_length = mask.sum()
                    if img_tokens.shape[0] != expected_length:
                        print(f"Shape mismatch in input: img_tokens={img_tokens.shape}, expected={expected_length}")
                        img_tokens = img_tokens[:expected_length]
                    tokenized_input['input_ids'][mask] = img_tokens
                    _ = tokenized_input.pop("pixel_values")

            label_ids = torch.cat(
                (torch.full(tokenized_input['input_ids'].shape, -100), tokenized_label['input_ids']), 1
            )
            label_ids[label_ids == self.processor.tokenizer.pad_token_id] = -100

            tokenized_input['input_ids'] = torch.cat(
                (tokenized_input['input_ids'], tokenized_label['input_ids']), 1
            )
            tokenized_input['attention_mask'] = torch.cat(
                [tokenized_input.pop('attention_mask'), tokenized_label["attention_mask"]], 1
            )

            return {
                **tokenized_input,
                "labels": label_ids,
            }

        else:
            tokenized_input = self.processor(
                text=input_text,
                images=input_imgs if input_imgs else None,
                padding="max_length",
                return_tensors="pt",
                max_length=self.input_max_length,
            )

            if input_imgs:
                base = self._base_model()
                with torch.no_grad():
                    mask = tokenized_input['input_ids'] == self.model.config.image_token_id
                    img_tokens = base.get_image_tokens(
                        tokenized_input['pixel_values'].to(self.model.device).to(torch.bfloat16)
                    ).to(torch.int64).to(tokenized_input['input_ids'].device).reshape(-1)
                    expected_length = mask.sum()
                    if img_tokens.shape[0] != expected_length:
                        print(f"Shape mismatch in eval input: img_tokens={img_tokens.shape}, expected={expected_length}")
                        img_tokens = img_tokens[:expected_length]
                    tokenized_input['input_ids'][mask] = img_tokens
                    tokenized_input.pop("pixel_values", None)

            return {
                **tokenized_input,
            }

    @torch.no_grad()
    def augment_image(self, reconstructed_img, k):
        base = self._base_model()
        for _ in range(k):
            tokenized_image = self.processor(
                text="<image>",
                images=reconstructed_img,
                return_tensors='pt',
            )['pixel_values'].to(torch.bfloat16).to(self.model.device)
            img_tokens = base.get_image_tokens(tokenized_image)
            reconstructed_img_pixels = base.decode_image_tokens(img_tokens)
            reconstructed_img = self.processor.postprocess_pixel_values(reconstructed_img_pixels).squeeze()
            reconstructed_img = Image.fromarray(reconstructed_img.permute(1, 2, 0).detach().cpu().numpy())
        return reconstructed_img
