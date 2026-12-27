import os
from typing import Any, Dict, Optional, List

import torch
import torch.distributed as dist

from backbone.shared.data import ImageFinder
from config.backbone.constants import (
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    IMAGE_TOKEN_INDEX,
)
from backbone.shared.multimodal.conversation import SeparatorStyle, conv_templates
from backbone.shared.multimodal.data_processor import process_images, tokenizer_image_token
from backbone.shared.multimodal.generation_utils import KeywordsStoppingCriteria
from backbone.shared.runtime_logging import disable_torch_init

from .inference_engine import (
    BaseInferenceAdapter,
    InferenceContext,
    decode_new_tokens,
    default_generate,
    read_image,
)


def _vision_input_device_dtype(context: InferenceContext) -> tuple[torch.device, torch.dtype]:
    """Align image tensors with the loaded MLLM vision tower (device + dtype)."""
    vt = context.model.get_vision_tower() if hasattr(context.model, "get_vision_tower") else None
    if vt is not None:
        try:
            p = next(vt.parameters())
            if not p.is_meta:
                return p.device, p.dtype
        except StopIteration:
            pass
    from core.load_model import _resolve_model_device

    dev = _resolve_model_device(context.model)
    llm_dtype = getattr(context.model, "dtype", None)
    if llm_dtype is None:
        llm_dtype = torch.float16
    return dev, llm_dtype


def _generate_batches(
    context: InferenceContext,
    prompts: List[str],
    tokens: List[torch.Tensor],
    pixels: List[Optional[torch.Tensor]],
) -> List[Dict[str, str]]:
    """Generate compatible rows together, then restore the input order."""
    # One dense image tensor cannot represent text-only rows or mixed
    # resolutions. Group by image shape, never by prompt length.
    groups = {}
    for index, image in enumerate(pixels):
        key = tuple(image.shape) if image is not None else None
        groups.setdefault(key, []).append(index)

    from core.load_model import _resolve_model_device

    device = _resolve_model_device(context.model)
    pad_id = context.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = context.tokenizer.eos_token_id
    conv = conv_templates[context.args.conv_mode]
    stop = conv.sep2 if conv.sep_style == SeparatorStyle.TWO else conv.sep
    outputs = [{} for _ in prompts]
    for shape, indices in groups.items():
        lengths = [len(tokens[i]) for i in indices]
        width = max(lengths)
        input_ids = torch.full((len(indices), width), pad_id, dtype=torch.long)
        mask = torch.zeros_like(input_ids)
        for row, i in enumerate(indices):
            length = lengths[row]
            input_ids[row, -length:] = tokens[i]
            # pad_id can also be a legitimate EOS token.
            mask[row, -length:] = 1

        images = None
        if shape is not None:
            img_device, img_dtype = _vision_input_device_dtype(context)
            images = torch.stack([pixels[i] for i in indices]).to(
                device=img_device, dtype=img_dtype, non_blocking=True,
            )
        generated = default_generate(
            context.model, input_ids.to(device, non_blocking=True), images, context.args,
            attention_mask=mask.to(device, non_blocking=True),
        )
        if len(generated) != len(indices):
            raise RuntimeError(f"Generated {len(generated)} rows for {len(indices)} prompts.")
        context.generation_calls += 1
        context.largest_batch = max(context.largest_batch, len(indices))
        context.variable_length_batches += int(min(lengths) != width)
        # Each row can finish at a different time. Truncate only its own
        # decoded answer, never the other rows in the batch.
        answers = context.tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True)
        for i, answer in zip(indices, answers):
            if stop and stop.strip():
                answer = answer.split(stop, 1)[0]
            outputs[i] = {"prompt": prompts[i], "text": answer.strip()}
    return outputs


class DefaultTaskAdapter(BaseInferenceAdapter):
    def __init__(self, recursive_image_search: bool = True, auto_mmtag_for_plain: bool = False) -> None:
        self.recursive_image_search = recursive_image_search
        self.auto_mmtag_for_plain = auto_mmtag_for_plain
        self.image_finder: Optional[ImageFinder] = None

    def on_model_ready(self, context: InferenceContext) -> None:
        disable_torch_init()
        if self.recursive_image_search and getattr(context.args, "image_folder", None):
            self.image_finder = ImageFinder(context.args.image_folder)

        if self.auto_mmtag_for_plain:
            model_name = context.model_name
            conv_mode = context.args.conv_mode
            if "plain" in model_name and "finetune" not in model_name.lower() and "mmtag" not in conv_mode:
                context.args.conv_mode = conv_mode + "_mmtag"
                print(
                    f"It seems that this is a plain model, but it is not using a mmtag prompt, "
                    f"auto switching to {context.args.conv_mode}."
                )

    def _build_question_with_image_token(self, question: str, model_config: Any) -> str:
        if getattr(model_config, "mm_use_im_start_end", False):
            return DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + question
        return DEFAULT_IMAGE_TOKEN + "\n" + question

    def _resolve_image_path(self, image_file: str, image_folder: str) -> str:
        if self.image_finder is not None:
            return self.image_finder.find(image_file)
        return os.path.join(image_folder, image_file)

    def infer_one(self, sample: Dict[str, Any], context: InferenceContext) -> Dict[str, str]:
        return self.infer_batch([sample], context)[0]

    def infer_batch(self, samples: List[Dict[str, Any]], context: InferenceContext) -> List[Dict[str, str]]:
        prompts = []
        input_ids_list = []
        images_list = []

        for sample in samples:
            question = sample["text"]
            image_file = sample.get("image")
            qs = question.replace(DEFAULT_IMAGE_TOKEN, "")
            if image_file:
                qs = self._build_question_with_image_token(qs, context.model.config)

            conv = conv_templates[context.args.conv_mode].copy()
            conv.append_message(conv.roles[0], qs)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()
            prompts.append(question)

            image_tensor = None
            if image_file:
                image_path = self._resolve_image_path(image_file, context.args.image_folder)
                with read_image(image_path) as image:
                    image_tensor = process_images(
                        [image], context.image_processor, context.model.config)[0]
            images_list.append(image_tensor)

            input_id = tokenizer_image_token(
                prompt, context.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
            input_ids_list.append(input_id)

        return _generate_batches(context, prompts, input_ids_list, images_list)


class ScienceQATaskAdapter(BaseInferenceAdapter):
    """
    ScienceQA task adapter.

    Anchors are loaded by the base stack / load_model_for_inference; this class only implements inference.
    """

    def on_model_ready(self, context: InferenceContext) -> None:
        """Called when the model is ready."""
        disable_torch_init()

        if hasattr(context.model, 'initialize_text_modules'):
            context.model.initialize_text_modules(context.args)
            print("Text tower modules initialized")

        self._verify_anchors_loaded(context.model)

    def _verify_anchors_loaded(self, model: Any) -> None:
        """Check anchor tensors exist."""
        missing = []
        for attr in ['image_anchors', 'text_anchors', 'image_boundary', 'text_boundary']:
            if not hasattr(model, attr):
                missing.append(attr)

        if missing:
            print(f"Warning: Missing anchors: {missing}")
        else:
            num_tasks = len(model.image_anchors) if hasattr(
                model, 'image_anchors') else 0
            print(f"Anchors loaded for {num_tasks} tasks")

    def infer_one(self, sample: Dict[str, Any], context: InferenceContext) -> Dict[str, str]:
        return self.infer_batch([sample], context)[0]

    def infer_batch(self, samples: List[Dict[str, Any]], context: InferenceContext) -> List[Dict[str, str]]:
        if getattr(context.args, "answer_prompter", False):
            # Fallback to serial for answer_prompter logic due to its interactive step
            outputs = []
            for sample in samples:
                outputs.append(self._infer_one_serial(sample, context))
            return outputs

        prompts = []
        input_ids_list = []
        images_list = []

        for sample in samples:
            question = sample["text"]
            qs = question.replace("<image>", "").strip()
            cur_prompt = qs

            image_tensor = None
            if sample.get("image"):
                with read_image(os.path.join(context.args.image_folder, sample["image"])) as image:
                    image_tensor = context.image_processor.preprocess(
                        image, return_tensors="pt")["pixel_values"][0]

                if getattr(context.model.config, "mm_use_im_start_end", False):
                    qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + \
                        DEFAULT_IM_END_TOKEN + "\n" + qs
                else:
                    qs = DEFAULT_IMAGE_TOKEN + "\n" + qs
                cur_prompt = "<image>\n" + cur_prompt
            images_list.append(image_tensor)

            if getattr(context.args, "single_pred_prompt", False):
                suffix = "Answer with the option's letter from the given choices directly."
                qs = qs + "\n" + suffix
                cur_prompt = cur_prompt + "\n" + suffix

            conv = conv_templates[context.args.conv_mode].copy()
            conv.append_message(conv.roles[0], qs)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()
            prompts.append(cur_prompt)

            input_id = tokenizer_image_token(
                prompt, context.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
            input_ids_list.append(input_id)

        return _generate_batches(context, prompts, input_ids_list, images_list)

    def _infer_one_serial(self, sample: Dict[str, Any], context: InferenceContext) -> Dict[str, str]:
        question = sample["text"]
        qs = question.replace("<image>", "").strip()
        cur_prompt = qs

        # Images
        images = None
        if "image" in sample:
            image = read_image(os.path.join(
                context.args.image_folder, sample["image"]))
            image_tensor = context.image_processor.preprocess(
                image, return_tensors="pt")["pixel_values"][0]
            images = image_tensor.unsqueeze(0).half().cuda()

            if getattr(context.model.config, "mm_use_im_start_end", False):
                qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + \
                    DEFAULT_IM_END_TOKEN + "\n" + qs
            else:
                qs = DEFAULT_IMAGE_TOKEN + "\n" + qs
            cur_prompt = "<image>\n" + cur_prompt

        # Optional answer-choice suffix
        if context.args.single_pred_prompt:
            suffix = "Answer with the option's letter from the given choices directly."
            qs = qs + "\n" + suffix
            cur_prompt = cur_prompt + "\n" + suffix

        # Build conversation
        conv = conv_templates[context.args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        # Tokenize
        input_ids = tokenizer_image_token(
            prompt, context.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        input_ids = input_ids.unsqueeze(0).cuda()

        # Stop string
        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        keywords = [stop_str]
        stopping_criteria = [KeywordsStoppingCriteria(
            keywords, context.tokenizer, input_ids)] if conv.version == "v0" else None

        # Generate
        output_ids = default_generate(
            context.model,
            input_ids,
            images,
            context.args,
            max_new_tokens=getattr(context.args, "max_new_tokens", 1024),
            stopping_criteria=stopping_criteria,
        )
        outputs = decode_new_tokens(
            context.tokenizer, output_ids, input_ids).strip()

        if outputs.endswith(stop_str):
            outputs = outputs[:-len(stop_str)]
        outputs = outputs.strip()

        # Optional second-stage answer extraction
        if context.args.answer_prompter:
            outputs_reasoning = outputs
            prompt_with_answer = prompt + outputs_reasoning + " ###\nANSWER:"
            answer_input_ids = tokenizer_image_token(
                prompt_with_answer,
                context.tokenizer,
                IMAGE_TOKEN_INDEX,
                return_tensors="pt",
            ).unsqueeze(0).cuda()

            answer_output_ids = default_generate(
                context.model,
                answer_input_ids,
                images,
                context.args,
                max_new_tokens=64,
                stopping_criteria=stopping_criteria,
            )
            answer_text = decode_new_tokens(
                context.tokenizer, answer_output_ids, answer_input_ids).strip()
            if answer_text.endswith(stop_str):
                answer_text = answer_text[:-len(stop_str)]
            answer_text = answer_text.strip()
            outputs = outputs_reasoning + "\n The answer is " + answer_text

        return {
            "prompt": cur_prompt,
            "text": outputs,
        }
