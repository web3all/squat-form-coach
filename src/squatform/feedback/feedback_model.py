import math
import time

import torch

FEEDBACK_MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
FEEDBACK_INSTRUCTION = "Give squat coaching feedback for this photo of the bottom of a squat."
IMAGE_ONLY_NOTE = "No detector output is available; judge from the photo only."
LANGUAGE_LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
IGNORE_INDEX = -100
MAX_IMAGE_PIXELS = 401_408
MIN_IMAGE_PIXELS = 65_536


def load_feedback_processor(source):
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(source, size={"longest_edge": MAX_IMAGE_PIXELS, "shortest_edge": MIN_IMAGE_PIXELS})


def release_cached_memory(device):
    if device.type == "mps":
        torch.mps.empty_cache()


def build_messages(structured_input, target_text):
    prompt_text = f"{FEEDBACK_INSTRUCTION}\n{structured_input if structured_input is not None else IMAGE_ONLY_NOTE}"
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
    if target_text is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": target_text}]})
    return messages


def encode_example(processor, image, structured_input, target_text):
    prompt_text = processor.apply_chat_template(build_messages(structured_input, None), add_generation_prompt=True)
    full_text = processor.apply_chat_template(build_messages(structured_input, target_text), add_generation_prompt=False)
    encoded = dict(processor(text=[full_text], images=[image], return_tensors="pt"))
    prompt_length = processor(text=[prompt_text], images=[image], return_tensors="pt")["input_ids"].shape[1]
    labels = encoded["input_ids"].clone()
    labels[:, :prompt_length] = IGNORE_INDEX
    encoded["labels"] = labels
    return encoded


def apply_lora(model, rank=16, alpha=32, dropout=0.05):
    from peft import LoraConfig, get_peft_model
    return get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=LANGUAGE_LORA_TARGETS))


def _to_device(encoded, device):
    return {name: tensor.to(device) for name, tensor in encoded.items()}


PROGRESS_EVERY_STEPS = 50


def require_finite_loss(loss_value, epoch, step):
    if not math.isfinite(loss_value):
        raise FloatingPointError(f"non-finite training loss {loss_value} at epoch {epoch}, step {step}")


def report_progress(epoch, step, steps_per_epoch, mean_loss, epoch_start):
    elapsed_minutes = (time.monotonic() - epoch_start) / 60
    position = f"{step}/{steps_per_epoch}" if steps_per_epoch else f"{step}"
    time_left_suffix = (f", about {(steps_per_epoch - step) * elapsed_minutes / step:.0f} min left in the epoch" if steps_per_epoch else "")
    print(f"epoch {epoch} step {position} running_loss {mean_loss:.4f} {elapsed_minutes:.1f} minute{time_left_suffix}", flush=True)


def train_feedback_model(model, train_examples, val_examples, epochs, learning_rate, accumulation_steps, device,
                         save_best, patience=2, steps_per_epoch=None, progress_every=PROGRESS_EVERY_STEPS):
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=learning_rate)
    best_loss, epochs_without_improvement, history = float("inf"), 0, []
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        total_loss, num_examples, epoch_start = 0.0, 0, time.monotonic()
        for step, encoded in enumerate(train_examples(), start=1):
            loss = model(**_to_device(encoded, device)).loss
            loss_value = loss.item()
            require_finite_loss(loss_value, epoch, step)
            (loss / accumulation_steps).backward()
            total_loss += loss.value
            num_examples += 1
            if step % progress_every == 0:
                report_progress(epoch, step, steps_per_epoch, total_loss / num_examples, epoch_start)
            if step % accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                release_cached_memory(device)
            model.eval()
            with torch.no_grad():
                val_losses = [model(**_to_device(encoded, device)).loss.item() for encoded in val_examples]
            val_loss = sum(val_losses) / max(len(val_losses), 1)
            history.append({"epoch": epoch, "train_loss": total_loss / max(num_examples, 1), "val_loss": val_loss})
            print(f"epoch {epoch} train_loss {history[-1]['train_loss']:.4f} val_loss {val_loss:.4f}")
            if val_loss < best_loss:
                best_loss, epochs_without_improvement = val_loss, 0
                save_best(model)
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    break
    return history


@torch.no_grad()
def generate_feedback(model, processor, image, structured_input, device, max_new_tokens=128):
    model.eval()
    prompt_text = processor.apply_chat_template(build_messages(structured_input, None), add_generation_prompt=True)
    inputs = _to_device(dict(processor(text=[prompt_text], images=[image], return_tensors="pt")), device)
    output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.batch_decode(output_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
