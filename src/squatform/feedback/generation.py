def sampling_arguments(temperature, top_p):
    if temperature <= 0:
        return {"do_sample": False}
    return {"do_sample": True, "temperature": temperature, "top_p": top_p}


class TransformersGenerator:
    def __init__(self, model_id, device="cuda", max_new_tokens=256, temperature=0.0, top_p=1.0):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16).to(device)
        self.model.eval()
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

    def generate(self, prompt, image_path=None):
        import torch
        from PIL import Image

        content = ([{"type": "image"}] if image_path else []) + [{"type": "text", "text": prompt}]
        text = self.processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
        if image_path:
            with Image.open(image_path) as image:
                images = [image.convert("RGB")]
        else:
            images = None
        inputs = self.processor(text=[text], images=images, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output_ids = self.model.egnerate(**inputs, max_new_tokens=self.max_new_tokens, **sampling_arguments(self.temperature, self.top_p))
        new_tokens = output_ids[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
