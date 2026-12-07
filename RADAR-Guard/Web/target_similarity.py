"""CLIP ViT-B/32 text-to-target cosine for a single BLIP caption case."""

THRESHOLD = 0.80


def score_captions(clip_model, clip, torch, device, target, clean, attacked, final):
    if not all(isinstance(text, str) and text.strip() for text in (target, clean, attacked)):
        raise ValueError("Target, clean and attacked captions must be nonempty")
    texts = [target.strip(), clean.strip(), attacked.strip()]
    if final is not None:
        if not isinstance(final, str) or not final.strip():
            raise ValueError("Final caption must be nonempty or null")
        texts.append(final.strip())
    with torch.inference_mode():
        tokens = clip.tokenize(texts, truncate=True).to(device)
        vectors = clip_model.encode_text(tokens).float()
        vectors = torch.nn.functional.normalize(vectors, p=2, dim=-1)
        values = (vectors[1:] @ vectors[0]).cpu().tolist()
    return {
        "metric": "CLIP ViT-B/32 text cosine",
        "threshold": THRESHOLD,
        "caption_decoding": "BLIP base_coco deterministic beam (defense base/final)",
        "clean": float(values[0]),
        "attacked": float(values[1]),
        "final": float(values[2]) if final is not None else None,
    }
