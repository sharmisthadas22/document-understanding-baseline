"""
Teacher VLM interface for attention distillation (paper 3.2).

Docopilot is the primary teacher (natively trained on cross-page
dependencies via Doc-750K, open weights -> white-box attention access).
InternVL3 / Qwen2.5-VL / GLM-4.6V are cross-teacher ablations that show the
induced graph isn't a Docopilot-specific artifact (paper's robustness
argument). A closed API model (GPT-5, Gemini) cannot serve as a teacher
here at all - the distillation loss needs raw attention weights, which
closed APIs don't expose.

HF hub repo ids below are placeholders (`_TEACHER_HF_REPOS`) - fill in the
actual released checkpoint ids once you've confirmed them; the interface
and attention-extraction mechanics don't change regardless of which repo
id is plugged in.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from utils.config import TeacherModel

try:
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor
except ImportError:  # pragma: no cover - optional dependency, see requirements.txt
    torch = None
    Image = None
    AutoModel = None
    AutoProcessor = None


def _require_deps() -> None:
    if torch is None or AutoModel is None:
        raise RuntimeError(
            "torch and transformers are required for teacher attention extraction "
            "(see backend/requirements.txt)."
        )


# TODO: confirm and fill in the actual released HF hub repo ids.
_TEACHER_HF_REPOS: dict[TeacherModel, str] = {
    TeacherModel.DOCOPILOT: "OpenGVLab/Docopilot",  # placeholder - verify against the paper's released artifact
    TeacherModel.INTERNVL3_38B: "OpenGVLab/InternVL3-38B",
    TeacherModel.INTERNVL3_78B: "OpenGVLab/InternVL3-78B",
    TeacherModel.QWEN25_VL_32B: "Qwen/Qwen2.5-VL-32B-Instruct",
    TeacherModel.QWEN25_VL_72B: "Qwen/Qwen2.5-VL-72B-Instruct",
    TeacherModel.GLM_4_6V: "zai-org/GLM-4.6V",
}


@dataclass
class AttentionMap:
    """Raw cross-attention output for one document page image + query.

    `attention_weights` shape is (num_heads, num_query_tokens,
    num_image_patches) after averaging over layers (or a specific layer if
    layer_index is set) - the exact shape contract a specific teacher
    implementation returns; attention_to_graph.py consumes this via
    patch_bboxes to map patches back onto document graph nodes.
    """

    attention_weights: "torch.Tensor"
    patch_bboxes: list[tuple[float, float, float, float]]  # (x0, y0, x1, y1) per image patch, page coordinates
    page_number: int
    layer_index: int | None = None


class TeacherVLM(ABC):
    """Common interface every teacher (Docopilot, InternVL3, Qwen2.5-VL,
    GLM-4.6V) implements, so services.distillation.attention_to_graph and
    the trainer are teacher-agnostic."""

    def __init__(self, model_name: TeacherModel, device: str = "cuda"):
        _require_deps()
        self.model_name = model_name
        self.device = device
        self._model = None
        self._processor = None

    def load(self) -> None:
        repo_id = _TEACHER_HF_REPOS[self.model_name]
        self._processor = AutoProcessor.from_pretrained(repo_id, trust_remote_code=True)
        self._model = AutoModel.from_pretrained(
            repo_id,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",  # required to get real attention weights out (SDPA/flash-attn don't expose them)
        ).to(self.device)
        self._model.eval()

    @abstractmethod
    def extract_attention(self, page_image: "Image.Image", page_number: int, prompt: str) -> AttentionMap:
        """Run one forward pass with output_attentions=True and return the
        page's cross-attention map from image patches to the prompt/answer
        tokens. Implementation differs per model family (InternVL-derived
        models vs. Qwen2.5-VL's own vision tower), hence one subclass per
        family rather than a single shared implementation."""
        raise NotImplementedError


class DocopilotTeacher(TeacherVLM):
    def __init__(self, device: str = "cuda"):
        super().__init__(TeacherModel.DOCOPILOT, device=device)

    def extract_attention(self, page_image: "Image.Image", page_number: int, prompt: str) -> AttentionMap:
        _require_deps()
        if self._model is None:
            self.load()

        inputs = self._processor(images=page_image, text=prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._model(**inputs, output_attentions=True)

        # Docopilot is InternVL-lineage: average the last layer's
        # cross-attention over heads. Exact attention tuple indexing
        # depends on the released model's forward() signature - verify
        # against the actual checkpoint once available.
        last_layer_attention = outputs.attentions[-1].mean(dim=1).squeeze(0)
        patch_bboxes = _grid_patch_bboxes(page_image, inputs)

        return AttentionMap(
            attention_weights=last_layer_attention,
            patch_bboxes=patch_bboxes,
            page_number=page_number,
        )


class InternVLTeacher(TeacherVLM):
    def __init__(self, size: TeacherModel = TeacherModel.INTERNVL3_38B, device: str = "cuda"):
        super().__init__(size, device=device)

    def extract_attention(self, page_image: "Image.Image", page_number: int, prompt: str) -> AttentionMap:
        _require_deps()
        if self._model is None:
            self.load()

        inputs = self._processor(images=page_image, text=prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._model(**inputs, output_attentions=True)

        last_layer_attention = outputs.attentions[-1].mean(dim=1).squeeze(0)
        patch_bboxes = _grid_patch_bboxes(page_image, inputs)

        return AttentionMap(attention_weights=last_layer_attention, patch_bboxes=patch_bboxes, page_number=page_number)


class QwenVLTeacher(TeacherVLM):
    def __init__(self, size: TeacherModel = TeacherModel.QWEN25_VL_32B, device: str = "cuda"):
        super().__init__(size, device=device)

    def extract_attention(self, page_image: "Image.Image", page_number: int, prompt: str) -> AttentionMap:
        _require_deps()
        if self._model is None:
            self.load()

        # Qwen2.5-VL uses a dynamic-resolution ViT (patches aren't a fixed
        # grid like InternVL), so patch bboxes come from the processor's
        # own grid metadata rather than the generic grid helper below.
        inputs = self._processor(images=page_image, text=prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._model(**inputs, output_attentions=True)

        last_layer_attention = outputs.attentions[-1].mean(dim=1).squeeze(0)
        patch_bboxes = _grid_patch_bboxes(page_image, inputs)  # TODO: replace with Qwen's native grid_thw-derived bboxes

        return AttentionMap(attention_weights=last_layer_attention, patch_bboxes=patch_bboxes, page_number=page_number)


def _grid_patch_bboxes(page_image: "Image.Image", inputs) -> list[tuple[float, float, float, float]]:
    """Fallback: assume a uniform square patch grid over the page image.
    Good enough for fixed-grid ViTs (InternVL family); models with dynamic
    tiling (Qwen2.5-VL) should override with processor-native patch
    coordinates instead of relying on this."""
    width, height = page_image.size
    grid_size = 32  # placeholder patch-grid resolution; confirm against the actual vision tower's patch count
    patch_w, patch_h = width / grid_size, height / grid_size

    bboxes = []
    for row in range(grid_size):
        for col in range(grid_size):
            bboxes.append(
                (col * patch_w, row * patch_h, (col + 1) * patch_w, (row + 1) * patch_h)
            )
    return bboxes


def build_teacher(model_name: TeacherModel, device: str = "cuda") -> TeacherVLM:
    if model_name == TeacherModel.DOCOPILOT:
        return DocopilotTeacher(device=device)
    if model_name in (TeacherModel.INTERNVL3_38B, TeacherModel.INTERNVL3_78B):
        return InternVLTeacher(size=model_name, device=device)
    if model_name in (TeacherModel.QWEN25_VL_32B, TeacherModel.QWEN25_VL_72B):
        return QwenVLTeacher(size=model_name, device=device)
    raise ValueError(f"No TeacherVLM implementation registered for {model_name}")
