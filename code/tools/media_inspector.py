"""Multimodal creative media inspector for images, multi-image carousels, and videos."""

from __future__ import annotations

import hashlib
import io
import json
import threading
from pathlib import Path
from typing import Any

from PIL import Image

from llm_client import LLMClient


VLM_SYSTEM_PROMPT = """You are a meticulous marketing creative analyst inspecting real ad creatives.
Describe ONLY what is genuinely visible or audible in the provided image(s), carousel slides, or video:
- Exact on-screen text, headlines, prices, offers, URLs, store names, or street addresses
- People, objects, cup/product counts, colors, backgrounds, phone screens, or UI workflows shown
- If it is a video, provide a chronological scene breakdown with exact MM:SS timestamps (e.g. 00:00–00:03, 00:03–00:04) noting opening hook, product demo moments, on-screen captions, and CTA placement
- If it is a multi-image carousel, inspect each slide in order (Slide 1, Slide 2, ...)
- If the image shows vertical splits (top vs bottom regions), explicitly distinguish what appears in the upper portion vs lower portion.
Never invent or assume details that are not present."""


class MediaInspector:
    """Inspects local .jpg, carousel, and .mp4 creatives using a VLM with disk caching."""

    def __init__(self, dataset_dir: Path, cache_dir: Path, llm: LLMClient) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / "media_descriptions.json"
        self.llm = llm
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = self._load_cache()
        self._by_ad_focus: dict[tuple[str, tuple[str, ...], str], dict[str, Any]] = {}
        for v in self._cache.values():
            aid = v.get("ad_id")
            if not aid:
                continue
            paths = tuple(m.get("path", "") for m in v.get("media_meta", []))
            fq = (v.get("_focus_question") or "").strip()
            self._by_ad_focus[(aid, paths, fq)] = v

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if self.cache_file.exists():
            try:
                return json.loads(self.cache_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def _save_cache(self) -> None:
        tmp = self.cache_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._cache, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.cache_file)

    def _load_media_parts(self, media_paths: list[str]) -> tuple[list[tuple[bytes, str]], list[dict[str, Any]]]:
        parts: list[tuple[bytes, str]] = []
        meta: list[dict[str, Any]] = []

        for rel in media_paths:
            full = self.dataset_dir / rel
            if not full.exists():
                meta.append({"path": rel, "exists": False})
                continue
            ext = full.suffix.lower()
            raw = full.read_bytes()
            if ext in (".jpg", ".jpeg", ".png", ".webp"):
                mime = "image/jpeg" if ext in (".jpg", ".jpeg") else f"image/{ext.lstrip('.')}"
                with Image.open(io.BytesIO(raw)) as im:
                    w, h = im.size
                parts.append((raw, mime))
                meta.append({"path": rel, "type": "image", "bytes": len(raw), "width": w, "height": h})
            elif ext == ".mp4":
                if self.llm.provider == "gemini":
                    parts.append((raw, "video/mp4"))
                    meta.append({"path": rel, "type": "video", "bytes": len(raw)})
                else:
                    # Keyframe extraction fallback for image-only VLMs
                    frames = self._extract_video_keyframes(full)
                    for fb in frames:
                        parts.append((fb, "image/jpeg"))
                    meta.append(
                        {
                            "path": rel,
                            "type": "video_keyframes",
                            "bytes": len(raw),
                            "frames_extracted": len(frames),
                        }
                    )
        return parts, meta

    def _extract_video_keyframes(self, video_path: Path, max_frames: int = 8) -> list[bytes]:
        """Extract evenly spaced JPEG keyframes for image-only VLM providers."""
        try:
            import cv2  # type: ignore

            cap = cv2.VideoCapture(str(video_path))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total <= 0:
                cap.release()
                return []
            indices = [int(i * (total - 1) / max(1, max_frames - 1)) for i in range(min(max_frames, total))]
            frames: list[bytes] = []
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok:
                    ok2, buf = cv2.imencode(".jpg", frame)
                    if ok2:
                        frames.append(buf.tobytes())
            cap.release()
            return frames
        except ImportError:
            try:
                import av  # type: ignore

                container = av.open(str(video_path))
                stream = container.streams.video[0]
                all_frames = [f.to_image() for f in container.decode(stream)]
                container.close()
                if not all_frames:
                    return []
                step = max(1, len(all_frames) // max_frames)
                out = []
                for im in all_frames[::step][:max_frames]:
                    buf = io.BytesIO()
                    im.save(buf, format="JPEG", quality=85)
                    out.append(buf.getvalue())
                return out
            except ImportError:
                return []

    def get_cached_baseline(self, ad_id: str, media_paths: list[str]) -> str | None:
        """Return previously cached baseline VLM description for an ad if present."""
        focus_key = (ad_id, tuple(media_paths), "")
        with self._lock:
            entry = self._by_ad_focus.get(focus_key)
        if entry:
            return entry.get("visual_and_creative_analysis")
        return None

    def inspect_ad(
        self,
        *,
        ad: dict[str, Any],
        focus_question: str = "",
        case_id: str = "global",
    ) -> dict[str, Any]:
        """Inspect ad copy, CTA, and visual media via VLM, caching baseline summaries."""
        ad_id = ad["ad_id"]
        media_paths = ad.get("media_paths") or []
        sig_raw = f"{ad_id}|{self.llm.provider}|{self.llm.cfg.vlm_model}|{'|'.join(media_paths)}|{focus_question.strip()}"
        cache_key = hashlib.sha256(sig_raw.encode("utf-8")).hexdigest()[:24]
        focus_key = (ad_id, tuple(media_paths), focus_question.strip())

        with self._lock:
            if cache_key in self._cache:
                cached = dict(self._cache[cache_key])
                cached["from_cache"] = True
                return cached
            if focus_key in self._by_ad_focus:
                cached = dict(self._by_ad_focus[focus_key])
                cached["from_cache"] = True
                return cached

        parts, media_meta = self._load_media_parts(media_paths)
        if not parts and not ad.get("ad_copy") and not ad.get("cta"):
            return {"ad_id": ad_id, "error": "No copy, CTA, or readable media found."}

        prompt_lines = [
            f"Ad ID: {ad_id}",
            f"Brand: {ad.get('brand')} (source: {ad.get('ad_source')})",
            f"Ad Copy: {ad.get('ad_copy') or '(none)'}",
            f"CTA Button: {ad.get('cta') or '(none)'}",
            f"Media metadata: {json.dumps(media_meta)}",
        ]
        if focus_question.strip():
            prompt_lines.append(
                f"\nFocused Inspection Request:\n{focus_question.strip()}\n"
                "Answer this directly and cite exact timestamps, slide numbers, image regions, or copy lines."
            )
        else:
            prompt_lines.append(
                "\nProvide a structured creative inspection covering:\n"
                "1. Language of copy and on-screen text\n"
                "2. Key visual elements (objects, counts, people, UI/phone shots, locations/addresses, top vs bottom layout)\n"
                "3. Video timeline with MM:SS timestamps if video (opening scene, demos, CTAs)\n"
                "4. Bundled offers, disclaimers, or compliance/eligibility cues."
            )

        if parts:
            vlm_analysis = self.llm.generate_multimodal_text(
                prompt="\n".join(prompt_lines),
                system_instruction=VLM_SYSTEM_PROMPT,
                media_parts=parts,
                case_id=case_id,
                purpose="media_vlm",
            )
        else:
            vlm_analysis = "Text-only ad (no visual media attached)."

        result = {
            "ad_id": ad_id,
            "brand": ad.get("brand"),
            "ad_source": ad.get("ad_source"),
            "ad_copy": ad.get("ad_copy"),
            "cta": ad.get("cta"),
            "media_meta": media_meta,
            "visual_and_creative_analysis": vlm_analysis,
            "_focus_question": focus_question.strip(),
            "from_cache": False,
        }

        with self._lock:
            self._cache[cache_key] = result
            self._by_ad_focus[focus_key] = result
            self._save_cache()

        return result
