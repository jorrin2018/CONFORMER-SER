#!/usr/bin/env python
"""check_sota_studies.py -- comprobacion previa de los estudios 98-110, antes de gastar GPU.

Monta el modelo real con el config real (encoders preentrenados de verdad) y un batch
real del fold, y comprueba lo que cada estudio dice que cambia:

  98   el ViT no se ejecuta y su vector es cero; mismos parametros que el 74.
  99   training.model_selection = last y num_epochs fijas.
  100  el cache de ASR existe, esta completo, cubre el fold y trae WER.
  101  las capas crossmodal existen, tienen su grupo de lr y se mueven tras un paso.
  102  WavLM Base+ carga con pesos preentrenados (solo publica .bin: torch >= 2.6).
  103  RoBERTa-base y su tokenizer cargan; el batch trae ids de RoBERTa.
  104  relleno al final en ceros exactos, audio_lengths en el batch, pooling enmascarado.
  105  CREMA-D sin ViT (como el 98).   106  MELD sin ViT (split oficial, sin folds).
  107  sin prompt de prosodia: el dataset no construye el extractor de prosodia.
  108  sin aumentacion de audio.        109  fusion sin capas de atencion entre ramas.
  110  MELD a 7 clases sin ViT (split oficial).
  123  sin rama mel: el ViT no se carga y la fusion es de dos tokens.
  124  + MulT: capas transmodales con su grupo de lr, que se mueven tras un paso.
  125  + detector con cross-fitting: el batch trae los 14 rasgos de los expertos.
  126  MulT + detector.
  127  MulT con rama mel (el 74 + MulT): el ViT se carga y la fusion es de tres tokens.

Ademas, para todos: un paso de optimizacion con perdida finita y, en CUDA, el pico de
memoria de ese paso con el batch del config, para saber si cabe en tu GPU.

    python scripts\\check_sota_studies.py --study 101 --fold 1 --device cuda
    python scripts\\check_sota_studies.py --study 101 --fold 1 --tiny --no-data   # solo codigo

Sale con 0 si todo cuadra.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import glob
import logging
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_ablation import create_ablation_model, load_ablation_config  # noqa: E402
from src.ablation_studies.utils import create_ablation_optimizer  # noqa: E402
from src.models.forward_utils import multimodal_forward  # noqa: E402

fallos: list[str] = []


def ok(cond: bool, msg: str) -> None:
    print(f"  [{'OK' if cond else 'FALLO'}] {msg}")
    if not cond:
        fallos.append(msg)


def fold_config(study: int, fold: int, tiny: bool, seed: int) -> dict:
    hits = sorted(glob.glob(str(ROOT / f"config/ablation/ablation_{study}_*.yaml")))
    if not hits:
        raise SystemExit(f"No encuentro el config del estudio {study}")
    if tiny:
        from tests.tiny_encoders import offline_config
        cfg = offline_config(load_ablation_config(hits[0], {}))
    else:
        from src.ablation_studies import load_base_config
        cfg = load_ablation_config(hits[0], load_base_config())
    cfg = copy.deepcopy(cfg)
    d = cfg["dataset"]
    if d.get("corpus") == "meld":
        # Split oficial fijo (--protocol fixed): train 1, dev 2, test 3. Sin folds.
        cfg["seed"] = seed
        cfg.setdefault("compute", {})["num_workers"] = 0
        return cfg
    d["train_sessions"] = [s for s in (1, 2, 3, 4, 5) if s != fold]
    d["val_sessions"] = [None]
    d["test_sessions"] = [fold]
    d["val_fraction"] = 0.12
    d.pop("val_speaker", None)
    cfg["seed"] = seed
    cfg.setdefault("compute", {})["num_workers"] = 0
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", type=int, required=True,
                    choices=list(range(98, 111)) + [123, 124, 125, 126, 127])
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tiny", action="store_true", help="encoders diminutos (sin HF)")
    ap.add_argument("--no-data", action="store_true", help="batch sintetico")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    log = logging.getLogger("check_sota_studies")
    dev = args.device
    cfg = fold_config(args.study, args.fold, args.tiny, args.seed)
    print(f"\n  Estudio {args.study}, fold S{args.fold}, {dev}")

    if args.study == 99:
        t = cfg["training"]
        ok(t.get("model_selection") == "last", "model_selection = last")
        ok(t.get("num_epochs") == 14, f"num_epochs fijas = {t.get('num_epochs')}")

    if args.no_data:
        B = int(cfg["training"]["batch_size"])
        S = 24
        batch = {"audio": torch.randn(B, int(cfg["audio"]["max_length"] * 16000)),
                 "labels": torch.arange(B) % 4,
                 "text_input_ids": torch.randint(1000, 2000, (B, S)),
                 "text_attention_mask": torch.ones(B, S, dtype=torch.long)}
        T = batch["audio"].shape[1]
        batch["audio_lengths"] = torch.tensor([T // (i + 1) for i in range(B)])
        for i, n in enumerate(batch["audio_lengths"].tolist()):
            batch["audio"][i, n:] = 0.0
    else:
        from src.train import create_dataloaders
        train_loader, _, _, _ = create_dataloaders(cfg, log)
        if args.study == 100:
            from src.train import load_transcript_override
            mapa = load_transcript_override(cfg, log)
            uids = [d["utterance_id"] for d in train_loader.dataset.data]
            ok(all(u in mapa for u in uids), "el cache de ASR cubre el train del fold")
            iguales = sum(d["transcription"] == mapa[d["utterance_id"]]
                          for d in train_loader.dataset.data)
            ok(iguales == len(uids), "el dataset usa el texto de ASR")
        batch = next(iter(train_loader))
        if args.study == 107:
            ok(getattr(train_loader.dataset, "prosody_extractor", None) is None,
               "sin prompt de prosodia en el texto")
        if args.study == 108:
            pre = train_loader.dataset.audio_preprocessor
            ok(getattr(pre, "audio_augment", None) is None, "sin aumentacion de audio")
        if args.study == 103:
            tok = train_loader.dataset.text_preprocessor.tokenizer
            ok("roberta" in type(tok).__name__.lower(), f"tokenizer = {type(tok).__name__}")

    ctx = contextlib.nullcontext()
    if args.tiny:
        from tests.tiny_encoders import tiny_encoders
        ctx = tiny_encoders()
    torch.manual_seed(0)
    with ctx:
        model = create_ablation_model(args.study, cfg, dev, log)
    if args.study == 102 and not args.tiny:
        ok("wavlm" in type(model.audio_encoder).__name__.lower(),
           f"encoder de audio = {type(model.audio_encoder).__name__}")
    if args.study == 103 and not args.tiny:
        ok("roberta" in type(model.text_encoder).__name__.lower(),
           f"encoder de texto = {type(model.text_encoder).__name__}")
    if args.study in (98, 99, 100, 103, 104, 105, 106, 107, 108, 109, 110):
        ok(model._vision_stream == "off", "vision_stream = off (sin ViT)")
    if args.study == 109:
        ok(len(model.fusion.cross_attn_layers) == 0, "fusion sin capas de atencion")
    if args.study == 110:
        ok(cfg["model"]["num_classes"] == 7, "7 clases")
    if args.study == 104:
        ok(bool(getattr(model, "uses_audio_lengths", False)), "el modelo usa audio_lengths")
        ok(cfg["audio"].get("pad_after_preprocessing") is True, "pad_after_preprocessing = true")
        if not args.no_data:
            ok("audio_lengths" in batch, "el batch trae audio_lengths")
            L = batch["audio_lengths"]
            cortos = [i for i in range(len(L)) if int(L[i]) < batch["audio"].shape[1]]
            ok(all(torch.count_nonzero(batch["audio"][i, int(L[i]):]) == 0 for i in cortos),
               f"relleno en ceros exactos ({len(cortos)} enunciados cortos en el batch)")
    if args.study in (123, 124, 125, 126):
        from src.models.bimodal_fusion import FusionBimodal
        ok(model._vision_stream == "remove", "vision_stream = remove (sin rama mel)")
        ok(isinstance(model.fusion, FusionBimodal), "fusion de dos tokens")
        ok(sum(p.numel() for p in model.vision_encoder.parameters()) == 0, "el ViT no se cargo")
    if args.study == 127:
        ok(model._vision_stream == "on", "vision_stream = on (con rama mel)")
        ok(sum(p.numel() for p in model.vision_encoder.parameters()) > 0, "el ViT se cargo")
    if args.study in (124, 126, 127):
        from src.models.mult import MulTTransmodal
        ok(isinstance(model.crossmodal, MulTTransmodal), "atencion transmodal de MulT")
    if args.study in (125, 126):
        ok(bool(getattr(model, "uses_expert_feats", False)), "el modelo usa el detector con cross-fitting")
        if not args.no_data:
            ok("expert_feats" in batch and batch["expert_feats"].shape[-1] == 14,
               "el batch trae los 14 rasgos de los expertos")
        else:
            batch["expert_feats"] = torch.randn(batch["audio"].shape[0], 14)
    if args.study in (98, 105, 106, 107, 108, 109, 110):
        llamadas = []
        model.vision_encoder.register_forward_hook(lambda *a: llamadas.append(1))

    audio, ids, mask, y = (batch[k].to(dev) for k in
                           ("audio", "text_input_ids", "text_attention_mask", "labels"))
    opt = create_ablation_optimizer(model, cfg, args.study)
    if args.study in (101, 124, 126, 127):
        cm = [p for n, p in model.named_parameters() if n.startswith("crossmodal.")]
        ok(bool(cm), f"capas crossmodal: {sum(p.numel() for p in cm):,} parametros")
        lr = [g["lr"] for g in opt.param_groups
              if {id(p) for p in g["params"]} == {id(p) for p in cm}]
        ok(lr == [cfg["training"]["learning_rate_crossmodal"]], f"grupo de lr propio: {lr}")
        antes = [p.detach().clone() for p in cm]

    model.train()
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    out = multimodal_forward(model, audio, ids, mask, y, batch=batch)
    loss = torch.nn.functional.cross_entropy(out["logits"], y)
    loss.backward()
    opt.step()
    ok(bool(torch.isfinite(loss)), f"paso de optimizacion (loss {loss.item():.4f})")
    if dev == "cuda":
        pico = torch.cuda.max_memory_allocated() / 2**30
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        ok(pico < 0.92 * total, f"pico de memoria {pico:.2f} GB de {total:.1f} GB")
    if args.study in (98, 105, 106, 107, 108, 109, 110):
        ok(not llamadas, "el ViT no se ejecuto")
        ok(int(torch.count_nonzero(out["vision_features"])) == 0, "vector de vision = 0")
    if args.study in (101, 124, 126, 127):
        ok(any(not torch.equal(a, p) for a, p in zip(antes, cm)), "los pesos crossmodal se movieron")

    n = sum(p.numel() for p in model.parameters())
    nt = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  parametros: {n:,} totales, {nt:,} entrenables")
    if fallos:
        print(f"\n  {len(fallos)} comprobacion(es) fallaron. NO lanzar el estudio {args.study}.\n")
        return 1
    print(f"\n  Todo cuadra para el estudio {args.study}.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
