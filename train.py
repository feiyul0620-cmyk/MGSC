"""Train MGSC or evaluate the checkpoint selected on the validation split."""

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from mgsc import CONFIG, ROOT, CityData
from mgsc.ablations import VARIANTS, build
from mgsc.metrics import by_category, errors, score
from mgsc.training import (
    EpochStats,
    balanced_batches,
    epoch_lr,
    gradient_norms,
    prediction_stats,
)

T = CONFIG["training"]
L = CONFIG["loss"]


def save(path, record):
    path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def on_device(batch, device):
    return {k: batch[k].to(device) for k in ("x", "x_local", "x_global", "target_context", "y")}


@torch.no_grad()
def predict(model, city, split, args):
    model.eval()
    days = city.targets(split)
    pred = np.concatenate(
        [
            model(on_device(b, args.device)).point.cpu().numpy()
            for b in city.iter_batches(split, min(16, args.batch_size))
        ]
    )
    y = np.asarray(city.counts[days])
    result = errors(y, pred)
    categories = by_category(y, pred, city.crime_types)
    macro = {k: float(np.mean([v[k] for v in categories.values()])) for k in result}
    return dict(
        pooled=result,
        macro=macro,
        categories=categories,
        score=score(result),
        prediction=prediction_stats(y, pred),
    ), pred


def run(city, seed, args):
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = build(city, variant=args.variant).to(args.device)
    root = args.out / CONFIG["name"]
    if args.variant != "full":
        root = root / "ablations" / args.variant
    directory = root / city.city / str(seed)
    bestfile = directory / "best.pt"
    meta = {
        "name": CONFIG["name"],
        "city": city.city,
        "seed": seed,
        "resolution_m": city.resolution,
        "grids": list(city.grid_ids),
        "types": list(city.crime_types),
        "k": getattr(model.heads[0], "k", None),
        "variant": args.variant,
    }
    if args.mode == "test":
        stored = torch.load(bestfile, map_location="cpu", weights_only=True)
        if stored["meta"] != meta:
            raise ValueError("Checkpoint metadata differs from the requested MGSC run")
        model.load_state_dict(stored["model"])
        result, pred = predict(model, city, "test", args)
        result.update(epoch=stored["epoch"], meta=meta)
        save(directory / "test.json", result)
        np.savez_compressed(
            directory / "test.npz",
            pred=pred,
            target_t=city.targets("test"),
            y=city.counts[city.targets("test")],
            category=np.asarray(city.crime_types),
        )
        print(
            CONFIG["name"],
            args.variant,
            "test",
            city.city,
            seed,
            "pooled",
            result["pooled"],
            "macro_f1",
            result["macro"]["f1"],
        )
        return
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError(
            f"Run folder already contains files. Choose another --out for {directory}"
        )
    optim = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=T["weight_decay"])
    bf16 = args.device.type == "cuda" and args.precision == "bf16"
    targets = city.targets("train")
    sizes = [len(part) for part in balanced_batches(targets, args.batch_size)]
    options = dict(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        optimizer="Adam",
        batching="balanced",
        batch_sizes=sizes,
        steps_per_epoch=len(sizes),
        train_days=len(targets),
        schedule="constant_then_cosine",
        constant_epochs=T["constant_epochs"],
        min_lr_ratio=T["min_lr_ratio"],
        min_lr=epoch_lr(args.epochs, args.epochs, args.lr, T["constant_epochs"], T["min_lr_ratio"]),
        gamma=args.gamma,
        coarse_weight=args.coarse_weight,
        eta=args.eta,
        precision=args.precision,
        device=str(args.device),
        torch=str(torch.__version__),
        numpy=np.__version__,
        python=sys.version,
        weight_decay=T["weight_decay"],
        clip=T["clip"],
    )
    save(directory / "settings.json", dict(meta=meta, training=options))
    best = math.inf
    for epoch in range(1, args.epochs + 1):
        model.train()
        torch.manual_seed(seed + epoch - 1 + 700000)
        days = np.random.default_rng(seed + epoch - 1).permutation(targets)
        lr = epoch_lr(epoch, args.epochs, args.lr, T["constant_epochs"], T["min_lr_ratio"])
        for group in optim.param_groups:
            group["lr"] = lr
        stats = EpochStats()
        for batch_days in balanced_batches(days, args.batch_size):
            data = on_device(city.batch(batch_days), args.device)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type=args.device.type, dtype=torch.bfloat16, enabled=bf16):
                out = model(data)
                terms = model.loss(
                    out, data["y"], gamma=args.gamma, coarse_weight=args.coarse_weight, eta=args.eta
                )
                loss = terms["total"]
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            norms = gradient_norms(model)
            total_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), T["clip"], error_if_nonfinite=True
            )
            stats.add(len(batch_days), terms, norms, total_norm)
            optim.step()
        diagnostics = stats.result(T["clip"])
        val, _ = predict(model, city, "val", args)
        row = dict(
            epoch=epoch,
            lr=lr,
            training_loss=diagnostics["loss_terms"]["total"],
            training=diagnostics,
            validation=val,
        )
        with (directory / "epochs.jsonl").open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(row, allow_nan=False) + "\n")
        if val["score"] < best:
            best = val["score"]
            tmp = bestfile.with_suffix(".tmp")
            torch.save(dict(meta=meta, model=model.state_dict(), epoch=epoch, score=best), tmp)
            tmp.replace(bestfile)
            save(directory / "best_validation.json", row)
        print(
            CONFIG["name"],
            args.variant,
            city.city,
            seed,
            epoch,
            "lr",
            lr,
            "validation",
            val["score"],
            "best",
            best,
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "test"])
    p.add_argument("--variant", choices=VARIANTS, default="full")
    p.add_argument("--city", choices=["CHI", "NYC", "both"], required=True)
    p.add_argument(
        "--seed", default="all", help="One integer, or all for the configured seeds of each city"
    )
    p.add_argument("--data-root", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "runs")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=T["epochs"])
    p.add_argument("--batch-size", type=int, default=T["batch_size"])
    p.add_argument("--lr", type=float, default=T["lr"])
    p.add_argument("--gamma", type=float, default=L["gamma"])
    p.add_argument("--lambda", dest="coarse_weight", type=float, default=L["lambda"])
    p.add_argument("--eta", type=float, default=L["eta"])
    p.add_argument("--precision", choices=["auto", "fp32", "bf16"], default="auto")
    args = p.parse_args()
    if min(args.epochs, args.batch_size, args.lr) <= 0:
        p.error("epochs, batch size and learning rate must be positive")
    args.device = torch.device(args.device)
    if args.device.type == "cuda":
        torch.cuda.set_device(args.device.index or 0)
    can_bf = args.device.type == "cuda" and torch.cuda.is_bf16_supported()
    if args.precision == "auto":
        args.precision = "bf16" if can_bf else "fp32"
    if args.precision == "bf16" and not can_bf:
        p.error("BF16 requires an enabled CUDA device with BF16 support")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    if args.seed != "all":
        try:
            seed_value = int(args.seed)
        except ValueError:
            p.error("--seed must be an integer or all")
        if not 0 <= seed_value < 2**32:
            p.error("--seed must be in [0, 2**32)")
    for name in ["CHI", "NYC"] if args.city == "both" else [args.city]:
        city = CityData(name, root=args.data_root)
        seeds = CONFIG["seeds"][name] if args.seed == "all" else [seed_value]
        for seed in seeds:
            run(city, seed, args)


if __name__ == "__main__":
    main()
