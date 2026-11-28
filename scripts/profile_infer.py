"""Profile the prediction path, including ensemble rescoring and candidate ranking."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from ouroboros.data.loader import ShardDataset
from ouroboros.infer import load_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling scripts, however invoked
from predict_real import predict_batch  # noqa: E402
from profile_train import peak_memory, summarise_phase_times, synchronize  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ckpt', action='append', required=True)
    ap.add_argument('--shards', required=True)
    ap.add_argument('--split', default='test')
    ap.add_argument('--beam', type=int, default=5)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--max-samples', type=int, default=100)
    ap.add_argument('--device', default=None, help='cpu or cuda (default: auto)')
    ap.add_argument('--threads', type=int, default=None)
    ap.add_argument('--warmup-batches', type=int, default=0)
    ap.add_argument('--max-vram-gb', type=float, default=None,
                    help='enforce CUDA per-process memory cap in GiB (e.g. 24 or 8)')
    ap.add_argument('--name', required=True)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args(argv)
    if min(a.beam, a.batch_size, a.max_samples) < 1 or a.warmup_batches < 0:
        ap.error('beam, batch-size and max-samples must be positive; warmup-batches >= 0')
    if a.threads is not None:
        torch.set_num_threads(a.threads)
    dev = torch.device(a.device if a.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    hw_info = None
    if dev.type == 'cuda':
        props = torch.cuda.get_device_properties(dev)
        total_bytes = props.total_memory
        if a.max_vram_gb is not None:
            if a.max_vram_gb <= 0:
                ap.error('--max-vram-gb must be positive')
            frac = min(1.0, (a.max_vram_gb * (1024 ** 3)) / total_bytes)
            torch.cuda.set_per_process_memory_fraction(frac, dev.index or 0)
        hw_info = dict(
            device_name=props.name,
            total_vram_gb=round(total_bytes / (1024 ** 3), 2),
            vram_cap_gb=a.max_vram_gb,
        )
    loaded = [load_checkpoint(p, device=dev) for p in a.ckpt]
    models = [m for m, _ in loaded]
    img_dtype = (
        torch.float16
        if all(next(m.parameters()).dtype == torch.float16 for m in models)
        else torch.float32
    )
    size = loaded[0][1]['data']['image_size']
    if any(c['data']['image_size'] != size for _, c in loaded):
        ap.error('ensemble checkpoints must share image_size')
    with ShardDataset(a.shards, a.split, image_size=size, max_samples=a.max_samples) as ds:
        if not len(ds):
            ap.error('no inference samples')
        results = {}
        with torch.inference_mode():
            for beam in dict.fromkeys((1, a.beam)):
                times = {'encoder': [], 'decode': [], 'total': []}
                counts = []
                encoder_seconds = 0.0
                starts = []

                def before(module, args, s=starts):
                    synchronize(dev)
                    s.append(time.perf_counter())

                def after(module, args, output, s=starts):
                    nonlocal encoder_seconds
                    synchronize(dev)
                    encoder_seconds += time.perf_counter() - s.pop()

                hooks = []
                try:
                    for wb in range(a.warmup_batches):
                        w_end = min(len(ds), (wb + 1) * a.batch_size)
                        w_start = wb * a.batch_size
                        if w_start >= len(ds):
                            w_start, w_end = 0, min(len(ds), a.batch_size)
                        w_imgs = torch.stack([ds[i]['image'] for i in range(w_start, w_end)]).to(
                            device=dev, dtype=img_dtype
                        )
                        if beam == 1 and len(models) == 1:
                            models[0].generate(w_imgs)
                        else:
                            predict_batch(models, w_imgs, beam, [], beam > 1)
                    synchronize(dev)
                    for model in models:
                        hooks.extend([model.encoder.register_forward_pre_hook(before),
                                      model.encoder.register_forward_hook(after)])
                    if dev.type == 'cuda':
                        torch.cuda.reset_peak_memory_stats(dev)
                    for start in range(0, len(ds), a.batch_size):
                        end = min(len(ds), start + a.batch_size)
                        images = torch.stack([ds[i]['image'] for i in range(start, end)]).to(
                            device=dev, dtype=img_dtype
                        )
                        encoder_seconds = 0.0
                        synchronize(dev)
                        t0 = time.perf_counter()
                        if beam == 1 and len(models) == 1:
                            models[0].generate(images)
                        else:
                            predict_batch(models, images, beam, [], beam > 1)
                        synchronize(dev)
                        total = time.perf_counter() - t0
                        times['encoder'].append(encoder_seconds)
                        times['decode'].append(max(0.0, total - encoder_seconds))
                        times['total'].append(total)
                        counts.append(len(images))
                    seconds = sum(times['total'])
                    pm = peak_memory(dev)
                    var_entry = dict(
                        samples=sum(counts),
                        batches=len(counts),
                        per_batch=summarise_phase_times(times),
                        ms_per_image={k: 1000 * sum(v) / sum(counts) for k, v in times.items()},
                        images_per_s=sum(counts) / seconds,
                        peak_memory=pm,
                    )
                    if pm is not None:
                        alloc_gb = pm['allocated_bytes'] / (1024 ** 3)
                        res_gb = pm['reserved_bytes'] / (1024 ** 3)
                        var_entry['edge_headroom'] = dict(
                            within_24gb_gpu_cap=res_gb <= 24.0,
                            within_8gb_orin_nano_cap=res_gb <= 8.0,
                            allocated_gb=round(alloc_gb, 4),
                            reserved_gb=round(res_gb, 4),
                        )
                    results[f'beam{beam}'] = var_entry
                finally:
                    for hook in hooks:
                        hook.remove()
    decode_desc = 'candidate generation, ensemble rescoring and ranking; excludes encoder'
    result = dict(
        name=a.name,
        device=str(dev),
        checkpoints=a.ckpt,
        variants=results,
        decode_includes=decode_desc,
    )
    if hw_info is not None:
        result['hardware'] = hw_info
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f'infer_{a.name}.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()
