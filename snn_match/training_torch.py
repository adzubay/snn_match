"""PyTorch counterparts of the TensorFlow pieces of snn_match.training, for train_siamese_torch.ipynb.

Loading, leakage checks, evaluation and plots are framework-free and stay in snn_match.training;
this module only replaces the cropping, batching, training loop, embedding and checkpoint I/O.
Everything runs on the GPU when there is one: Apple's Metal (MPS) on a Mac, else CUDA, else CPU.

The whole window array X is copied to the device once (float32, ~1 GB for 86k windows), and each
batch is gathered there by index, so no waveform crosses the host/device boundary while training.
"""

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F


def pick_device(prefer: str = None) -> torch.device:
    """``prefer`` ("mps", "cuda", "cpu") if given, else the best available: MPS, CUDA, CPU."""
    if prefer:
        return torch.device(prefer)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def random_crop(x, max_shift: int, training: bool, generator=None):
    """Crop [B, npts, 3] to [B, npts - 2*max_shift, 3]: random offset in training, centred else.

    Same as snn_match.training.random_crop: each window gets its own offset of up to
    +-max_shift samples around the P-aligned centre.
    """
    if max_shift <= 0:
        return x
    n = x.shape[1] - 2 * max_shift
    if not training:
        return x[:, max_shift:max_shift + n]
    b = x.shape[0]
    off = torch.randint(0, 2 * max_shift + 1, (b,), device=x.device, generator=generator)
    idx = off[:, None] + torch.arange(n, device=x.device)[None, :]
    return torch.gather(x, 1, idx[:, :, None].expand(-1, -1, x.shape[2]))


def augment(x, gain=(0.8, 1.25), noise=0.05):
    """Training augmentation of [B, npts, 3] windows: each window and channel is scaled by its
    own random factor drawn uniformly from ``gain``, then Gaussian noise of std ``noise`` x the
    window's RMS is added (so the noise level does not depend on the amplitude scale). Applied
    independently to anchors, positives and negatives. ``gain=None`` / ``noise=0`` skip a part."""
    if gain is not None:
        x = x * torch.empty(x.shape[0], 1, x.shape[2], device=x.device).uniform_(*gain)
    if noise:
        rms = x.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
        x = x + noise * rms * torch.randn_like(x)
    return x


def triplet_batches(Xd, triplets, batch_size, shuffle=False, generator=None, margins=None):
    """Yield [3B, npts, 3] batches (anchors, then positives, then negatives) gathered from the
    device-resident Xd. ``triplets`` is a device int64 tensor [n, 3]; with ``shuffle`` it is
    permuted afresh on every call (one call per epoch). The last batch may be smaller.
    With ``margins`` (a device tensor [n], one per triplet) it yields (batch, margins[B])."""
    n = len(triplets)
    order = (torch.randperm(n, generator=generator).to(triplets.device) if shuffle
             else torch.arange(n, device=triplets.device))
    for i in range(0, n, batch_size):
        rows = order[i:i + batch_size]
        xb = Xd[triplets[rows].T.reshape(-1)]
        yield xb if margins is None else (xb, margins[rows])


def _run_epoch(encoder, loss_fn, Xd, triplets, batch_size, optimizer=None, generator=None,
               margins=None):
    """One pass over ``triplets``; trains when ``optimizer`` is given. Returns mean loss, acc
    (averaged over batches, like Keras' Mean metrics). With per-triplet ``margins`` the loss is
    called as ``loss_fn(encoder, xb, training, margin=<margins of the batch>)``."""
    training = optimizer is not None
    encoder.train(training)
    tot_loss = torch.zeros((), device=Xd.device)
    tot_acc = torch.zeros((), device=Xd.device)
    nb = 0
    with torch.set_grad_enabled(training):
        for batch in triplet_batches(Xd, triplets, batch_size, shuffle=training,
                                     generator=generator, margins=margins):
            if margins is None:
                loss, acc = loss_fn(encoder, batch, training)
            else:
                loss, acc = loss_fn(encoder, batch[0], training, margin=batch[1])
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            tot_loss += loss.detach()
            tot_acc += acc.detach()
            nb += 1
    # one host sync per epoch instead of one per batch
    return (tot_loss / nb).item(), (tot_acc / nb).item()


def fit(encoder, loss_fn, X, fit_triplets, mon_triplets=None, *, epochs=100, batch_size=256,
        learning_rate=1e-3, seed=0, patience=12, lr_patience=4, lr_factor=0.5, min_lr=1e-5,
        device=None, verbose=True, fit_margins=None, mon_margins=None, weight_decay=0.0,
        redraw=None):
    """Train ``encoder`` with Adam (AdamW if ``weight_decay`` > 0) on triplet batches; returns a Keras-style history dict.

    ``loss_fn(encoder, xb, training) -> (loss, acc)`` takes a [3B, npts, 3] batch (anchors,
    positives, negatives) and does the cropping. Matches the Keras notebook's callbacks:
    - EarlyStopping on the monitor loss (training loss if there is no monitor set), patience
      ``patience``; the best epoch's weights are restored at the end (also when it runs all
      ``epochs``, whereas Keras restores only when it stops early);
    - ReduceLROnPlateau: multiply the learning rate by ``lr_factor`` after ``lr_patience``
      epochs without a 1e-4 improvement, down to ``min_lr``.

    ``weight_decay`` > 0 switches to AdamW: decoupled decay (each step every weight shrinks by
    lr x weight_decay) on the conv and linear weights only; biases and BatchNorm parameters
    (all 1-D) are not decayed. 0 keeps plain Adam, exactly as before.

    ``fit_margins`` / ``mon_margins`` (optional, one per triplet) are passed to ``loss_fn`` as
    ``margin=`` for each batch, e.g. a margin that grows with the triplet's cc gap.

    ``redraw`` (optional): ``redraw(epoch) -> (fit_triplets, fit_margins or None)``, called at
    the start of every epoch (0, 1, ...) to train that epoch on a fresh set of triplets. It
    replaces ``fit_triplets`` / ``fit_margins`` from epoch 0 on; the monitor set stays fixed, so
    early stopping still compares like with like.
    """
    device = device or next(encoder.parameters()).device
    Xd = torch.as_tensor(np.ascontiguousarray(X), dtype=torch.float32, device=device)
    T_fit = torch.as_tensor(np.asarray(fit_triplets), dtype=torch.long, device=device)
    T_mon = (torch.as_tensor(np.asarray(mon_triplets), dtype=torch.long, device=device)
             if mon_triplets is not None and len(mon_triplets) else None)
    def as_rows(t):
        return torch.as_tensor(np.asarray(t), dtype=torch.long, device=device)

    def as_margins(m):
        return None if m is None else torch.as_tensor(np.asarray(m), dtype=torch.float32,
                                                      device=device)

    M_fit, M_mon = as_margins(fit_margins), as_margins(mon_margins)
    if T_mon is not None and (M_fit is None) != (M_mon is None):
        raise ValueError("pass mon_margins together with fit_margins (or neither)")
    gen = torch.Generator().manual_seed(seed)   # CPU generator: the per-epoch permutation
    # Keras' Adam uses epsilon 1e-7 (torch's default is 1e-8)
    if weight_decay:
        params = [p for p in encoder.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            [{"params": [p for p in params if p.ndim > 1], "weight_decay": weight_decay},
             {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0}],
            lr=learning_rate, eps=1e-7)
    else:
        optimizer = torch.optim.Adam(encoder.parameters(), lr=learning_rate, eps=1e-7)

    watch = "val_loss" if T_mon is not None else "loss"
    history = {k: [] for k in ("loss", "triplet_acc", "val_loss", "val_triplet_acc",
                               "learning_rate")}
    if T_mon is None:
        del history["val_loss"], history["val_triplet_acc"]
    best, best_state, best_epoch, wait = np.inf, None, -1, 0
    lr_best, lr_wait = np.inf, 0
    for epoch in range(epochs):
        t0 = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        if redraw is not None:
            tri, mar = redraw(epoch)
            T_fit, M_fit = as_rows(tri), as_margins(mar)
            if T_mon is not None and (M_fit is None) != (M_mon is None):
                raise ValueError("redraw must return margins exactly when mon_margins is given")
        loss, acc = _run_epoch(encoder, loss_fn, Xd, T_fit, batch_size, optimizer, gen, M_fit)
        history["loss"].append(loss)
        history["triplet_acc"].append(acc)
        history["learning_rate"].append(lr)
        if T_mon is not None:
            vloss, vacc = _run_epoch(encoder, loss_fn, Xd, T_mon, batch_size, margins=M_mon)
            history["val_loss"].append(vloss)
            history["val_triplet_acc"].append(vacc)
        _sync(device)
        if verbose:
            msg = f"Epoch {epoch + 1}/{epochs} - {time.perf_counter() - t0:.1f}s - loss: {loss:.4f}" \
                  f" - triplet_acc: {acc:.4f}"
            if T_mon is not None:
                msg += f" - val_loss: {vloss:.4f} - val_triplet_acc: {vacc:.4f}"
            print(msg + f" - learning_rate: {lr:.4g}", flush=True)

        current = history[watch][-1]
        # early stopping (Keras min_delta = 0)
        if current < best:
            best, best_epoch, wait = current, epoch, 0
            best_state = copy.deepcopy(encoder.state_dict())
        else:
            wait += 1
        # learning-rate decay (Keras ReduceLROnPlateau, min_delta = 1e-4, cooldown 0)
        if current < lr_best - 1e-4:
            lr_best, lr_wait = current, 0
        else:
            lr_wait += 1
            if lr_wait >= lr_patience and lr > min_lr:
                new_lr = max(lr * lr_factor, min_lr)
                for g in optimizer.param_groups:
                    g["lr"] = new_lr
                lr_wait = 0
                if verbose:
                    print(f"  reducing learning rate to {new_lr:.4g}")
        if wait >= patience:
            if verbose:
                print(f"  early stopping: no {watch} improvement in {patience} epochs")
            break
    if best_state is not None:
        encoder.load_state_dict(best_state)
        if verbose:
            print(f"restored weights from epoch {best_epoch + 1} ({watch} {best:.4f})")
    return history


@torch.no_grad()
def embed(encoder, X, max_shift: int, batch_size: int = 1024, device=None) -> np.ndarray:
    """Encodings of every window (centred crop), [n, emb_dim], as a numpy array."""
    device = device or next(encoder.parameters()).device
    encoder.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(np.ascontiguousarray(X[i:i + batch_size]), dtype=torch.float32,
                             device=device)
        out.append(encoder(random_crop(xb, max_shift, training=False)).cpu().numpy())
    return np.concatenate(out)


def summary(encoder) -> None:
    """Print the layers and parameter counts (like Keras' model.summary())."""
    print(encoder)
    n = sum(p.numel() for p in encoder.parameters())
    nt = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    print(f"total params: {n:,} | trainable: {nt:,}")


def save_encoder(encoder, path, data, settings: dict = None, history=None) -> None:
    """Save the encoder (.pt: its constructor config + weights) and the same <path>.json as the
    Keras version (snn_match.training.save_encoder). ``encoder.config`` must hold the keyword
    arguments that rebuild it, including ``input_shape`` and ``emb_dim``."""
    from pathlib import Path

    from snn_match.training import write_encoder_meta

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cfg = dict(encoder.config)
    torch.save({"config": cfg, "state_dict": {k: v.cpu() for k, v in encoder.state_dict().items()}},
               path)
    write_encoder_meta(path, data, cfg["input_shape"], cfg["emb_dim"], settings, history)


def load_encoder(path, data, input_shape, build, device=None):
    """Rebuild an encoder saved by save_encoder with ``build(**config)``, load its weights and
    check it against these stations and dataset (same checks as the Keras load_encoder)."""
    from snn_match.training import check_encoder_meta

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    have = tuple(cfg["input_shape"])
    if have != tuple(input_shape):
        raise ValueError(f"{path} takes input {have} but this dataset/notebook needs "
                         f"{tuple(input_shape)} (window length or MAX_SHIFT_S differ)")
    encoder = build(**cfg)
    encoder.load_state_dict(ckpt["state_dict"])
    encoder.to(device or pick_device())
    check_encoder_meta(path, data)
    return encoder
