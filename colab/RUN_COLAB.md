# Running the FP-OOD Colab notebook — step by step

## 0. Before you start — the GPU requirement (read this first)
The runs need an **A100** (best) or **L4** GPU. **Both require Colab Pro or Pro+.**
- **Free Colab** only gives a **T4**, which has no bf16 — its numbers will *not* match the paper's existing tables, and it cannot run the 3B rows. Do **not** use a T4 for these runs.
- If you have **Colab Pro/Pro+**: use **A100**. It is **required for the 650M and 3B rows** — they OOM on a 22 GB L4 at the paper's batch size. An L4 only runs the 150M job and the ProtT5 embedding.
- **If you picked A100 but it ran on L4:** the setting is only a preference for a *fresh* runtime. Do **Runtime → Disconnect and delete runtime**, confirm A100 in the settings, then **Run all** again. Watch cell 1's `GPU:` line — it should say `A100-SXM4-40GB`.
- If you do **not** have Pro: tell me, and I'll trim the notebook to only the parts that are still meaningful on a T4, or we keep waiting on HF credits.

## Optional — auto-sync results to GitHub
Cell 4 asks for a **GitHub token** (password-style prompt). Paste a token with push access to `shaikn6/fp-ood-benchmark` (fine-grained: *Contents = Read/Write*; or classic: `repo`) and results push to the **`colab-results`** branch after every job — then I read them straight from GitHub. Press **Enter** to skip and rely on Drive + the final zip instead.

## 1. Open the notebook
Click this link (or paste it into your browser):

`https://colab.research.google.com/github/shaikn6/fp-ood-benchmark/blob/main/colab/FP_OOD_colab.ipynb`

If asked, sign in with your Google account. You'll see the notebook titled **"FP-OOD — remaining GPU runs (Colab)"**.

## 2. Pick the GPU
1. Top menu: **Runtime → Change runtime type**.
2. Under **Hardware accelerator** choose **A100 GPU** (or **L4** if A100 is unavailable).
3. Click **Save**.

## 3. Run everything
1. Top menu: **Runtime → Run all**.
2. Colab may warn **"This notebook was not authored by Google"** → click **Run anyway**.
3. A **Google Drive** permission popup appears (from cell 3). Click **Connect to Google Drive**, pick your account, and **Allow** all requested access. This lets results survive a disconnect. *(If you skip it, results are kept only in the session and lost if it drops.)*

That's it — it now runs top to bottom on its own.

## 4. What you'll see, and roughly how long (on A100)
The cells run in this order; each prints progress as it goes:

| Cell | What it does | ~time |
|---|---|---|
| 1–3 | GPU check, clone repo, **"bundle verified against committed runs"**, mount Drive | 2–3 min |
| 5 | **Anchor** — reruns one known cell, then prints a `RULE:` line | ~15 min |
| 6 | **ESM-2 150M** fine-tune, all splits | ~25 min |
| 7 | **FluorCode LoRA placement** (650M) | ~65 min |
| 8 | **3B** (prints `run 3B: True/False` first; skips itself if it won't fit) | ~60 min |
| 9 | **ProtT5** embedding → prints `ProtT5 embeddings saved: (833, 1024)` | ~15 min |
| 10 | **Wrong-position control** (650M) | ~40 min |
| 11 | Zips results and **downloads `fpood_results.zip`** | <1 min |

Total ~3.5–4 hours. You don't need to do anything during the run — just keep the tab open.

Healthy signs: lines like `[color_ood seed42] R2=... MAE=...`, and `returncode 0 (0 = ok)` after each job. A `[skip] ... already done` line just means that piece finished earlier and is being resumed — that's good.

## 5. If it disconnects (common on long runs)
No problem — nothing is lost if you mounted Drive.
1. Reopen the same link.
2. Re-select the GPU (step 2) if asked.
3. **Runtime → Run all** again. It reloads finished results from Drive and continues where it stopped.

To reduce disconnects: keep the browser tab open and the laptop awake; Pro+ has the longest sessions.

## 6. Get the results to me
At the end, cell 11 downloads **`fpood_results.zip`** to your computer's Downloads folder.
- If the auto-download doesn't trigger: open the **Files** panel (folder icon, left sidebar) → it's at `/content/fpood_results.zip` → right-click → **Download**. It's also in your Google Drive under **`MyDrive/fpood_results/`**.
- **Send that `fpood_results.zip` back to me here.** It contains the result JSONs plus the ProtT5 embedding, and I fold all of it into the paper.

## 7. If anything errors
Copy the red error text from the cell that failed and send it to me — I'll fix the notebook and push an update you can re-run. You don't need to debug anything yourself.
