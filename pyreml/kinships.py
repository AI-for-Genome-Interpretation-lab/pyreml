import numpy as np
import pandas as pd
import torch

DTYPE = torch.float64
MISSING = (-128, 127)

def prepare_pedigree(pedigree):

    MISSING_STRINGS = {"", "nan", "none", "na", "n/a", "null"}

    ped = pedigree.copy()
    ped.columns = ped.columns.str.lower()

    if not {"id", "dam", "sire"}.issubset(ped.columns):
        raise ValueError("Pedigree must have columns: id, dam, sire")

    for col in ["id", "sire", "dam"]:
        if col in ped.columns:
            if pd.api.types.is_numeric_dtype(ped[col]):
                ped[col] = ped[col].apply(
                    lambda x: str(int(x)) if pd.notna(x) else np.nan
                )
            else:
                ped[col] = ped[col].apply(
                    lambda x: np.nan
                    if pd.isna(x) or str(x).strip().lower() in MISSING_STRINGS
                    else str(x).strip()
                )

    ped = ped.drop_duplicates(subset="id")
    all_parents = set(ped["dam"]).union(ped["sire"]) - {np.nan}
    founders = all_parents - set(ped["id"])
    founder_rows = pd.DataFrame({"id": list(founders), "dam": np.nan, "sire": np.nan})
    ped = pd.concat([founder_rows, ped], ignore_index=True)
    return ped

def A_genomic(
        X,
        min_MAF: float = 0.05,
        max_missing: float = 0.1,
        shrink: bool = False,
        chunk: int = 10_000,
        device = "cpu",
    ) :
    '''
    This is a direct retranscription of the A_mat
    function from the R paclage: rrBLUP
    X is a diploid species SNP matrix encoded: -1, 0, 1
    Missing calls are np.nan in a float X, and -128
    or 127 in an integer X (e.g. int8): 127 is what
    -128 wraps to when an int8 0, 1, 2 is shifted by -1.
    X is read by blocks of `chunk` markers: it may stay
    on CPU in a compact dtype, only one block at a time
    is cast to float64 and sent to `device`.
    the following parameters are fixed:
        - impute.method = "mean"
        - shrink.method = "EJ"
    '''

    n, p = X.shape

    def block(sl):
        Xb = torch.as_tensor(X[:, sl], device=device)
        if Xb.is_floating_point():
            miss = torch.isnan(Xb)
        else:
            miss = torch.isin(Xb, torch.tensor(MISSING, dtype=Xb.dtype, device=device))
        return Xb.masked_fill(miss, 0).to(DTYPE), miss

    # first pass: marker filters, frequencies and row means of W
    freq = torch.empty(p, dtype=DTYPE, device=device)
    keep = torch.empty(p, dtype=torch.bool, device=device)
    W_sum = torch.zeros(n, dtype=DTYPE, device=device)
    lo, hi = float("inf"), -float("inf")
    for start in range(0, p, chunk):
        sl = slice(start, start + chunk)
        Xb, miss = block(sl)
        lo, hi = min(lo, Xb.min().item()), max(hi, Xb.max().item())
        called = (~miss).sum(dim=0)
        fb = (Xb.sum(dim=0) + called) / called / 2
        kb = (torch.minimum(fb, 1 - fb) >= min_MAF) & (miss.to(DTYPE).mean(dim=0) <= max_missing)
        freq[sl], keep[sl] = fb, kb
        W_sum += Xb[:, kb].add_(1 - 2 * fb[kb]).masked_fill_(miss[:, kb], 0).sum(dim=1)

    if lo >= 0 and hi > 1:
        raise ValueError(
            "X must be encoded -1, 0, 1 with np.nan (float) or -128 / 127 (integer) for missing calls."
        )

    m = int(keep.sum())
    var_A = 2 * torch.mean(freq[keep] * (1 - freq[keep]))
    W_mean = W_sum / m

    # second pass: K = Z Z' / m, Z being W centered on its row means
    K = torch.zeros(n, n, dtype=DTYPE, device=device)
    sum_q2 = 0.0
    for start in range(0, p, chunk):
        sl = slice(start, start + chunk)
        Xb, miss = block(sl)
        kb, fb = keep[sl], freq[sl]
        Z = Xb[:, kb].add_(1 - 2 * fb[kb]).masked_fill_(miss[:, kb], 0).sub_(W_mean[:, None])
        K.addmm_(Z, Z.T)
        if shrink:
            sum_q2 += Z.square_().sum(dim=0).square_().sum()
    K /= m

    if shrink:
        # Endelman & Jannink, with the sums over n x n matrices in closed form:
        # sum(Z2 Z2') = sum_k (sum_i z_ik^2)^2 and sum((S - mu I)^2) = sum(S^2) - tr(S)^2 / n
        tr = K.diagonal().sum()
        sum_S2 = torch.linalg.vector_norm(K) ** 2
        b2 = sum_q2 / m**2 - sum_S2 / m
        d2 = sum_S2 - tr**2 / n
        delta = float(torch.clip(b2 / d2, 0, 1))
        print(f"Shrinkage intensity: {delta:.2f}")
        K.mul_(1 - delta)
        K.diagonal().add_(delta * tr / n)

    # W W' / m = Z Z' / m + W_mean W_mean'
    return K.addr_(W_mean, W_mean).div_(var_A)

def A_pedigree(pedigree: pd.DataFrame, device = "cpu") -> torch.Tensor:
    '''
    This is a direct retranscription of the makeD
    function from the R paclage: nadiv
    pedigree is a pandas dataframe with 3 columns:
        - ID: the individual
        - DAM and SIRE: its parents, may be NA
    '''
    ped = pedigree.copy()
    ped.columns = ped.columns.str.lower()

    # --- checks ---
    if not {"id", "dam", "sire"}.issubset(ped.columns):
        raise ValueError("Pedigree must have columns: id, dam, sire")

    if ped["id"].duplicated().any():
        dups = ped["id"][ped["id"].duplicated()].unique().tolist()
        raise ValueError(f"Duplicate individuals: {dups}")

    known_dam = ped["dam"].dropna().unique()
    known_sire = ped["sire"].dropna().unique()
    all_ids = set(ped["id"])
    missing_parents = (set(known_dam) | set(known_sire)) - all_ids
    if missing_parents:
        raise ValueError(f"Parents not in pedigree: {sorted(missing_parents)}")

    # --- generation assignment + sort ---
    ids = ped["id"].values
    dam = ped["dam"].values
    sire = ped["sire"].values
    n = len(ids)
    id_to_idx = {v: i for i, v in enumerate(ids)}

    gen = np.zeros(n, dtype=int)
    changed = True
    while changed:
        changed = False
        for i in range(n):
            g = 0
            if pd.notna(dam[i]):
                g = max(g, gen[id_to_idx[dam[i]]] + 1)
            if pd.notna(sire[i]):
                g = max(g, gen[id_to_idx[sire[i]]] + 1)
            if g > gen[i]:
                gen[i] = g
                changed = True

    # sort by (gen, dam, sire) with NA first (like na.last=FALSE in R)
    dam_key = np.array([id_to_idx[d] + 1 if pd.notna(d) else 0 for d in dam])
    sire_key = np.array([id_to_idx[s] + 1 if pd.notna(s) else 0 for s in sire])
    sort_idx = np.lexsort((sire_key, dam_key, gen))

    ids_s = ids[sort_idx]
    dam_s = dam[sort_idx]
    sire_s = sire[sort_idx]

    # numeric pedigree (0-based indices in sorted order)
    id_to_sidx = {v: i for i, v in enumerate(ids_s)}
    dam_idx = np.array([id_to_sidx[d] if pd.notna(d) else n for d in dam_s])
    sire_idx = np.array([id_to_sidx[s] if pd.notna(s) else n for s in sire_s])

    # --- Meuwissen & Luo: f and dii ---
    f = np.zeros(n + 1)
    f[n] = -1.0
    dii = np.zeros(n)
    AN = np.empty(2 * n, dtype=float)
    li = np.zeros(n)

    for k in range(n):
        dii[k] = 0.5 - 0.25 * (f[dam_idx[k]] + f[sire_idx[k]])

        if k > 0 and dam_idx[k] == dam_idx[k-1] and sire_idx[k] == sire_idx[k-1]:
            f[k] = f[k-1]
        else:
            li[k] = 1.0
            ai = 0.0
            j = k
            cnt = 0
            while j >= 0:
                sj = sire_idx[j]
                dj = dam_idx[j]
                if sj < n:
                    AN[cnt] = sj
                    li[sj] += 0.5 * li[j]
                    cnt += 1
                if dj < n:
                    AN[cnt] = dj
                    li[dj] += 0.5 * li[j]
                    cnt += 1
                ai += li[j] * li[j] * dii[j]
                j = -n - 1  # empty sentinel
                for h in range(cnt):
                    if AN[h] > j:
                        j = int(AN[h])
                for h in range(cnt):
                    if AN[h] == j:
                        AN[h] = -n - 1
            f[k] = ai - 1.0
            li[:k+1] = 0.0

    # --- Tinv and assembly ---
    Tinv = torch.eye(n, dtype=DTYPE, device=device)
    for parent_idx in (dam_idx, sire_idx):
        known = np.where(parent_idx < n)[0]
        Tinv[known, parent_idx[known]] = -0.5

    sqrt_dii_inv = torch.diag(torch.sqrt(1.0 / torch.as_tensor(dii, dtype=DTYPE, device=device)))
    L = torch.linalg.solve(sqrt_dii_inv @ Tinv, torch.eye(n, dtype=DTYPE, device=device))
    A = L @ L.T

    # --- reorder to original pedigree order ---
    inv_sort = np.argsort(sort_idx)
    A = A[inv_sort][:, inv_sort]

    return A

def D_pedigree(pedigree: pd.DataFrame, device = "cpu") -> torch.Tensor:
    '''
    This is a direct retranscription of the makeD
    function from the R paclage: nadiv
    pedigree is a pandas dataframe with 3 columns:
        - ID: the individual
        - DAM and SIRE: its parents, may be NA
    
    NB1: makeD is an approximation, it is only exact
    in the absence of inbreeding.

    NB2: whenever one or the other parent is missing,
    the individual is treated as a founder (both
    parents missing)
    '''
    # the pair loop reads A element by element: kept in numpy, on CPU
    A = A_pedigree(pedigree, "cpu").numpy()

    ped = pedigree.copy()
    ped.columns = ped.columns.str.lower()

    ids = ped["id"].values
    dam = ped["dam"].values.copy()
    sire = ped["sire"].values.copy()

    # force founders when only one parent is known
    only_dam = pd.notna(dam) & pd.isna(sire)
    only_sire = pd.isna(dam) & pd.notna(sire)
    dam[only_dam] = None
    sire[only_sire] = None

    id_to_idx = {v: i for i, v in enumerate(ids)}
    n = len(ids)

    dam_idx = np.array([id_to_idx[d] if pd.notna(d) else -1 for d in dam])
    sire_idx = np.array([id_to_idx[s] if pd.notna(s) else -1 for s in sire])

    D = np.zeros((n, n))
    half_A = A / 2.0

    for k in range(n):
        if dam_idx[k] == -1:
            continue
        for j in range(k):
            if dam_idx[j] == -1:
                continue
            dk, sk = dam_idx[k], sire_idx[k]
            dj, sj = dam_idx[j], sire_idx[j]
            val = half_A[dk, dj] * half_A[sk, sj] + half_A[dk, sj] * half_A[sk, dj]
            if val != 0.0:
                D[k, j] = val
                D[j, k] = val

    np.fill_diagonal(D, 2.0 - np.diag(A))
    return torch.as_tensor(D, dtype=DTYPE, device=device)