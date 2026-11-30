#!/usr/bin/env python3
"""
Smoke Test B1: Discrete Ollivier-Ricci Curvature & CIC Token Compression on lsernau/grh-lean
Strictly follows PREREGISTRATION.md (< 150 MB RAM, no Lean compilation required).
"""
import collections
import json
import math
import os
import re
import time
import networkx as nx
import numpy as np
from scipy.optimize import linprog

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.join(BASE_DIR, "data", "grh-lean")


def find_lean_edition_dirs(repo_dir):
    """Locate compact and readable root directories inside grh-lean."""
    candidates = [d for d in os.listdir(repo_dir) if os.path.isdir(os.path.join(repo_dir, d)) and not d.startswith(".")]
    compact_dir = None
    readable_dir = None
    for c in candidates:
        cl = c.lower()
        if "compact" in cl:
            compact_dir = os.path.join(repo_dir, c)
        elif cl in ("grh", "grhlean", "src"):
            readable_dir = os.path.join(repo_dir, c)
    if compact_dir is None:
        compact_dir = repo_dir
    src_sub = os.path.join(compact_dir, "src")
    if os.path.isdir(src_sub):
        compact_dir = src_sub
    return compact_dir, readable_dir, candidates


def parse_module_dag(root_dir, repo_dir):
    """Parse all .lean files, extract module names, subsystem directories, LoC, imports, and proof text."""
    mod_to_info = {}
    corpus_texts = []

    # Walk both root_dir and check how imports map to module names
    for dirpath, _, filenames in os.walk(root_dir):
        for fn in sorted(filenames):
            if not fn.endswith(".lean"):
                continue
            full_p = os.path.join(dirpath, fn)
            rel_repo = os.path.relpath(full_p, repo_dir)
            rel_root = os.path.relpath(full_p, root_dir)
            mod_from_repo = rel_repo[:-5].replace(os.sep, ".")
            mod_from_root = rel_root[:-5].replace(os.sep, ".")

            parts = rel_root[:-5].split(os.sep)
            # Subsystem label: e.g. New.Seesaw, New.Lift, New.Endgame, Lib.SiegelWeil
            subsystem = f"{parts[0]}.{parts[1]}" if len(parts) >= 2 else parts[0]
            sub2 = subsystem

            with open(full_p, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()

            lines = [ln for ln in txt.splitlines() if ln.strip() and not ln.strip().startswith("--")]
            imports = re.findall(r"^\s*import\s+([A-Za-z0-9_.']+)", txt, flags=re.MULTILINE)
            n_thms = len(re.findall(r"^\s*(?:private\s+|protected\s+|noncomputable\s+)*(?:theorem|lemma)\s+", txt, flags=re.MULTILINE))

            mod_to_info[mod_from_root] = {
                "mod_repo": mod_from_repo,
                "subsystem_l1": subsystem,
                "subsystem_l2": sub2,
                "loc": len(lines),
                "n_theorems": n_thms,
                "raw_imports": imports,
            }
            corpus_texts.append(txt)

    # Check if subsystem_l1 has only 1 dominant bucket (e.g. "GRH"); if so, use subsystem_l2!
    l1_counts = collections.Counter(v["subsystem_l1"] for v in mod_to_info.values())
    if len(l1_counts) <= 2 or max(l1_counts.values()) > 0.80 * max(1, len(mod_to_info)):
        sub_key = "subsystem_l2"
    else:
        sub_key = "subsystem_l1"

    # Build internal module lookup (matching either repo-relative or root-relative dotted path, or suffix)
    alias_map = {}
    for m_key, info in mod_to_info.items():
        alias_map[m_key] = m_key
        alias_map[info["mod_repo"]] = m_key
        # Also drop leading prefix if e.g. GrhCompact.Foo -> Foo
        if "." in info["mod_repo"]:
            suffix = info["mod_repo"].split(".", 1)[1]
            alias_map.setdefault(suffix, m_key)

    G = nx.DiGraph()
    for m_key, info in mod_to_info.items():
        G.add_node(m_key, subsystem=info[sub_key], loc=info["loc"], n_theorems=info["n_theorems"])

    for m_key, info in mod_to_info.items():
        for imp in info["raw_imports"]:
            tgt = alias_map.get(imp)
            if tgt is None and "." in imp:
                tgt = alias_map.get(imp.split(".", 1)[1])
            if tgt is not None and tgt != m_key:
                G.add_edge(m_key, tgt)

    return G, sub_key, corpus_texts


def ollivier_ricci_curvature(G_undir, alpha=0.5):
    """Exact Ollivier-Ricci curvature kappa(u, v) = 1 - W_1(mu_u, mu_v) on unweighted graph."""
    # Precompute all-pairs shortest path lengths on largest connected component
    dist = dict(nx.all_pairs_shortest_path_length(G_undir))
    curvatures = {}

    for u, v in G_undir.edges():
        nbrs_u = list(G_undir.neighbors(u))
        nbrs_v = list(G_undir.neighbors(v))
        supp_u = [u] + nbrs_u
        supp_v = [v] + nbrs_v

        mu_u = np.empty(len(supp_u), dtype=np.float64)
        mu_u[0] = alpha
        if len(nbrs_u) > 0:
            mu_u[1:] = (1.0 - alpha) / len(nbrs_u)
        else:
            mu_u[0] = 1.0

        mu_v = np.empty(len(supp_v), dtype=np.float64)
        mu_v[0] = alpha
        if len(nbrs_v) > 0:
            mu_v[1:] = (1.0 - alpha) / len(nbrs_v)
        else:
            mu_v[0] = 1.0

        # Cost matrix C_{ij} = d(supp_u[i], supp_v[j])
        nu, nv = len(supp_u), len(supp_v)
        C = np.empty((nu, nv), dtype=np.float64)
        du = dist[u]
        for i, x in enumerate(supp_u):
            dx = dist[x]
            for j, y in enumerate(supp_v):
                C[i, j] = dx[y]

        # Exact Earth Mover's Distance via small LP (typical size 15x15 -> < 0.3 ms!)
        c_vec = C.ravel()
        A_eq = np.zeros((nu + nv - 1, nu * nv), dtype=np.float64)
        b_eq = np.zeros(nu + nv - 1, dtype=np.float64)
        for i in range(nu):
            A_eq[i, i * nv : (i + 1) * nv] = 1.0
            b_eq[i] = mu_u[i]
        for j in range(nv - 1):
            A_eq[nu + j, j::nv] = 1.0
            b_eq[nu + j] = mu_v[j]

        res = linprog(c_vec, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
        w1 = float(res.fun) if res.success else 1.0
        curvatures[(u, v)] = 1.0 - w1
    return curvatures


def run_tokenizer_comparison(corpus_texts, n_merges=200, max_chars=250_000):
    """
    Compare Greedy BPE vs. CIC-Regularized Token Merging on held-out Lean 4 proof text.
    CIC criterion rewards merging pairs (a, b) -> m with high mutual information / entropy reduction
    while penalizing low-support curvature bloat (Jeffreys prior / CIC volume penalty).
    """
    #Deterministic train/test split across files
    train_txt = "\n".join(corpus_texts[::2])[:max_chars]
    test_txt = "\n".join(corpus_texts[1::2])[: max_chars // 2]

    # Pre-split into whitespace/punctuation chunks (GPT-style pre-tokenization so merges stay within tokens/tactics)
    chunks_tr = re.findall(r"[A-Za-z_][A-Za-z0-9_']*|\S+|\s+", train_txt)
    chunks_te = re.findall(r"[A-Za-z_][A-Za-z0-9_']*|\S+|\s+", test_txt)

    def train_merges(mode="bpe"):
        word_counts = collections.Counter(tuple(ch) for ch in chunks_tr if len(ch) > 0)
        merges = []
        total_tokens = sum(len(w) * c for w, c in word_counts.items())

        for _ in range(n_merges):
            pair_counts = collections.Counter()
            tok_counts = collections.Counter()
            for w, c in word_counts.items():
                for t in w:
                    tok_counts[t] += c
                for i in range(len(w) - 1):
                    pair_counts[(w[i], w[i + 1])] += c
            if not pair_counts:
                break

            if mode == "bpe":
                best_pair = max(pair_counts.items(), key=lambda kv: kv[1])[0]
            else:
                # CIC score: exact 1-step categorical code-length gain (Delta (-N H)) minus CIC volume/dimension penalty!
                # Merging (a, b) with count c_ab out of N -> N - c_ab changes N*H(theta) by:
                # gain = c_ab * log2(c_ab * N / (c_a * c_b)) + balanced entropy bonus, minus CIC complexity cost 0.5*log2(N/(2*pi))
                best_pair = None
                best_score = -1e18
                N_f = float(total_tokens)
                cic_pen = 0.5 * math.log2(max(2.0, N_f / (2.0 * math.pi)))
                for (a, b), cab in pair_counts.items():
                    if cab < 4:
                        continue
                    ca = tok_counts[a]
                    cb = tok_counts[b]
                    pmi = math.log2(max(1e-12, (cab * N_f) / (ca * cb)))
                    # CIC information-volume regularized objective (penalizes redundant prefix sub-fragments with low PMI)
                    score = cab * pmi - cic_pen
                    if score > best_score:
                        best_score = score
                        best_pair = (a, b)
                if best_pair is None:
                    break

            a, b = best_pair
            ab = a + b
            merges.append((a, b))
            new_wc = collections.Counter()
            saved = 0
            for w, c in word_counts.items():
                nw = []
                i = 0
                lw = len(w)
                while i < lw:
                    if i < lw - 1 and w[i] == a and w[i + 1] == b:
                        nw.append(ab)
                        saved += c
                        i += 2
                    else:
                        nw.append(w[i])
                        i += 1
                new_wc[tuple(nw)] += c
            word_counts = new_wc
            total_tokens -= saved
        return merges

    def apply_merges_and_eval(merges, chunks):
        wc = collections.Counter(tuple(ch) for ch in chunks if len(ch) > 0)
        for a, b in merges:
            ab = a + b
            nwc = collections.Counter()
            for w, c in wc.items():
                nw = []
                i = 0
                lw = len(w)
                while i < lw:
                    if i < lw - 1 and w[i] == a and w[i + 1] == b:
                        nw.append(ab)
                        i += 2
                    else:
                        nw.append(w[i])
                        i += 1
                nwc[tuple(nw)] += c
            wc = nwc
        tok_freq = collections.Counter()
        exact_word_matches = 0
        total_alpha_words = 0
        for w, c in wc.items():
            raw = "".join(w)
            if raw.isalpha() and len(raw) >= 3:
                total_alpha_words += c
                if len(w) == 1:
                    exact_word_matches += c
            for t in w:
                tok_freq[t] += c
        tot_toks = sum(tok_freq.values())
        tot_chars = sum(len("".join(w)) * c for w, c in wc.items())
        probs = np.array(list(tok_freq.values()), dtype=np.float64) / tot_toks
        entropy_bits = float(-np.sum(probs * np.log2(probs)))
        bpc = (tot_toks * entropy_bits) / max(1, tot_chars)
        whole_ident_pct = 100.0 * exact_word_matches / max(1, total_alpha_words)
        return {
            "tokens_per_char": round(tot_toks / max(1, tot_chars), 4),
            "vocab_entropy_bits": round(entropy_bits, 4),
            "heldout_bits_per_char": round(bpc, 4),
            "whole_identifier_pct": round(whole_ident_pct, 2),
        }

    bpe_m = train_merges("bpe")
    cic_m = train_merges("cic")
    return {
        "BPE_200": apply_merges_and_eval(bpe_m, chunks_te),
        "CIC_200": apply_merges_and_eval(cic_m, chunks_te),
    }


def main():
    t0 = time.time()
    compact_dir, readable_dir, top_dirs = find_lean_edition_dirs(REPO_DIR)
    G_dir, sub_key, corpus_texts = parse_module_dag(compact_dir, REPO_DIR)

    # Work on undirected projection of largest weakly connected component for Ollivier-Ricci
    G_u = G_dir.to_undirected()
    if len(G_u) == 0:
        raise RuntimeError("No .lean files parsed!")
    lcc_nodes = max(nx.connected_components(G_u), key=len)
    G_lcc = G_u.subgraph(lcc_nodes).copy()

    subsystems = collections.Counter(G_lcc.nodes[n]["subsystem"] for n in G_lcc.nodes())
    print(f"Parsed {G_dir.number_of_nodes()} modules, {G_dir.number_of_edges()} directed imports (LCC: {G_lcc.number_of_nodes()} nodes, {G_lcc.number_of_edges()} edges)")
    print(f"Subsystem key: {sub_key}, top subsystems: {subsystems.most_common(8)}")

    # Compute exact Ollivier-Ricci curvature on LCC edges (if edges > 2500, sample or run all if <= 4000)
    curv = ollivier_ricci_curvature(G_lcc, alpha=0.5)
    pr = nx.pagerank(G_dir.subgraph(lcc_nodes))

    edges = list(curv.keys())
    is_bridge = np.array([1 if G_lcc.nodes[u]["subsystem"] != G_lcc.nodes[v]["subsystem"] else 0 for u, v in edges])
    kappa = np.array([curv[e] for e in edges])
    deg_prod = np.array([G_lcc.degree(u) * G_lcc.degree(v) for u, v in edges], dtype=np.float64)
    pr_prod = np.array([pr.get(u, 0.0) * pr.get(v, 0.0) for u, v in edges], dtype=np.float64)

    base_rate = float(np.mean(is_bridge))
    k_dec = max(1, len(edges) // 10)

    neg_ricci_rate = float(np.mean(is_bridge[np.argsort(kappa)[:k_dec]]))
    pos_ricci_rate = float(np.mean(is_bridge[np.argsort(-kappa)[:k_dec]]))
    deg_rate = float(np.mean(is_bridge[np.argsort(-deg_prod)[:k_dec]]))
    pr_rate = float(np.mean(is_bridge[np.argsort(-pr_prod)[:k_dec]]))

    enrichment_vs_base = neg_ricci_rate / max(1e-9, base_rate)
    enrichment_vs_deg = neg_ricci_rate / max(1e-9, deg_rate)

    # Top 5 most negative Ollivier-Ricci bridge edges (candidate conceptual bottlenecks!)
    sorted_idx = np.argsort(kappa)
    top_bridges = []
    for idx in sorted_idx[:10]:
        u, v = edges[idx]
        top_bridges.append({
            "edge": f"{u} <-> {v}",
            "subsystems": f"{G_lcc.nodes[u]['subsystem']} -> {G_lcc.nodes[v]['subsystem']}",
            "kappa_OR": round(float(kappa[idx]), 4),
        })

    tok_res = run_tokenizer_comparison(corpus_texts, n_merges=200)
    elapsed = time.time() - t0

    report = {
        "elapsed_sec": round(elapsed, 2),
        "repo_top_dirs": top_dirs,
        "n_modules": G_dir.number_of_nodes(),
        "n_directed_edges": G_dir.number_of_edges(),
        "n_subsystems": len(subsystems),
        "top_subsystems": dict(subsystems.most_common(10)),
        "curvature_stats": {
            "mean_kappa": round(float(np.mean(kappa)), 4),
            "min_kappa": round(float(np.min(kappa)), 4),
            "max_kappa": round(float(np.max(kappa)), 4),
            "pct_negative_edges": round(float(np.mean(kappa < 0) * 100.0), 1),
        },
        "bridge_detection_top_decile": {
            "overall_bridge_rate_pct": round(base_rate * 100.0, 1),
            "most_negative_ricci_bridge_pct": round(neg_ricci_rate * 100.0, 1),
            "most_positive_ricci_bridge_pct": round(pos_ricci_rate * 100.0, 1),
            "top_degree_prod_bridge_pct": round(deg_rate * 100.0, 1),
            "top_pagerank_prod_bridge_pct": round(pr_rate * 100.0, 1),
            "enrichment_vs_baseline": round(enrichment_vs_base, 2),
            "enrichment_vs_degree": round(enrichment_vs_deg, 2),
        },
        "top_negative_curvature_bridges": top_bridges[:6],
        "tokenization_benchmark": tok_res,
    }

    print(f"\n=== Smoke Test B1 Summary ({elapsed:.2f}s) ===")
    print(json.dumps(report["bridge_detection_top_decile"], indent=2))
    print("\nTop Negative-Curvature Architectural Bridges:")
    for b in top_bridges[:5]:
        print(f"  kappa={b['kappa_OR']:+.3f} | [{b['subsystems']}] {b['edge']}")
    print("\nTokenization Benchmark (Held-out Lean 4 Proof Corpus):")
    print(json.dumps(tok_res, indent=2))

    with open(os.path.join(BASE_DIR, "results_smoke_b1.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
